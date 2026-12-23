"""
This code started out as a PyTorch port of Ho et al's diffusion models:
https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py

Docstrings have been added, as well as DDIM sampling and a new collection of beta schedules.
"""

import enum
import math

import numpy as np
import torch
from einops import rearrange
from tqdm.auto import tqdm

from badgr.data.constants import STORE_SAMPLE_START_IDX
from badgr.geometry.walls import intersect_walls_batch
from badgr.guided_diffusion import logger
from badgr.guided_diffusion.losses import discretized_gaussian_log_likelihood, normal_kl
from badgr.model.nn import manh_xy_mapping, mean_flat_no_squeeze
from badgr.planar_ba.inputs import generate_wall_params_flat
from badgr.planar_ba.optim_utils import (
    extract_wall_biases_from_solution,
    generate_delta_bins,
    prepare_inputs_to_ba_layer,
    sparsify_pano_xy_wall_biases,
)
from badgr.utils import distributed


def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    """
    Get a pre-defined beta schedule for the given name.

    The beta schedule library consists of beta schedules which remain similar
    in the limit of num_diffusion_timesteps.
    Beta schedules may be added, but should not be removed or changed once
    they are committed to maintain backwards compatibility.
    """
    if schedule_name == "linear":
        # Linear schedule from Ho et al, extended to work for any number of
        # diffusion steps.
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif schedule_name == "cosine":
        print("COSINE")
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t) / 1.000 * math.pi / 2) ** 2,
        )
    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].

    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)

class ModelMeanType(enum.Enum):
    """
    Which type of output the model predicts.
    """

    PREVIOUS_X = enum.auto()  # the model predicts x_{t-1}
    START_X = enum.auto()  # the model predicts x_0
    EPSILON = enum.auto()  # the model predicts epsilon


class ModelVarType(enum.Enum):
    """
    What is used as the model's output variance.

    The LEARNED_RANGE option has been added to allow the model to predict
    values between FIXED_SMALL and FIXED_LARGE, making its job easier.
    """

    LEARNED = enum.auto()
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED_RANGE = enum.auto()


class LossType(enum.Enum):
    MSE = enum.auto()  # use raw MSE loss (and KL when learning variances)
    RESCALED_MSE = (
        enum.auto()
    )  # use raw MSE loss (with RESCALED_KL when learning variances)
    KL = enum.auto()  # use the variational lower-bound
    RESCALED_KL = enum.auto()  # like KL, but rescale to estimate the full VLB

class GaussianDiffusion:
    """
    Utilities for training and sampling diffusion models.

    Ported directly from here, and then adapted over time to further experimentation.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py#L42

    :param betas: a 1-D numpy array of betas for each diffusion timestep,
                  starting at T and going to 1.
    :param model_mean_type: a ModelMeanType determining what the model outputs.
    :param model_var_type: a ModelVarType determining how variance is output.
    :param loss_type: a LossType determining the loss function to use.
    :param rescale_timesteps: if True, pass floating point timesteps into the
                              model so that they are always scaled like in the
                              original paper (0 to 1000).
    """

    def __init__(
        self,
        *,
        betas,
        model_mean_type,
        model_var_type,
        loss_type,
        other_loss_types=[],
        rescale_timesteps=False,
    ):
        self.model_mean_type = model_mean_type
        self.model_var_type = model_var_type
        self.loss_type = loss_type
        self.other_loss_types = other_loss_types
        self.rescale_timesteps = rescale_timesteps

        # Use float64 for accuracy.
        betas = np.array(betas, dtype=np.float64)
        self.betas = betas
        assert len(betas.shape) == 1, "betas must be 1-D"
        assert (betas > 0).all() and (betas <= 1).all()

        self.num_timesteps = int(betas.shape[0])

        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        # log calculation clipped because the posterior variance is 0 at the
        # beginning of the diffusion chain.
        self.posterior_log_variance_clipped = np.log(
            np.append(self.posterior_variance[1], self.posterior_variance[1:])
        )
        self.posterior_mean_coef1 = (
            betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev)
            * np.sqrt(alphas)
            / (1.0 - self.alphas_cumprod)
        )

    def q_sample(self, x_start, t, model_kwargs, noise=None, manh_edges=False):
        """
        Diffuse the data for a given number of diffusion steps.

        In other words, sample from q(x_t | x_0).

        :param x_start: the initial data batch.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :param noise: if specified, the split-out normal noise.
        :return: A noisy version of x_start.
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        assert noise.shape == x_start.shape
        sample = (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
            * noise
        )
        if manh_edges:
            sample = manh_xy_mapping(sample.permute(0, 2, 1), model_kwargs).permute(0, 2, 1)
        return sample

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """
        Compute the mean and variance of the diffusion posterior:

            q(x_{t-1} | x_t, x_0)

        """
        assert x_start.shape == x_t.shape
        posterior_mean = (
            _extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = _extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = _extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        assert (
            posterior_mean.shape[0]
            == posterior_variance.shape[0]
            == posterior_log_variance_clipped.shape[0]
            == x_start.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(
        self, model, x, t, clip_denoised=True, denoised_fn=None, model_kwargs=None, binary=None, manh_edges=False, vis_poses_global=None
    ):
        """
        Apply the model to get p(x_{t-1} | x_t), as well as a prediction of
        the initial x, x_0.

        :param model: the model, which takes a signal and a batch of timesteps
                      as input.
        :param x: the [N x C x ...] tensor at time t.
        :param t: a 1-D Tensor of timesteps.
        :param clip_denoised: if True, clip the denoised signal into [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample. Applies before
            clip_denoised.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict with the following keys:
                 - 'mean': the model mean output.
                 - 'variance': the model variance output.
                 - 'log_variance': the log of 'variance'.
                 - 'pred_xstart': the prediction for x_0.
        """
        if model_kwargs is None:
            model_kwargs = {}

        batch_size, num_channels = x.shape[:2]
        assert t.shape == (batch_size,)
        xtalpha = _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x.shape).permute([0, 2, 1])
        epsalpha = _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x.shape).permute([0, 2, 1])
        model_output_dec, model_output_bin, _ = model(x, self._scale_timesteps(t), xtalpha=xtalpha, epsalpha=epsalpha, is_syn=False, vis_poses_global=vis_poses_global, **model_kwargs)
        model_output = model_output_dec

        if not binary:
            predict_descrete = 0
        else:
            predict_descrete = 32

        if t[0] < predict_descrete:
            def bin2dec(b, bits):
                mask = 2 ** torch.arange(bits - 1, -1, -1).to(b.device, b.dtype)
                return torch.sum(mask * b, -1)
            model_output_bin[model_output_bin>0] = 1
            model_output_bin[model_output_bin<=0] = 0
            model_output_bin = bin2dec(model_output_bin.round().int().permute([0,2,1]).reshape(model_output_bin.shape[0],
                model_output_bin.shape[2], 2, 8), 8).permute([0,2,1])

            model_output_bin = ((model_output_bin/256) - 0.5) * 2
            model_output = model_output_bin

        if self.model_var_type in [ModelVarType.LEARNED, ModelVarType.LEARNED_RANGE]:
            assert model_output.shape == (batch_size, num_channels * 2, *x.shape[2:])
            model_output, model_var_values = torch.split(model_output, num_channels, dim=1)
            if self.model_var_type == ModelVarType.LEARNED:
                model_log_variance = model_var_values
                model_variance = torch.exp(model_log_variance)
            else:
                min_log = _extract_into_tensor(
                    self.posterior_log_variance_clipped, t, x.shape
                )
                max_log = _extract_into_tensor(np.log(self.betas), t, x.shape)
                # The model_var_values is [-1, 1] for [min_var, max_var].
                frac = (model_var_values + 1) / 2
                model_log_variance = frac * max_log + (1 - frac) * min_log
                model_variance = torch.exp(model_log_variance)
        else:
            model_variance, model_log_variance = {
                # for fixedlarge, we set the initial (log-)variance like so
                # to get a better decoder log likelihood.
                ModelVarType.FIXED_LARGE: (
                    np.append(self.posterior_variance[1], self.betas[1:]),
                    np.log(np.append(self.posterior_variance[1], self.betas[1:])),
                ),
                ModelVarType.FIXED_SMALL: (
                    self.posterior_variance,
                    self.posterior_log_variance_clipped,
                ),
            }[self.model_var_type]
            model_variance = _extract_into_tensor(model_variance, t, x.shape)
            model_log_variance = _extract_into_tensor(model_log_variance, t, x.shape)

        def process_xstart(x):
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                return x.clamp(-1, 1)
            return x

        x_t_manh = x
        if manh_edges:
            x_t_manh = manh_xy_mapping(x.permute(0, 2, 1), model_kwargs).permute(0, 2, 1)

        if t[0] >= predict_descrete:
            if self.model_mean_type == ModelMeanType.PREVIOUS_X:
                pred_xstart = process_xstart(
                    self._predict_xstart_from_xprev(x_t=x, t=t, xprev=model_output)
                )
                model_mean = model_output
            elif self.model_mean_type in [ModelMeanType.START_X, ModelMeanType.EPSILON]:
                if self.model_mean_type == ModelMeanType.START_X:
                    pred_xstart = process_xstart(model_output)
                else:
                    pred_xstart = process_xstart(
                        self._predict_xstart_from_eps(x_t=x_t_manh, t=t, eps=model_output)
                    )
                pred_xstart[:, :, model.model.n_max_vertex] = x_t_manh[:, :, model.model.n_max_vertex]
                model_mean, _, _ = self.q_posterior_mean_variance(
                    x_start=pred_xstart, x_t=x_t_manh, t=t
                )
            else:
                raise NotImplementedError(self.model_mean_type)
        else:
            pred_xstart = process_xstart(model_output)
            model_mean, _, _ = self.q_posterior_mean_variance(
                x_start=pred_xstart, x_t=x, t=t
                )

        model_mean = manh_xy_mapping(model_mean.permute(0, 2, 1), model_kwargs).permute(0, 2, 1)

        assert (
            model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape
        )
        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
        }

    def _predict_xstart_from_eps(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    def _predict_xstart_from_xprev(self, x_t, t, xprev):
        assert x_t.shape == xprev.shape
        return (  # (xprev - coef2*x_t) / coef1
            _extract_into_tensor(1.0 / self.posterior_mean_coef1, t, x_t.shape) * xprev
            - _extract_into_tensor(
                self.posterior_mean_coef2 / self.posterior_mean_coef1, t, x_t.shape
            )
            * x_t
        )

    def _predict_eps_from_xstart(self, x_t, t, pred_xstart):
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - pred_xstart
        ) / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def _scale_timesteps(self, t):
        if self.rescale_timesteps:
            return t.float() * (1000.0 / self.num_timesteps)
        return t

    def condition_mean(self, cond_fn, p_mean_var, x, t, model_kwargs=None):
        """
        Compute the mean for the previous step, given a function cond_fn that
        computes the gradient of a conditional log probability with respect to
        x. In particular, cond_fn computes grad(log(p(y|x))), and we want to
        condition on y.

        This uses the conditioning strategy from Sohl-Dickstein et al. (2015).
        """
        gradient = cond_fn(x, self._scale_timesteps(t), **model_kwargs)
        new_mean = (
            p_mean_var["mean"].float() + p_mean_var["variance"] * gradient.float()
        )
        return new_mean

    def condition_score(self, cond_fn, p_mean_var, x, t, model_kwargs=None):
        """
        Compute what the p_mean_variance output would have been, should the
        model's score function be conditioned by cond_fn.

        See condition_mean() for details on cond_fn.

        Unlike condition_mean(), this instead uses the conditioning strategy
        from Song et al (2020).
        """
        alpha_bar = _extract_into_tensor(self.alphas_cumprod, t, x.shape)

        eps = self._predict_eps_from_xstart(x, t, p_mean_var["pred_xstart"])
        eps = eps - (1 - alpha_bar).sqrt() * cond_fn(
            x, self._scale_timesteps(t), **model_kwargs
        )

        out = p_mean_var.copy()
        out["pred_xstart"] = self._predict_xstart_from_eps(x, t, eps)
        out["mean"], _, _ = self.q_posterior_mean_variance(
            x_start=out["pred_xstart"], x_t=x, t=t
        )
        return out

    def p_sample(
        self,
        model,
        x,
        t,
        ba_layer=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        binary=None,
        manh_edges=False,
        loss_records=None,
        vis_poses_global=None,
        ba_only=False,
        is_ode=False,
        skip_door=False,
        infer_mode='badgr'
    ):
        """
        Sample x_{t-1} from the model at the given timestep.

        :param model: the model to sample from.
        :param x: the current tensor at x_{t-1}.
        :param t: the value of t, starting at 0 for the first diffusion step.
        :param clip_denoised: if True, clip the x_start prediction to [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample.
        :param cond_fn: if not None, this is a gradient function that acts
                        similarly to the model.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict containing the following keys:
                 - 'sample': a random sample from the model.
                 - 'pred_xstart': a prediction of x_0.
        """
        device = x.device

        ba_only = ba_only or infer_mode in ('ba-only', 'ba_only')
        if ba_only and ba_layer is None:
            raise ValueError("BA-only inference requires a BA layer")
        if infer_mode == 'no-ba' and (ba_layer is not None or getattr(model, 'ba_layer', None) is not None):
            raise ValueError("Plain diffusion requires a model loaded without a BA layer")
        if not ba_only:
            out = self.p_mean_variance(
                model,
                x,
                t,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                model_kwargs=model_kwargs,
                binary=binary,
                manh_edges=manh_edges,
                vis_poses_global=vis_poses_global
            )
            if cond_fn is not None:
                out["mean"] = self.condition_mean(
                    cond_fn, out, x, t, model_kwargs=model_kwargs
                )
            if is_ode:
                noise = torch.randn_like(x)
                nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
                x = out["mean"] + nonzero_mask * torch.exp(0.5 * out["log_variance"]) * noise

        delta_xys = torch.zeros_like(x)
        if (ba_only or infer_mode == 'add') and ba_layer is not None:
            projection = ba_layer.optimizer.objective.cost_functions['wall_projection']
            n_batch, n_wall, n_pano = projection.n_batch, projection.n_wall, projection.n_pano
            img_size_tensor = projection.img_size
            valid = model_kwargs['is_row_valid_all_noisy']
            if skip_door:
                wall_ids = model_kwargs['isem_layer_1d_noisy'].long()
                room_types = model_kwargs['room_types'].argmax(-1)
                types = room_types.gather(1, wall_ids.flatten(1)).view_as(wall_ids)
                valid = valid * ((types < 11) | (types > 14))

            poses_global = torch.cat(
                (x.permute(0, 2, 1)[:, n_wall:, :2], model_kwargs['poses_global'][:, :, 2:]), 2)
            raw_samples_batch = [
                poses_global,
                model_kwargs['wall_params'],
                model_kwargs['z_cam'],
                model_kwargs['isem_layer_1d_noisy'],
                model_kwargs['depth_1d_obs_noisy'],
                model_kwargs['n_panos'],
                valid
            ]
            inputs_bundle = prepare_inputs_to_ba_layer(
                raw_samples_batch, n_wall, n_pano, img_size_tensor)
            [
                pano_xys_flat, pano_rot_vec_flat, _, _,
                z_cam, isem_layer_1d_flat, depth_1d_obs_flat,
                is_row_valid_flat, row_duplicated_info, _
            ] = inputs_bundle
            wall_angles_aug_new, wall_biases_aug_new = generate_wall_params_flat(
                x, model_kwargs, isem_layer_1d_flat.to(torch.int64),
                n_wall, n_pano,
                img_size_tensor, model_kwargs['n_panos'].to(torch.int64)
            )
            wall_biases_compact = torch.sum(wall_biases_aug_new, 1)[:, None]
            pano_xs_compact = torch.sum(pano_xys_flat[:, :n_pano], 1)
            pano_ys_compact = torch.sum(pano_xys_flat[:, n_pano:], 1)
            pano_xys_compact = torch.cat((pano_xs_compact[:, None], pano_ys_compact[:, None]), 1)

            updated_tensors = {
                'wall_angles': wall_angles_aug_new,
                'wall_biases': wall_biases_compact,  # (b x c x w) x d
                'pano_xys': pano_xys_compact.to(torch.float64),
                'pano_rot_vecs': pano_rot_vec_flat.to(torch.float64),
                'z_cam': z_cam.to(torch.float64),
                'depth_1d_obs': depth_1d_obs_flat.to(torch.float64),
                'isem_layer_1d': isem_layer_1d_flat.to(torch.float64),
                'is_row_valid_all': is_row_valid_flat.to(torch.float64),
                'row_duplicated_info': row_duplicated_info.to(torch.float64)
            }

            solution, _ = ba_layer.forward(
                input_tensors=updated_tensors,
                optimizer_kwargs={
                    "backward_mode": "IMPLICIT",
                    "ellipsoidal_damping": True
                },
            )

            delta_rows = torch.cat(
                (solution['pano_xys'] - pano_xys_compact, solution['wall_biases'] - wall_biases_compact), 1
            )

            _, old_wall_params = extract_wall_biases_from_solution(
                wall_biases_aug_new, pano_xys_compact, isem_layer_1d_flat,
                wall_angles_aug_new, pano_rot_vec_flat, n_batch, n_wall,
                img_size_tensor[1]
            )
            new_pano_xys_row, new_wall_biases_row = sparsify_pano_xy_wall_biases(
                solution['pano_xys'][:, None, :], solution['wall_biases'][:, None, :], isem_layer_1d_flat,
                n_pano, n_batch, n_wall, img_size_tensor
            )

            new_pano_poses, new_wall_params = extract_wall_biases_from_solution(
                new_wall_biases_row, new_pano_xys_row, isem_layer_1d_flat,
                wall_angles_aug_new, pano_rot_vec_flat, n_batch, n_wall,
                img_size_tensor[1]
            )
            # Unobserved walls keep their input orientation. Their offset cancels
            # when computing the displacement between the two intersections.
            fallback = model_kwargs.get('wall_params_pred', model_kwargs['wall_params'])
            seen = torch.zeros((n_batch, n_wall), dtype=torch.bool, device=device)
            seen.scatter_(1, isem_layer_1d_flat.long().reshape(n_batch, -1), True)
            old_wall_params = torch.where(seen.unsqueeze(-1), old_wall_params, fallback)
            new_wall_params = torch.where(seen.unsqueeze(-1), new_wall_params, fallback)

            # Shared wall angles give parallel pairs zero displacement in both layouts.
            intersections = model_kwargs['i_intersections']
            mask_updated = torch.ones_like(old_wall_params[..., 0], dtype=torch.bool)
            new_xys, _ = intersect_walls_batch(new_wall_params, intersections, mask_updated)
            old_xys, _ = intersect_walls_batch(old_wall_params, intersections, mask_updated)

            pose_deltas_final, _, delta_valid_final = generate_delta_bins(
                delta_rows, is_row_valid_flat.to(torch.float16), row_duplicated_info.to(torch.float16),
                isem_layer_1d_flat.to(torch.float32), n_batch, n_pano, n_wall, does_sigmoid=False
            )
            pose_delta_sum_weight = delta_valid_final.sum(2).sum(2)
            pose_delta_x = pose_deltas_final[:, :, :, :, 0] * delta_valid_final
            pose_delta_x_sum = pose_delta_x.sum(2).sum(2)
            pose_delta_x_mean = pose_delta_x_sum / torch.where(
                pose_delta_sum_weight == 0, torch.ones_like(pose_delta_sum_weight, device=device), pose_delta_sum_weight)

            pose_delta_y = pose_deltas_final[:, :, :, :, 1] * delta_valid_final
            pose_delta_y_sum = pose_delta_y.sum(2).sum(2)
            pose_delta_y_mean = pose_delta_y_sum / torch.where(
                pose_delta_sum_weight == 0, torch.ones_like(pose_delta_sum_weight, device=device), pose_delta_sum_weight)

            delta_xys = new_xys - old_xys
            delta_p_xys = torch.cat((pose_delta_x_mean[:, :, None], pose_delta_y_mean[:, :, None]), 2)
            delta_xys = torch.cat((delta_xys, delta_p_xys), 1)
            delta_xys = delta_xys.permute(0, 2, 1)

            img_width = img_size_tensor[1].int()
            pano_poses_mapped = new_pano_poses[:, :, None, :2].repeat(1, 1, img_width, 1)
            pano_xys_merged = rearrange(pano_poses_mapped[:, :, :, :], 'b c w d -> (b c w) d')

            isem_pano_1d_one_hot = torch.nn.functional.one_hot(torch.arange(n_pano, device=device), num_classes=n_pano)
            isem_pano_1d_one_hot = isem_pano_1d_one_hot[None, :, None, :].repeat(n_batch, 1, img_width, 1)
            isem_pano_1d_one_hot = rearrange(isem_pano_1d_one_hot, 'b c w d -> (b c w) d')
            pano_xs_sparse = pano_xys_merged[:, :1] * isem_pano_1d_one_hot
            pano_xs_sparse_padded = torch.cat((pano_xs_sparse, torch.zeros((pano_xs_sparse.shape[0], 0), device=device)), 1)
            pano_ys_sparse = pano_xys_merged[:, 1:] * isem_pano_1d_one_hot
            pano_ys_sparse_padded = torch.cat((pano_ys_sparse, torch.zeros((pano_ys_sparse.shape[0], 0), device=device)), 1)
            pano_xys_sparse_padded = torch.cat((pano_xs_sparse_padded, pano_ys_sparse_padded), 1)
            model_kwargs['pano_xys'] = pano_xys_sparse_padded

        if ba_only:
            sample = x + delta_xys
        elif infer_mode in ('badgr', 'no-ba'):
            sample = out["mean"]
        elif infer_mode == 'add':
            sample = out["mean"] + delta_xys

        return {"sample": sample, "pred_xstart": out["pred_xstart"] if not ba_only else sample, "t": t}

    def p_sample_loop(
        self,
        model,
        shape,
        ba_layer=None,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        binary=None,
        truncated_t=None,
        manh_edges=False,
        vis_poses_global=None,
        ba_only=False,
        skip_door=False,
        is_ode=False,
        infer_mode='badgr'
    ):
        """
        Generate samples from the model. Used by main sample function.

        :param model: the model module.
        :param shape: the shape of the samples, (N, C, H, W).
        :param noise: if specified, the noise from the encoder to sample.
                      Should be of the same shape as `shape`.
        :param clip_denoised: if True, clip x_start predictions to [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample.
        :param cond_fn: if not None, this is a gradient function that acts
                        similarly to the model.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :param device: if specified, the device to create the samples on.
                       If not specified, use a model parameter's device.
        :param progress: if True, show a tqdm progress bar.
        :return: a non-differentiable batch of samples.
        """
        stored_samples = []
        for sample in tqdm(self.p_sample_loop_progressive(
            model,
            shape,
            ba_layer=ba_layer,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
            binary=binary,
            truncated_t=truncated_t,
            manh_edges=manh_edges,
            vis_poses_global=vis_poses_global,
            ba_only=ba_only,
            is_ode=is_ode,
            infer_mode=infer_mode,
            skip_door=skip_door
        )):
            if sample['t'][0] < STORE_SAMPLE_START_IDX:
                stored_samples.append(sample['sample'])
        return torch.stack(stored_samples)

    def p_sample_loop_progressive(
        self,
        model,
        shape,
        ba_layer=None,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        binary=None,
        truncated_t=None,
        manh_edges=False,
        vis_poses_global=None,
        ba_only=False,
        skip_door=False,
        is_ode=False,
        infer_mode='badgr'
    ):
        """
        Generate samples from the model and yield intermediate samples from
        each timestep of diffusion.

        Arguments are the same as p_sample_loop().
        Returns a generator over dicts, where each dict is the return value of
        p_sample().
        """
        if device is None:
            if (ba_only or infer_mode in ('ba-only', 'ba_only')) and noise is not None:
                device = noise.device
            else:
                device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        if noise is not None:
            img = noise
        else:
            img = torch.randn(*shape, device=device)

        indices = list(range(self.num_timesteps))[::-1]
        if truncated_t is not None:
            indices = list(range(truncated_t))[::-1]

        if progress:

            indices = tqdm(indices)

        loss_records = []
        for i in indices:
            t = torch.tensor([i] * shape[0], device=device)
            with torch.no_grad():
                out = self.p_sample(
                    model,
                    img,
                    t,
                    ba_layer=ba_layer,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs=model_kwargs,
                    binary=binary,
                    manh_edges=manh_edges,
                    loss_records=loss_records,
                    vis_poses_global=vis_poses_global,
                    ba_only=ba_only,
                    skip_door=skip_door,
                    is_ode=is_ode,
                    infer_mode=infer_mode
                )
                yield out
                img = out["sample"]

    def ddim_sample(
        self,
        model,
        x,
        t,
        ba_layer=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        eta=0.0,
        binary=False,
        manh_edges=False
    ):
        """
        Sample x_{t-1} from the model using DDIM.

        Same usage as p_sample().
        """
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
            binary=binary,
            manh_edges=manh_edges
        )
        if cond_fn is not None:
            out = self.condition_score(cond_fn, out, x, t, model_kwargs=model_kwargs)

        # Usually our model outputs epsilon, but we re-derive it
        # in case we used x_start or x_prev prediction.
        eps = self._predict_eps_from_xstart(x, t, out["pred_xstart"])

        alpha_bar = _extract_into_tensor(self.alphas_cumprod, t, x.shape)
        alpha_bar_prev = _extract_into_tensor(self.alphas_cumprod_prev, t, x.shape)
        sigma = (
            eta
            * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar))
            * torch.sqrt(1 - alpha_bar / alpha_bar_prev)
        )
        # Equation 12.
        noise = torch.randn_like(x)
        mean_pred = (
            out["pred_xstart"] * torch.sqrt(alpha_bar_prev)
            + torch.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps
        )
        nonzero_mask = (
            (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        )  # no noise when t == 0
        sample = mean_pred + nonzero_mask * sigma * noise
        return {"sample": sample, "pred_xstart": out["pred_xstart"], "t": t}

    def ddim_sample_loop(
        self,
        model,
        shape,
        ba_layer=None,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        eta=0.0,
        binary=False,
        manh_edges=False,
        truncated_t=None,
    ):
        """
        Generate samples from the model using DDIM.

        Same usage as p_sample_loop().
        """
        stored_samples = []
        for i, sample in tqdm(enumerate(self.ddim_sample_loop_progressive(
            model,
            shape,
            ba_layer=ba_layer,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
            eta=eta,
            binary=binary,
            manh_edges=manh_edges,
            truncated_t=truncated_t
        ))):
            if sample['t'] < STORE_SAMPLE_START_IDX:
                stored_samples.append(sample['sample'])
        return torch.stack(stored_samples)

    def ddim_sample_loop_progressive(
        self,
        model,
        shape,
        ba_layer=None,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        eta=0.0,
        binary=False,
        manh_edges=False,
        truncated_t=None
    ):
        """
        Use DDIM to sample from the model and yield intermediate samples from
        each timestep of DDIM.

        Same usage as p_sample_loop_progressive().
        """
        if device is None:
            device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        if noise is not None:
            img = noise
        else:
            img = torch.randn(*shape, device=device)
        indices = list(range(self.num_timesteps))[::-1]
        if truncated_t is not None:
            indices = list(range(truncated_t))[::-1]

        if progress:
            from tqdm.auto import tqdm

            indices = tqdm(indices)

        for i in indices:
            t = torch.tensor([i] * shape[0], device=device)
            with torch.no_grad():
                out = self.ddim_sample(
                    model,
                    img,
                    t,
                    ba_layer=ba_layer,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs=model_kwargs,
                    eta=eta,
                    binary=binary,
                    manh_edges=manh_edges,
                )
                yield out
                img = out["sample"]

    def _vb_terms_bpd(
        self, model, x_start, x_t, t, padding_mask, clip_denoised=True, model_kwargs=None,
    ):
        """
        Get a term for the variational lower-bound.

        The resulting units are bits (rather than nats, as one might expect).
        This allows for comparison to other papers.

        :return: a dict with the following keys:
                 - 'output': a shape [N] tensor of NLLs or KLs.
                 - 'pred_xstart': the x_0 predictions.
        """
        true_mean, _, true_log_variance_clipped = self.q_posterior_mean_variance(
            x_start=x_start, x_t=x_t, t=t
        )
        out = self.p_mean_variance(
            model, x_t, t, clip_denoised=clip_denoised, model_kwargs=model_kwargs
        )
        kl = normal_kl(
            true_mean, true_log_variance_clipped, out["mean"], out["log_variance"]
        )
        kl = mean_flat_no_squeeze(kl, padding_mask) / np.log(2.0)

        decoder_nll = -discretized_gaussian_log_likelihood(
            x_start, means=out["mean"], log_scales=0.5 * out["log_variance"]
        )
        assert decoder_nll.shape == x_start.shape
        decoder_nll = mean_flat_no_squeeze(decoder_nll, padding_mask) / np.log(2.0)

        # At the first timestep return the decoder NLL,
        # otherwise return KL(q(x_{t-1}|x_t,x_0) || p(x_{t-1}|x_t))
        output = kl
        return {"output": output, "pred_xstart": out["pred_xstart"]}

    def training_losses(
            self, model, x_start, t, model_kwargs, binary,
            noise=None, manh_edges=False, ba_layer=None, cond_dropout=None,
            pano_weight=1.0, reproj_weight=0.0, reproj_only=False, step=None, preview=None):
        """
        Compute training losses for a single timestep.

        :param model: the model to evaluate loss on.
        :param x_start: the [N x C x ...] tensor of inputs.
        :param t: a batch of timestep indices.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :param noise: if specified, the specific Gaussian noise to try to remove.
        :param preview: optional callback for the first noisy, estimated and clean floor.
        :return: a dict with the key "loss" containing a tensor of shape [N].
                 Some mean or variance settings may also have other keys.
        """
        if model_kwargs is None:
            model_kwargs = {}
        if noise is None:
            noise = torch.randn_like(x_start)
        if manh_edges:
            noise = manh_xy_mapping(noise.permute(0, 2, 1), model_kwargs, learn_sigma=False).permute(0, 2, 1)
        n_max_vertex = model.model.module.n_max_vertex if hasattr(model.model, 'module') else model.model.n_max_vertex

        # pose of first pano is fixed
        noise[:, :, n_max_vertex] = 0
        x_t = self.q_sample(x_start, t, model_kwargs, noise=noise)

        terms = {}
        # Loss mask to block invalid wall, invalid x, y due to Manhattan and pano used in loss computation.
        train_param_mask = (1 - model_kwargs['src_key_padding_mask'])[:, None, :].repeat(1, 2, 1)
        if manh_edges:
            is_new_xy = model_kwargs['is_new_xy']
            train_param_mask = train_param_mask * is_new_xy.permute(0, 2, 1)

            # TODO: Add a function about this representation.
            if 'vecs_prev' in model_kwargs:
                i_needs_y_recomp = torch.where(torch.sum((1 - torch.isnan(model_kwargs['vecs_prev']).int()), 2) == 6)
                ixy = model_kwargs['vecs_prev'][i_needs_y_recomp][:, 3].int()
                train_param_mask[i_needs_y_recomp[0], ixy, i_needs_y_recomp[1]] = 0
                i_needs_xy_recomp = torch.where(torch.sum((1 - torch.isnan(model_kwargs['vecs_prev']).int()), 2) == 4)
                train_param_mask[i_needs_xy_recomp[0], :, i_needs_xy_recomp[1]] = 0

            train_param_mask[:, :, n_max_vertex:] *= pano_weight

        if self.loss_type == LossType.KL or self.loss_type == LossType.RESCALED_KL:
            vb = self._vb_terms_bpd(
                model=model,
                x_start=x_start,
                x_t=x_t,
                padding_mask = train_param_mask,
                t=t,
                clip_denoised=False,
                model_kwargs=model_kwargs,
            )
            terms["loss"] = vb["output"]
            model_output_start = vb["pred_xstart"]
            if self.loss_type == LossType.RESCALED_KL:
                terms["loss"] *= self.num_timesteps
        elif self.loss_type == LossType.MSE or self.loss_type == LossType.RESCALED_MSE:
            xtalpha = _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape).permute([0,2,1])
            epsalpha = _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape).permute([0,2,1])

            model_output_dec, model_output_bin, does_dropout = model(
                x_t, self._scale_timesteps(t), xtalpha=xtalpha, epsalpha=epsalpha, cond_dropout=cond_dropout, step=step,
                **model_kwargs
            )

            model_output_start = self._predict_xstart_from_eps(x_t, self._scale_timesteps(t), model_output_dec)

            if self.model_var_type in [
                ModelVarType.LEARNED,
                ModelVarType.LEARNED_RANGE,
            ]:
                batch_size, num_channels = x_t.shape[:2]
                assert model_output_dec.shape == (batch_size, num_channels * 2, *x_t.shape[2:])
                model_output, model_var_values = torch.split(model_output_dec, num_channels, dim=1)
                # Learn the variance using the variational bound, but don't let
                # it affect our mean prediction.
                frozen_out = torch.cat([model_output.detach(), model_var_values], dim=1)
                terms["vb"] = self._vb_terms_bpd(
                    model=lambda *args, r=frozen_out: r,
                    x_start=x_start,
                    x_t=x_t,
                    padding_mask = train_param_mask,
                    t=t,
                    clip_denoised=False,
                )["output"]
                if self.loss_type == LossType.RESCALED_MSE:
                    # Divide by 1000 for equivalence with initial implementation.
                    # Without a factor of 1/1000, the VB term hurts the MSE term.
                    terms["vb"] *= self.num_timesteps / 1000.0

            target = {
                ModelMeanType.PREVIOUS_X: self.q_posterior_mean_variance(
                    x_start=x_start, x_t=x_t, t=t
                )[0],
                ModelMeanType.START_X: x_start,
                ModelMeanType.EPSILON: noise,
            }[self.model_mean_type]

            if binary:
                def dec2bin(xinp, bits):
                    mask = 2 ** torch.arange(bits - 1, -1, -1).to(xinp.device, xinp.dtype)
                    return xinp.unsqueeze(-1).bitwise_and(mask).ne(0).float()
                bin_target = x_start.detach()
                bin_target = (bin_target/2 + 0.5) # -> [0,1]
                bin_target = bin_target * 256 #-> [0, 256]
                bin_target = dec2bin(bin_target.permute([0,2,1]).round().int(), 8)
                bin_target = bin_target.reshape([target.shape[0], target.shape[2], 16]).permute([0,2,1])
                t_weights = (t<10).cuda().unsqueeze(1).unsqueeze(2) if torch.cuda.is_available() else (t<10).unsqueeze(1).unsqueeze(2)
                t_weights = t_weights * (t_weights.shape[0]/max(1, t_weights.sum()))
                bin_target[bin_target==0] = -1
                assert model_output_bin.shape == bin_target.shape

            assert model_output_dec.shape == target.shape == x_start.shape

            if binary:
                terms["mse_bin"] = mean_flat_no_squeeze(((bin_target - model_output_bin) ** 2) * t_weights, train_param_mask)

            dropout_mask = torch.ones_like(train_param_mask)
            dropout_mask[:, :, n_max_vertex:] *= does_dropout[:, None, None].repeat(1, train_param_mask.shape[1], train_param_mask.shape[2]-n_max_vertex)
            train_param_mask = train_param_mask * dropout_mask
            terms["mse_dec"] = mean_flat_no_squeeze(((target - model_output_dec) ** 2), train_param_mask)

            terms["mse_dec_pano"] = mean_flat_no_squeeze(((target[:, :, n_max_vertex:] - model_output_dec[:, :, n_max_vertex:]) ** 2), train_param_mask[:, :, n_max_vertex:])

            if 'reproj' in self.other_loss_types:
                weights = 1 / self.sqrt_one_minus_alphas_cumprod * self.sqrt_one_minus_alphas_cumprod[0]
                weights = torch.index_select(torch.tensor(weights).to(device=t.device), 0, t)
                if distributed.dev() == torch.device('cpu'):
                    terms["reproj_error"] = model.model.compute_ba_reproj_losses(model_output_start, model_kwargs) * weights * does_dropout
                else:
                    terms["reproj_error"] = model.model.module.compute_ba_reproj_losses(model_output_start, model_kwargs) * weights * does_dropout
                if torch.max(terms["reproj_error"]) > 0.5:
                    logger.log([(int(idx.cpu()), float(terms["reproj_error"][i].cpu())) for i, idx in enumerate(model_kwargs['idx'])])
            if self.model_mean_type == ModelMeanType.START_X:
                weights = 1.0 / (torch.index_select(torch.tensor(self.betas).to(t.device), 0, t) / self.betas[0])
                terms["mse_dec"] *= weights
                terms["mse_dec_pano"] *= weights

            if "vb" in terms:
                terms["loss"] = terms["mse"] + terms["vb"]
            else:
                if binary:
                    terms["loss"] = terms["mse_dec"] + terms["mse_bin"]
                else:
                    terms["loss"] = 0 + terms["mse_dec"]
            if 'reproj' in self.other_loss_types:
                if 'l2' in self.other_loss_types:
                    terms["loss"] += terms["reproj_error"] * reproj_weight
                else:
                    terms["loss"] = terms["reproj_error"] * reproj_weight
        else:
            raise NotImplementedError(self.loss_type)

        if preview is not None:
            preview(x_t[0].detach(), model_output_start[0].detach(), x_start[0].detach())
        return terms

def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.
    Make 1-D array arr into the shape of broadcast_shape.

    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    res = torch.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)
