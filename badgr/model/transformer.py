"""BADGR diffusion model for Manhattan and Atlanta layouts."""

import torch
import torch.nn as nn
from einops import rearrange

from badgr.geometry.panorama import depth_to_global_xys
from badgr.geometry.walls import intersect_walls_batch
from badgr.planar_ba.inputs import generate_wall_params_flat, shrink_sparse_tensor
from badgr.planar_ba.optim_utils import (
    extract_wall_biases_from_solution,
    generate_delta_bins,
    prepare_inputs_to_ba_layer,
    prepare_poses_to_ba_layer,
    sigmoid,
    sparsify_pano_xy_wall_biases,
)
from badgr.planar_ba.reprojection import compute_reproject_error

from .fourier_features import FourierFeatures
from .layers import EncoderLayer
from .nn import manh_xy_mapping, timestep_embedding
from .observation_encoders import ObservationBinEncoder, PanoramaEncoder, RoomEncoder, compute_obs_bin_loss


class BADGRTransformer(nn.Module):
    """Denoise layout and panorama coordinates with optional bundle adjustment.

    The manh variant embeds BA updates directly. Atlanta encodes them in
    observation bins alongside wall directions. Both support coordinate sharing
    through manh_edges.
    """

    def __init__(
            self,
            in_channels,
            condition_channels,
            condition_pano_channels,
            model_channels,
            out_channels,
            use_checkpoint,
            use_unet,
            binary,
            expand_pts,
            no_pose,
            manh_edges,
            n_max_vertex,
            n_max_pano,
            disable_ba=False,
            ba_layer=None,
            enable_scale=False,
            n_ba_mini_batch=8,
            delta_scale=100.0,
            *,
            variant,
    ):
        super().__init__()
        if variant not in ("manh", "atlanta"):
            raise ValueError(f"Unknown BADGR variant {variant!r}. Expected 'manh' or 'atlanta'.")
        self.variant = variant
        self.enable_scale = enable_scale and variant == "atlanta"

        # Keep module names and registration order stable for checkpoints and EMA.
        self.coord_encoder = FourierFeatures(2, model_channels, train=True)
        if self.variant == "atlanta":
            self.vector_encoder = FourierFeatures(2, model_channels, train=True)
        if self.enable_scale:
            self.scale_encoder = FourierFeatures(1, model_channels, train=True)

        self.in_channels = in_channels
        self.condition_channels = condition_channels
        self.condition_pano_channels = condition_pano_channels
        self.model_channels = model_channels
        self.model_channels2 = 1024 if variant == "manh" else model_channels
        self.out_channels = out_channels
        self.time_channels = model_channels
        self.use_checkpoint = use_checkpoint
        self.ba_layer = ba_layer
        self.binary = binary
        self.use_unet = use_unet
        self.expand_pts = expand_pts
        self.num_layers = 4
        self.n_max_vertex = n_max_vertex
        self.n_max_pano = n_max_pano
        self.manh_edges = manh_edges
        self.no_pose = no_pose
        self.learn_sigma = self.out_channels == 4
        self.n_ba_mini_batch = n_ba_mini_batch
        self.delta_scale = delta_scale
        self.disable_ba = disable_ba

        if self.variant == "atlanta":
            self.obs_bins_decoder = nn.Sequential(
                nn.Linear(self.model_channels, 512),
                nn.SiLU(),
                nn.Linear(512, 4),
            )

        self.activation = nn.ReLU()

        self.time_embed = nn.Sequential(
            nn.Linear(self.model_channels, self.model_channels),
            nn.SiLU(),
            nn.Linear(self.model_channels, self.time_channels),
        )
        self.input_emb = self.coord_encoder
        self.condition_room_encoder = nn.Linear(self.condition_channels, self.model_channels)
        self.condition_pano_encoder = nn.Linear(self.condition_pano_channels, self.model_channels)

        self.delta_r_emb_linear = self.coord_encoder
        self.mask_r_emb_linear = nn.Linear(1, model_channels)
        self.delta_p_emb_linear = self.coord_encoder

        if variant == "manh":
            self.bins_encoder = self.coord_encoder
        else:
            self.bins_encoder = ObservationBinEncoder(self.coord_encoder, model_channels)
        self.obs_pano_encoder = PanoramaEncoder(model_channels, variant)
        self.obs_room_encoder = RoomEncoder(model_channels, n_max_pano, variant)

        if use_unet:
            raise NotImplementedError("BADGR does not include a U-Net.")

        self.transformer_layers = nn.ModuleList([
            EncoderLayer(self.model_channels, self.model_channels, 4, 0.1, self.activation)
            for _ in range(self.num_layers)
        ])

        self.output_linear1 = nn.Linear(self.model_channels2, self.model_channels2 // 2)
        self.output_linear2 = nn.Linear(self.model_channels2 // 2, self.model_channels2 // 4)
        self.output_linear3 = nn.Linear(self.model_channels2 // 4, self.out_channels)

        if self.binary:
            self.output_linear_bin1 = nn.Linear(162 + self.model_channels, self.model_channels)
            self.output_linear_bin2 = EncoderLayer(self.model_channels, 1, 0.1, self.activation)
            self.output_linear_bin3 = EncoderLayer(self.model_channels, 1, 0.1, self.activation)
            self.output_linear_bin4 = nn.Linear(self.model_channels, 16)

        print(f"Number of model parameters: {sum(p.numel() for p in self.parameters() if p.requires_grad)}")

    def expand_points(self, points, connections):
        def average_points(point1, point2):
            points_new = (point1 + point2) / 2
            return points_new

        p1 = points
        p1 = p1.view([p1.shape[0], p1.shape[1], 2, -1])
        p5 = points[torch.arange(points.shape[0])[:, None], connections[:, :, 1].long()]
        p5 = p5.view([p5.shape[0], p5.shape[1], 2, -1])
        p3 = average_points(p1, p5)
        p2 = average_points(p1, p3)
        p4 = average_points(p3, p5)
        p1_5 = average_points(p1, p2)
        p2_5 = average_points(p2, p3)
        p3_5 = average_points(p3, p4)
        p4_5 = average_points(p4, p5)
        points_new = torch.cat((p1.view_as(points), p1_5.view_as(points), p2.view_as(points),
                                p2_5.view_as(points), p3.view_as(points), p3_5.view_as(points), p4.view_as(points),
                                p4_5.view_as(points), p5.view_as(points)), 2)
        return points_new.detach()

    def compute_ba_reproj_losses(self, x_t0, kwargs):
        n_batch = x_t0.shape[0]
        poses_global = torch.cat((x_t0[:, :, self.n_max_vertex:].permute(0, 2, 1), kwargs['poses_global'][:, :, 2:]), 2)
        raw_samples_batch = [
            poses_global,
            kwargs['z_cam'],
            kwargs['isem_layer_1d'],
            kwargs['depth_1d_obs'],
            kwargs['n_panos'],
            kwargs['is_row_valid_all']
        ]
        img_size_tensor = self.ba_layer.optimizer.objective.cost_functions['wall_projection'].img_size
        inputs_bundle = prepare_poses_to_ba_layer(raw_samples_batch, self.n_max_pano, img_size_tensor)
        [
            pano_xys_flat, pano_rot_vecs, z_cam, isem_layer_1d_flat, depth_1d_obs, is_row_valid_flat, row_duplicated_info, n_panos
        ] = inputs_bundle

        wall_angles_flat, wall_biases_flat = generate_wall_params_flat(
            x_t0, kwargs, isem_layer_1d_flat.to(torch.int64),
            self.n_max_vertex, self.n_max_pano, img_size_tensor,
            n_panos.to(int), wall_degrees=kwargs['wall_params'][:, :, 0]
        )

        pano_xs_compact = torch.sum(pano_xys_flat[:, :self.n_max_pano], 1)
        pano_ys_compact = torch.sum(pano_xys_flat[:, self.n_max_pano:], 1)
        pano_xys_compact = torch.cat((pano_xs_compact[:, None], pano_ys_compact[:, None]), 1)

        error_rows = compute_reproject_error(
            wall_biases_flat, wall_angles_flat, pano_xys_compact, pano_rot_vecs,
            z_cam, depth_1d_obs, n_batch, self.n_max_pano, img_size_tensor)

        rows_valid_compact = is_row_valid_flat * (1 - row_duplicated_info)

        errors_by_batch = rearrange(error_rows * rows_valid_compact, '(b cw) d -> b (cw d)', b=n_batch)
        errors_by_batch_scaled = sigmoid(errors_by_batch, 40, 2.0)
        rows_valid_by_batch = rearrange(rows_valid_compact, '(b cw) d -> b (cw d)', b=n_batch)
        weights = torch.sum(rows_valid_by_batch, dim=1)
        reproj_loss = torch.sum(errors_by_batch_scaled, dim=1) / torch.where(weights == 0, 1, weights)

        return reproj_loss

    def forward(self, x, timesteps, xtalpha, epsalpha, is_syn=False, cond_dropout=None,
                vis_poses_global=None, ba_only=False, **kwargs):
        """Return predictions [B, C, V+P], optional bin losses and the conditioning mask."""
        prefix = 'syn_' if is_syn else ''
        device = x.device
        n_batch = x.shape[0]
        x = x.permute([0, 2, 1]).float()  # -> convert [N x C x S] to [N x S x C]

        if self.manh_edges:
            x = manh_xy_mapping(x, kwargs, is_syn=is_syn)

        if self.expand_pts:
            x_expanded = self.expand_points(x, kwargs[f'{prefix}connections'])
        else:
            x_expanded = x

        # Embed room and panorama metadata in the same order as the coordinate tokens.
        if self.condition_channels <= 0 or self.no_pose:
            raise ValueError("BADGR requires both room and panorama conditioning.")
        room_keys = ('room_types', 'corner_indices', 'room_indices')
        cond_room = torch.cat([kwargs[prefix + key] for key in room_keys], dim=2)
        cond_r_emb = self.condition_room_encoder(cond_room[:, :self.n_max_vertex, :].float())
        if self.variant == "atlanta":
            radians = torch.deg2rad(kwargs[f'{prefix}wall_params'][:, :, :1].float())
            dir_vec = torch.cat((torch.sin(radians), torch.cos(radians)), 2)
            cond_r_emb = cond_r_emb + self.vector_encoder(dir_vec)

        pano_keys = ['pano_indices', 'pano_rotations']
        if self.manh_edges:
            pano_keys.append('is_new_xy')
        cond_pano = torch.cat([kwargs[prefix + key] for key in pano_keys], dim=2)
        cond_p_emb = self.condition_pano_encoder(cond_pano[:, self.n_max_vertex:, :].float())
        meta_emb_all = torch.cat((cond_r_emb, cond_p_emb), 1)

        time_emb = self.time_embed(timestep_embedding(timesteps, self.model_channels)).unsqueeze(1)
        if self.enable_scale:
            scale_emb = self.scale_encoder(kwargs[f'{prefix}scale_out'][:, None].float())[:, None, :]
        input_emb = self.input_emb(x_expanded)

        obs_bins_losses = None
        does_dropout = False
        if self.ba_layer:
            if self.disable_ba:
                raise ValueError("Pass ba_layer=None for no-BA inference.")

            # Solve for per-column pose and wall updates at the current diffusion step.
            poses_global = torch.cat((x_expanded[:, self.n_max_vertex:, :2], kwargs['poses_global'][:, :, 2:]), 2)

            raw_samples_batch = [
                poses_global,
                kwargs['wall_params'],
                kwargs['z_cam'],
                kwargs['isem_layer_1d_noisy'],
                kwargs['depth_1d_obs_noisy'],
                kwargs['n_panos'],
                kwargs['is_row_valid_all_noisy']
            ]
            projection = self.ba_layer.objective.cost_functions['wall_projection']
            img_size_tensor = projection.img_size
            inputs_bundle = prepare_inputs_to_ba_layer(raw_samples_batch, self.n_max_vertex, self.n_max_pano, img_size_tensor)
            [
                pano_xys_flat, pano_rot_vec_flat, _, _,
                z_cam, isem_layer_1d_flat, depth_1d_obs_flat,
                is_row_valid_flat, row_duplicated_info, n_panos
            ] = inputs_bundle

            wall_angles_flat, wall_biases_flat = generate_wall_params_flat(
                x_expanded.permute(0, 2, 1), kwargs, isem_layer_1d_flat.to(torch.int64),
                self.n_max_vertex, self.n_max_pano, img_size_tensor,
                n_panos.to(int)
            )

            if self.variant == "manh":
                # Manhattan uses the entire wall vector and full solver batches.
                wall_biases_compact = wall_biases_flat
                mini_size = projection.n_batch
                n_mini_batch = n_batch // mini_size
            else:
                wall_biases_compact = wall_biases_flat[:, :projection.n_wall]
                mini_size = min(self.n_ba_mini_batch, n_batch)
                n_mini_batch = (n_batch + mini_size - 1) // mini_size

            rows_per_floor = self.n_max_pano * int(img_size_tensor[1])
            n_rows = wall_angles_flat.shape[0]
            delta_rows = torch.zeros((n_rows, 3), device=device, dtype=torch.float32)
            solution_pano_xys = torch.zeros((n_rows, 2), device=device, dtype=torch.float32)
            solution_wall_biases = torch.zeros((n_rows, 1), device=device, dtype=torch.float32)
            with torch.no_grad():
                for i_mini in range(n_mini_batch):
                    i_start = i_mini * mini_size * rows_per_floor
                    i_end = min((i_mini + 1) * mini_size, n_batch) * rows_per_floor
                    biases = torch.sum(wall_biases_compact[i_start:i_end], 1)[:, None]
                    pano_xs_compact = torch.sum(pano_xys_flat[i_start:i_end, :self.n_max_pano], 1)
                    pano_ys_compact = torch.sum(pano_xys_flat[i_start:i_end, self.n_max_pano:], 1)
                    pano_xys_compact = torch.cat((pano_xs_compact[:, None], pano_ys_compact[:, None]), 1)

                    updated_tensors = {
                        'wall_angles': wall_angles_flat[i_start:i_end],
                        'wall_biases': biases,  # (b x c x w) x d
                        'pano_xys': pano_xys_compact,
                        'pano_rot_vecs': pano_rot_vec_flat[i_start:i_end],
                        'z_cam': z_cam[i_start:i_end],
                        'depth_1d_obs': depth_1d_obs_flat[i_start:i_end],
                        'isem_layer_1d': isem_layer_1d_flat[i_start:i_end],
                        'is_row_valid_all': is_row_valid_flat[i_start:i_end],
                        'row_duplicated_info': row_duplicated_info[i_start:i_end]
                    }
                    solution, _ = self.ba_layer.forward(
                        input_tensors=updated_tensors,
                        optimizer_kwargs={
                            "backward_mode": "IMPLICIT",
                            "ellipsoidal_damping": True
                        },
                    )
                    delta_rows[i_start:i_end] = torch.cat(
                        (solution['pano_xys'] - pano_xys_compact, solution['wall_biases'] - biases), 1
                    )
                    solution_pano_xys[i_start:i_end] = solution['pano_xys']
                    solution_wall_biases[i_start:i_end] = solution['wall_biases']

                pose_deltas_final, wall_deltas_final, delta_valid_final = generate_delta_bins(
                    delta_rows, is_row_valid_flat.to(torch.float16), row_duplicated_info.to(torch.float16),
                    isem_layer_1d_flat.to(torch.float32), n_batch, self.n_max_pano, self.n_max_vertex, does_sigmoid=False
                )
                if self.variant == "atlanta":
                    torch.cuda.empty_cache()

            # Manhattan embeds the mean pose update directly. Atlanta
            # passes all per-column updates through its observation encoder.
            if self.variant == "manh":
                weight = delta_valid_final.sum(2).sum(2)
                weight = torch.where(weight == 0, torch.ones_like(weight), weight)
                pose_delta_x = pose_deltas_final[..., 0] * delta_valid_final
                pose_delta_y = pose_deltas_final[..., 1] * delta_valid_final
                delta_p_xys = torch.stack((
                    pose_delta_x.sum(2).sum(2) / weight,
                    pose_delta_y.sum(2).sum(2) / weight,
                ), dim=2)

            pano_xs_compact = torch.sum(pano_xys_flat[:, :self.n_max_pano], 1)
            pano_ys_compact = torch.sum(pano_xys_flat[:, self.n_max_pano:], 1)
            pano_xys_compact = torch.cat((pano_xs_compact[:, None], pano_ys_compact[:, None]), 1)

            _, old_wall_params = extract_wall_biases_from_solution(
                wall_biases_flat, pano_xys_compact, isem_layer_1d_flat,
                wall_angles_flat, pano_rot_vec_flat, n_batch, self.n_max_vertex,
                img_size_tensor[1]
            )
            new_pano_xys_row, new_wall_biases_row = sparsify_pano_xy_wall_biases(
                solution_pano_xys[:, None, :], solution_wall_biases[:, None, :], isem_layer_1d_flat,
                self.n_max_pano, n_batch, self.n_max_vertex, img_size_tensor
            )
            _, new_wall_params = extract_wall_biases_from_solution(
                new_wall_biases_row, new_pano_xys_row, isem_layer_1d_flat,
                wall_angles_flat, pano_rot_vec_flat, n_batch, self.n_max_vertex,
                img_size_tensor[1]
            )
            mask_updated = torch.where(torch.abs(new_wall_params[:, :, 1] - old_wall_params[:, :, 1]) != 0, 1, 0)
            new_xys, mask_row = intersect_walls_batch(new_wall_params, kwargs['i_intersections'], mask_updated)
            new_xys = torch.where(mask_row[:, :, None].repeat(1, 1, 2) == 1, new_xys, x[:, :self.n_max_vertex, :])

            delta_xys = (new_xys - x[:, :self.n_max_vertex, :]) * mask_row[:, :, None]

            # Pool observations by panorama and wall.
            depth = kwargs['depth_1d_obs_noisy'].float()
            obs_xys_global = depth_to_global_xys(depth, poses_global.float(), 0.2)
            xys_local_rotated = obs_xys_global - poses_global.float()[:, :, None, :2].repeat(1, 1, depth.shape[2], 1)
            isem = kwargs['isem_layer_1d_noisy']

            isem_onehot = torch.nn.functional.one_hot(isem.to(torch.int64), self.n_max_vertex)
            xys_local_rotated_sparse = xys_local_rotated[:, :, :, None, :].repeat(
                1, 1, 1, self.n_max_vertex, 1
            ) * isem_onehot[:, :, :, :, None]
            weight = torch.sum(isem_onehot[:, :, :, :, None], dim=2)
            mean_xys_local_sparse = torch.sum(xys_local_rotated_sparse, dim=2) / torch.where(weight != 0, weight, 1)
            if self.variant == "manh":
                obs_bins = self.bins_encoder(mean_xys_local_sparse)
            else:
                obs_bins = self.bins_encoder(
                    xys_local_rotated_sparse,
                    wall_deltas_final.permute(0, 1, 3, 2) * self.delta_scale,
                    pose_deltas_final.permute(0, 1, 3, 2, 4) * self.delta_scale,
                    delta_valid_final.permute(0, 1, 3, 2),
                    isem_onehot[:, :, :, :, None],
                    kwargs['is_row_valid_all_noisy'],
                    kwargs['wall_params'],
                )
                obs_losses, delta_losses = compute_obs_bin_loss(
                    self.obs_bins_decoder, obs_bins, mean_xys_local_sparse, delta_xys, isem_onehot
                )
                obs_bins_losses = {'obs': obs_losses, 'delta': delta_losses}

            # Gather metadata in panorama-major order for both observation encoders.
            select_tokens = torch.vmap(torch.index_select, in_dims=(0, None, 0))
            wall_ids = torch.arange(self.n_max_vertex, device=device).repeat(n_batch, self.n_max_pano)
            wall_meta = select_tokens(meta_emb_all, 0, wall_ids)
            wall_meta = rearrange(wall_meta, 'b (p v) d -> b p v d', p=self.n_max_pano)
            pano_obs = obs_bins + wall_meta
            if self.variant == "atlanta":
                # The panorama encoder takes at most 100 observed walls.
                valid = rearrange(weight[..., 0] > 0, 'b p v -> (b p) v')
                pano_obs = rearrange(pano_obs, 'b p v d -> (b p) v d')
                pano_obs = shrink_sparse_tensor(pano_obs, valid, 100)
                pano_obs = rearrange(pano_obs, '(b p) v d -> b p v d', b=n_batch)
            obs_p_emb = self.obs_pano_encoder(pano_obs)

            pano_ids = torch.arange(self.n_max_pano, device=device) + self.n_max_vertex
            pano_ids = pano_ids.repeat_interleave(self.n_max_vertex).repeat(n_batch, 1)
            pano_meta = select_tokens(meta_emb_all, 0, pano_ids)
            pano_meta = rearrange(pano_meta, 'b (p v) d -> b p v d', p=self.n_max_pano)
            obs_r_emb = self.obs_room_encoder(obs_bins + pano_meta)
            obs_emb_all = torch.cat((obs_r_emb, obs_p_emb), 1)

            if self.variant == "manh":
                delta_r_emb = self.delta_r_emb_linear(delta_xys.float())
                delta_r_emb = delta_r_emb + self.mask_r_emb_linear(mask_row[:, :, None].float())
                delta_p_emb = self.delta_p_emb_linear(delta_p_xys)
                delta_emb_all = torch.cat((delta_r_emb, delta_p_emb), 1)

            if cond_dropout is not None:
                does_dropout = (torch.rand(n_batch).to(device) > cond_dropout).to(torch.float32)
                if self.variant == "manh":
                    delta_emb_all = delta_emb_all * does_dropout[:, None, None]
            else:
                does_dropout = torch.ones_like(delta_emb_all if self.variant == "manh" else obs_emb_all)
        else:
            obs_emb_all = torch.zeros_like(meta_emb_all)
            if self.variant == "manh":
                delta_emb_all = torch.zeros_like(meta_emb_all)

        if self.variant == "manh":
            cond_emb_all = meta_emb_all + delta_emb_all + obs_emb_all
        else:
            cond_emb_all = meta_emb_all + obs_emb_all

        out = input_emb + cond_emb_all + time_emb.repeat((1, input_emb.shape[1], 1))
        if self.enable_scale:
            out = out + scale_emb.repeat((1, input_emb.shape[1], 1))
        for layer in self.transformer_layers:
            out = layer(out, kwargs[f'{prefix}door_mask'], kwargs[f'{prefix}self_mask'], kwargs[f'{prefix}gen_mask'])

        out_dec = self.output_linear1(out)
        out_dec = self.activation(out_dec)
        out_dec = self.output_linear2(out_dec)
        out_dec = self.output_linear3(out_dec)

        if self.variant == "manh" and self.manh_edges:
            out_dec = manh_xy_mapping(out_dec, kwargs, is_syn=is_syn, learn_sigma=self.learn_sigma)
        return out_dec.permute(0, 2, 1), obs_bins_losses, does_dropout
