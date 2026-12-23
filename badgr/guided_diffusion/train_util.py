import copy
import functools
import os
from pathlib import Path

import blobfile as bf
import git
import torch
import torch.distributed as dist
from torch.nn.parallel.distributed import DistributedDataParallel as DDP
from torch.optim import AdamW

from badgr.data.augmentation import drop_out_on_rendered
from badgr.guided_diffusion import logger
from badgr.guided_diffusion.mixed_precision import MixedPrecisionTrainer
from badgr.guided_diffusion.resample import LossAwareSampler, UniformSampler
from badgr.model.nn import update_ema
from badgr.simulation.renderer import CudaRendererWithNoise
from badgr.utils import distributed


class TrainLoop:
    def __init__(
            self,
            *,
            model,
            ba_layer,
            diffusion,
            data,
            sim_noise_config,
            batch_size,
            microbatch,
            lr,
            ema_rate,
            log_interval,
            save_interval,
            resume_checkpoint,
            preview_interval=0,
            use_fp16=False,
            fp16_scale_growth=1e-3,
            schedule_sampler=None,
            weight_decay=0.0,
            lr_anneal_steps=0,
            binary=None,
    ):
        self.binary = binary
        self.model = model
        self.ba_layer = ba_layer
        self.diffusion = diffusion
        self.data = data
        self.sim_noise_config = sim_noise_config
        self.batch_size = batch_size
        self.microbatch = microbatch if microbatch > 0 else batch_size
        self.lr = lr
        self.lr_orig = lr
        self.ema_rate = (
            [ema_rate]
            if isinstance(ema_rate, float)
            else [float(x) for x in ema_rate.split(",")]
        )
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.preview_interval = preview_interval
        self.resume_checkpoint = resume_checkpoint
        self.use_fp16 = use_fp16
        self.fp16_scale_growth = fp16_scale_growth
        self.schedule_sampler = schedule_sampler or UniformSampler(diffusion)
        self.weight_decay = weight_decay
        self.lr_anneal_steps = lr_anneal_steps

        self.step = 0
        self.resume_step = 0
        self.global_batch = self.batch_size * dist.get_world_size()

        self.cuda_renderer = CudaRendererWithNoise(
            sim_noise_config['noise_ratio'],
            sim_noise_config['noise_mean'],
            sim_noise_config['noise_std'],
            sim_noise_config['depth_thresh'],
            sim_noise_config['n_line_sample'],
            sim_noise_config['n_mini_batch_size'],
        )

        self._load_and_sync_parameters()
        self.mp_trainer = MixedPrecisionTrainer(
            model=self.model,
            use_fp16=self.use_fp16,
            fp16_scale_growth=fp16_scale_growth,
        )

        self.opt = AdamW(
            self.mp_trainer.master_params, lr=self.lr, weight_decay=self.weight_decay
        )
        if self.resume_step:
            self._load_optimizer_state()
            # Model was resumed, either due to a restart or a checkpoint
            # being specified at the command line.
            self.ema_params = [
                self._load_ema_parameters(rate) for rate in self.ema_rate
            ]
        else:
            self.ema_params = [
                copy.deepcopy(self.mp_trainer.master_params)
                for _ in range(len(self.ema_rate))
            ]

        if torch.cuda.is_available():
            self.use_ddp = True
            self.ddp_model = DDP(
                self.model,
                device_ids=[distributed.dev()],
                output_device=distributed.dev(),
                broadcast_buffers=False,
                bucket_cap_mb=128,
                find_unused_parameters=True,
            )
        else:
            if dist.get_world_size() > 1:
                logger.warn(
                    "Distributed training requires CUDA. "
                    "Gradients will not be synchronized properly!"
                )
            self.use_ddp = False
            self.ddp_model = self.model

    def _load_and_sync_parameters(self):
        resume_checkpoint = self.resume_checkpoint

        if resume_checkpoint:
            self.resume_step = parse_resume_step_from_filename(resume_checkpoint)
            logger.log(f"loading model from checkpoint: {resume_checkpoint}...")
            loaded_state = distributed.load_state_dict(
                resume_checkpoint, map_location=distributed.dev()
            )
            exclusion_list = ['delta_r_emb_linear', 'delta_p_emb_linear', 'output_linear1']
            list_params = {}
            model_state = self.model.state_dict()
            for name, param in loaded_state.items():
                should_skip = False
                for item in exclusion_list:
                    if item in name:
                        should_skip = True
                if name not in model_state or should_skip:
                    continue
                list_params[name] = param
            model_state.update(list_params)
            self.model.load_state_dict(model_state)

        distributed.sync_params(self.model.parameters())

    def _load_ema_parameters(self, rate):
        ema_params = copy.deepcopy(self.mp_trainer.master_params)

        main_checkpoint = self.resume_checkpoint
        ema_checkpoint = find_ema_checkpoint(main_checkpoint, self.resume_step, rate)
        if ema_checkpoint:
            if dist.get_rank() == 0:
                logger.log(f"loading EMA from checkpoint: {ema_checkpoint}...")
                state_dict = distributed.load_state_dict(
                    ema_checkpoint, map_location=distributed.dev()
                )
                ema_params = self.mp_trainer.state_dict_to_master_params(state_dict)

        distributed.sync_params(ema_params)
        return ema_params

    def _load_optimizer_state(self):
        main_checkpoint = self.resume_checkpoint
        opt_checkpoint = bf.join(
            bf.dirname(main_checkpoint), f"opt{self.resume_step:06}.pt"
        )
        if bf.exists(opt_checkpoint):
            logger.log(f"loading optimizer state from checkpoint: {opt_checkpoint}")
            state_dict = distributed.load_state_dict(
                opt_checkpoint, map_location=distributed.dev()
            )
            self.opt.load_state_dict(state_dict)

    def run_loop(self, config, max_steps=None):
        while (max_steps is None or self.step < max_steps) and (
                not self.lr_anneal_steps
                or self.step + self.resume_step < self.lr_anneal_steps
        ):
            batch, cond = next(self.data)

            ba_config = config.BA_PARAMS if self.ba_layer else None
            self.run_step(batch, cond, ba_config, manh_edges=config.MODEL_PARAMS['manh_edges'])

            if self.step < 500:
                self.lr = self.lr_orig / 500 * self.step
            if self.step == 500:
                self.lr = self.lr_orig
            if self.step % config.TRAIN_PARAMS['lr_rate_reduction_steps'] == 0:
                self.lr = self.lr_orig * (config.TRAIN_PARAMS['lr_rate_reduction'] ** (
                            self.step // config.TRAIN_PARAMS['lr_rate_reduction_steps']))

            if self.step % config.TRAIN_PARAMS['lr_rate_reduction_steps'] == 0 or self.opt.param_groups[0] != self.lr:
                logger.log(f"Step {self.step}: Updating learning rate to {self.lr}")
                for param_group in self.opt.param_groups:
                    param_group["lr"] = self.lr
            if self.step % self.log_interval == 0:
                logger.dumpkvs()
            if self.step % self.save_interval == 0:
                self.save()
                # Run for a finite amount of time in integration tests.
                if os.environ.get("DIFFUSION_TRAINING_TEST", "") and self.step > 0:
                    return
            self.step += 1
        # Save the last checkpoint if it wasn't already saved.
        if (self.step - 1) % self.save_interval != 0:
            self.save()

    def run_step(self, batch, cond, ba_config, manh_edges=False):
        self.forward_backward(batch, cond, ba_config, manh_edges=manh_edges)

        try:
            took_step, grad_norm = self.mp_trainer.optimize(self.opt)
        except FloatingPointError as e:
            logger.log(f"Skipping this step. {e}")
            logger.log(f"{cond['idx'].int().cpu().numpy()}")
            return
        if took_step:
            self._update_ema()
        self._anneal_lr()
        self.log_step()

    def forward_backward(self, batch, cond, ba_config, manh_edges=False):
        self.mp_trainer.zero_grad()
        for i in range(0, batch.shape[0], self.microbatch):
            micro = batch[i: i + self.microbatch].to(distributed.dev())
            model_kwargs = {
                k: v[i: i + self.microbatch].to(distributed.dev())
                for k, v in cond.items()
            }

            with torch.no_grad():
                per_pano_renders = self.cuda_renderer.render_noisy_batch(model_kwargs)
                if self.sim_noise_config.get('enable_render_dropout', False):
                    drop_out_on_rendered(per_pano_renders, self.sim_noise_config)

            model_kwargs['depth_1d_obs_noisy'] = per_pano_renders['rs_noisy']
            model_kwargs['isem_layer_1d_noisy'] = per_pano_renders['ilines_noisy']
            model_kwargs['is_row_valid_all_noisy'] = per_pano_renders['row_valid_noisy']

            model_kwargs['depth_1d_obs'] = per_pano_renders['rs_clean']
            model_kwargs['isem_layer_1d'] = per_pano_renders['ilines_clean']
            model_kwargs['is_row_valid_all'] = per_pano_renders['row_valid_clean']

            last_batch = (i + self.microbatch) >= batch.shape[0]
            t, weights = self.schedule_sampler.sample(micro.shape[0], distributed.dev())

            preview = None
            step = self.step + self.resume_step
            if i == 0 and self.preview_interval and step % self.preview_interval == 0 and dist.get_rank() == 0:
                from badgr.visualization.preview import save_training_preview

                path = Path(logger.get_dir()) / "previews" / f"step_{step:06d}.png"
                preview = functools.partial(save_training_preview, path, cond, self.model.n_max_vertex)

            compute_losses = functools.partial(
                self.diffusion.training_losses,
                self.ddp_model,
                micro,
                t,
                model_kwargs=model_kwargs,
                binary=self.binary,
                manh_edges=manh_edges,
                ba_layer=self.ba_layer,
                cond_dropout=None if ba_config is None else ba_config['dropout'],
                pano_weight=1.0 if ba_config is None else ba_config['pano_weight'],
                reproj_weight=0.0 if ba_config is None else ba_config['reproj_weight'],
                step=self.step,
                preview=preview,
            )

            if last_batch or not self.use_ddp:
                losses = compute_losses()
            else:
                with self.ddp_model.no_sync():
                    losses = compute_losses()

            if isinstance(self.schedule_sampler, LossAwareSampler):
                self.schedule_sampler.update_with_local_losses(
                    t, losses["loss"].detach()
                )

            loss = (losses["loss"] * weights).mean()
            log_loss_dict(
                self.diffusion, t, {k: v * weights for k, v in losses.items()}, self.lr
            )
            self.mp_trainer.backward(loss)
        torch.cuda.empty_cache()

    def _update_ema(self):
        for rate, params in zip(self.ema_rate, self.ema_params):
            update_ema(params, self.mp_trainer.master_params, rate=rate)

    def _anneal_lr(self):
        if not self.lr_anneal_steps:
            return
        frac_done = (self.step + self.resume_step) / self.lr_anneal_steps
        lr = self.lr * (1 - frac_done)
        for param_group in self.opt.param_groups:
            param_group["lr"] = lr

    def log_step(self):
        logger.logkv("step", self.step + self.resume_step)
        logger.logkv("samples", (self.step + self.resume_step + 1) * self.global_batch)

    def save(self):
        def save_checkpoint(rate, params):
            state_dict = self.mp_trainer.master_params_to_state_dict(params)
            if dist.get_rank() == 0:
                logger.log(f"saving model {rate}...")
                if not rate:
                    filename = f"model{(self.step + self.resume_step):06d}.pt"
                else:
                    filename = f"ema_{rate}_{(self.step + self.resume_step):06d}.pt"
                with bf.BlobFile(bf.join(logger.get_dir(), filename), "wb") as f:
                    torch.save(state_dict, f)

        save_checkpoint(0, self.mp_trainer.master_params)
        for rate, params in zip(self.ema_rate, self.ema_params):
            save_checkpoint(rate, params)

        if dist.get_rank() == 0:
            with bf.BlobFile(
                    bf.join(logger.get_dir(), f"opt{(self.step + self.resume_step):06d}.pt"),
                    "wb",
            ) as f:
                torch.save(self.opt.state_dict(), f)

        dist.barrier()


def parse_resume_step_from_filename(filename):
    """
    Parse filenames of the form path/to/modelNNNNNN.pt, where NNNNNN is the
    checkpoint's number of steps.
    """
    split = filename.split("model")
    if len(split) < 2:
        return 0
    split1 = split[-1].split(".")[0]
    try:
        return int(split1)
    except ValueError:
        return 0


def find_ema_checkpoint(main_checkpoint, step, rate):
    if main_checkpoint is None:
        return None
    filename = f"ema_{rate}_{(step):06d}.pt"
    path = bf.join(bf.dirname(main_checkpoint), filename)
    if bf.exists(path):
        return path
    return None


def log_loss_dict(diffusion, ts, losses, lr):
    logger.logkv('lr', lr)
    for key, values in losses.items():
        steps = ts
        if key == "mse_dec_pano":
            # A floor with just the fixed camera has no panorama error to report.
            valid = ~torch.isnan(values)
            values = values[valid]
            if not values.numel():
                continue
            steps = ts[valid]
        logger.logkv_mean(key, values.mean().item())
        for sub_t, sub_loss in zip(steps.cpu().numpy(), values.detach().cpu().numpy()):
            quartile = int(10 * sub_t / diffusion.num_timesteps)
            logger.logkv_mean(f"{key}_q{quartile}", sub_loss)

            if sub_t < 10:
                logger.logkv_mean(f'{key}_last10', sub_loss)


def log_git_status():
    try:
        repo = git.Repo(search_parent_directories=True)
    except git.InvalidGitRepositoryError:
        return
    branch = 'detached' if repo.head.is_detached else repo.active_branch.name
    hash = repo.head.object.hexsha
    repo_info = repo.head.object.repo
    git_info = f'Repo: {repo_info} \n Branch: {branch} \n Commit: {hash}'
    logger.log(f"Git status: {git_info}")
