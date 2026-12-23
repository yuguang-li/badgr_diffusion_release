import badgr.guided_diffusion.gaussian_diffusion as gd
from badgr.guided_diffusion.respace import SpacedDiffusion, space_timesteps
from badgr.model import BADGRTransformer


def extract_model_params_from_config(config):
    """Select model and training settings accepted by create_model_and_diffusion."""
    keys = (
        "variant", "delta_scale", "use_checkpoint", "input_channels", "condition_channels",
        "condition_pano_channels", "out_channels", "use_unet", "num_channels", "binary",
        "expand_pts", "manh_edges", "no_pose", "learn_sigma", "diffusion_steps",
        "noise_schedule", "timestep_respacing", "use_kl", "predict_xstart",
        "rescale_timesteps", "rescale_learned_sigmas",
        "other_loss_types", "n_max_vertex", "n_max_pano",
    )
    params = config.MODEL_PARAMS | config.TRAIN_PARAMS
    return {key: params[key] for key in keys if key in params}


def create_model_and_diffusion(
        input_channels=18,
        condition_channels=89,
        condition_pano_channels=89,
        num_channels=512,
        out_channels=2,
        disable_ba=False,
        use_checkpoint=False,
        use_unet=False,
        learn_sigma=False,
        diffusion_steps=1000,
        noise_schedule='cosine',
        timestep_respacing='',
        use_kl=False,
        predict_xstart=False,
        rescale_timesteps=False,
        rescale_learned_sigmas=False,
        binary=False,
        expand_pts=False,
        manh_edges=False,
        no_pose=False,
        enable_scale=False,
        other_loss_types=[],
        n_max_pano=20,
        n_max_vertex=100,
        ba_layer=None,
        n_ba_mini_batch=8,
        delta_scale=100.0,
        *,
        variant,
):
    model = BADGRTransformer(
        variant=variant, in_channels=input_channels, condition_channels=condition_channels,
        condition_pano_channels=condition_pano_channels, model_channels=num_channels,
        out_channels=out_channels, use_checkpoint=use_checkpoint, use_unet=use_unet,
        binary=binary, expand_pts=expand_pts, no_pose=no_pose, manh_edges=manh_edges,
        n_max_vertex=n_max_vertex, n_max_pano=n_max_pano, disable_ba=disable_ba,
        ba_layer=ba_layer, enable_scale=enable_scale, n_ba_mini_batch=n_ba_mini_batch,
        delta_scale=delta_scale,
    )

    diffusion = create_gaussian_diffusion(
        steps=diffusion_steps,
        learn_sigma=learn_sigma,
        noise_schedule=noise_schedule,
        use_kl=use_kl,
        predict_xstart=predict_xstart,
        rescale_timesteps=rescale_timesteps,
        rescale_learned_sigmas=rescale_learned_sigmas,
        timestep_respacing=timestep_respacing,
        other_loss_types=other_loss_types
    )
    return model, diffusion


def create_gaussian_diffusion(
        *,
        steps=1000,
        learn_sigma=False,
        sigma_small=False,
        noise_schedule="cosine",
        use_kl=False,
        predict_xstart=False,
        rescale_timesteps=False,
        rescale_learned_sigmas=False,
        timestep_respacing="",
        other_loss_types=[]
):
    betas = gd.get_named_beta_schedule(noise_schedule, steps)
    if use_kl:
        loss_type = gd.LossType.RESCALED_KL
    elif rescale_learned_sigmas:
        loss_type = gd.LossType.RESCALED_MSE
    else:
        loss_type = gd.LossType.MSE
    if not timestep_respacing:
        timestep_respacing = [steps]
    return SpacedDiffusion(
        use_timesteps=space_timesteps(steps, timestep_respacing), # Return a set of re-sampled steps
        betas=betas,
        model_mean_type=(
            gd.ModelMeanType.EPSILON if not predict_xstart else gd.ModelMeanType.START_X
        ),
        model_var_type=(
            (
                gd.ModelVarType.FIXED_LARGE
                if not sigma_small
                else gd.ModelVarType.FIXED_SMALL
            )
            if not learn_sigma
            else gd.ModelVarType.LEARNED_RANGE
        ),
        loss_type=loss_type,
        rescale_timesteps=rescale_timesteps,
        other_loss_types=other_loss_types
    )
