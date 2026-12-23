"""Train BADGR on RPLAN or FloorPlan60K data."""
import argparse
import inspect
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from badgr.config_loader import load_config
from badgr.utils.paths import env_path, experiment_dir


def training_data_dir(config):
    params = config.TRAIN_PARAMS
    dataset = params["dataset"]
    split = params["set_name"]
    target = params["target_set"]
    vertices = config.MODEL_PARAMS["n_max_vertex"]
    if dataset == "rplan":
        data = config.RPLAN_PROCESSED_DIR
        caches = (f"rplan_{split}_{target}_v2_{vertices}.pk", f"rplan_{target}_v2_{vertices}.npz")
        manifest, inputs = "list.txt", "rplan_json"
    elif dataset == "zillow":
        data = config.ZILLOW_PROCESSED_DIR
        stem = f"zillow_{split}_{target}_v2_{vertices}"
        caches = (stem + ".pk", stem + ".npz")
        manifest, inputs = "all_v2_300.txt", "clean"
    else:
        raise ValueError(f"Unsupported training dataset {dataset!r}. Use 'rplan' or 'zillow' (FloorPlan60K).")

    data = Path(data).expanduser().resolve()
    if all((data / f).is_file() for f in caches) or ((data / manifest).is_file() and (data / inputs).is_dir()):
        return data
    if dataset == "rplan":
        from badgr.data.rplan.preprocessing import prepare_rplan_sources

        prepare_rplan_sources(env_path("RPLAN_PNG_DIR"), data)
        return data
    raise ValueError(f"Expected {manifest} and {inputs}/ or both {caches[0]} and {caches[1]} in {data}. "
                     "Check ZILLOW_PROCESSED_DIR in your config. See README.md.")


def run_training(config_path):
    config = load_config(config_path)
    if "dataset" not in config.TRAIN_PARAMS:
        raise ValueError(f"Expected a training config with TRAIN_DATASET in {config_path}. "
                         "For RPLAN training use model_configs/config_rplan_1k.py.")
    if config.MODEL_PARAMS.get("variant") not in ("manh", "atlanta"):
        raise ValueError("Set MODEL_VARIANT to 'manh' or 'atlanta' for training.")
    batch = config.TRAIN_PARAMS["batch_size"]
    mini = config.BA_PARAMS["n_mini_batch_size"]
    if batch <= 0 or (batch > mini and batch % mini):
        raise ValueError(f"Use a positive batch size up to {mini} or a multiple of {mini} for bundle adjustment.")
    max_steps = config.TRAIN_PARAMS.get("max_steps")
    if max_steps is not None and max_steps < 1:
        raise ValueError("TRAIN_MAX_STEPS must be positive or None")
    interval = config.TRAIN_PARAMS.get("preview_interval", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("TRAIN_PREVIEW_INTERVAL must be a non-negative integer")
    data_dir = training_data_dir(config)

    import torch
    import theseus
    from badgr.guided_diffusion import logger
    from badgr.utils import distributed

    if "post_delta_fn" not in inspect.signature(theseus.LevenbergMarquardt).parameters:
        raise ValueError("BADGR requires yuguang-li/theseus-ai with post_delta_fn. Run bash install.sh.")
    if torch.cuda.is_available():
        try:
            from theseus.extlib import cusolver_lu_solver, mat_mult  # noqa: F401 - verify both compiled extensions load
        except ImportError as exc:
            raise ValueError(f"Missing Theseus CUDA extensions ({exc}). "
                             "Run bash install.sh --rebuild with the GPU visible.") from exc
    distributed.setup_dist()
    try:
        formats = ["stdout", "log", "csv"]
        if torch.cuda.is_available():
            formats.append("tensorboard")
        run_dir = experiment_dir(config)
        with logger.scoped_configure(dir=str(run_dir), format_strs=formats):
            shutil.copyfile(config.__file__, Path(logger.get_dir()) / "config.py")
            logger.log(f"Config {config_path}, data {data_dir}, batch size {batch}, "
                       f"max steps {max_steps}, device {distributed.dev()}")
            train(config, data_dir)
    finally:
        torch.distributed.destroy_process_group()


def train(config, data_dir):
    import torch
    from badgr.guided_diffusion import logger
    from badgr.guided_diffusion.model_utils import create_model_and_diffusion, extract_model_params_from_config
    from badgr.guided_diffusion.resample import create_named_schedule_sampler
    from badgr.guided_diffusion.train_util import TrainLoop, log_git_status
    from badgr.planar_ba.ba_optimizer import get_ba_layer
    from badgr.utils import distributed

    params = config.TRAIN_PARAMS
    ba = config.BA_PARAMS
    binary = config.MODEL_PARAMS["binary"]
    device = distributed.dev()
    log_git_status()
    logger.log("creating model and diffusion...")

    ba_layer = get_ba_layer(
        ba["n_max_vertex"],
        ba["n_max_pano"],
        torch.tensor(ba["img_size"], device=device),
        device=device,
        vis_debug=False,
        max_iteration=1,
        step_size=0.8,
        n_mini_batch=min(ba["n_mini_batch_size"], params["batch_size"]),
    )
    model, diffusion = create_model_and_diffusion(
        **extract_model_params_from_config(config), ba_layer=ba_layer,
        enable_scale=False, n_ba_mini_batch=ba["n_mini_batch_size"],
    )

    model.to(device)
    schedule_sampler = create_named_schedule_sampler(params["schedule_sampler"], diffusion, params["sampler_first_n"])

    logger.log("creating data loader...")
    options = dict(
        batch_size=params["batch_size"],
        target_set=params["target_set"],
        set_name=params["set_name"],
        # Bundle adjustment processes fixed-size batches.
        drop_last=True,
    )
    if params["dataset"] == "rplan":
        from badgr.data.rplan.dataset import create_rplan_dataloader
        data = create_rplan_dataloader(data_dir, config, **options)
    else:
        from badgr.data.floorplan60k.dataset import create_floorplan60k_dataloader
        data = create_floorplan60k_dataloader(data_dir, binary, config, txt_path=data_dir / "all_v2_300.txt", **options)

    logger.log("training...")
    TrainLoop(
        model=model,
        ba_layer=ba_layer,
        diffusion=diffusion,
        data=data,
        sim_noise_config=config.SIM_NOISE_PARAMS,
        batch_size=params["batch_size"],
        microbatch=params["microbatch"],
        lr=params["lr"],
        ema_rate=params["ema_rate"],
        log_interval=params["log_interval"],
        save_interval=params["save_interval"],
        preview_interval=params.get("preview_interval", 0),
        resume_checkpoint=params["resume_checkpoint"],
        use_fp16=params["use_fp16"],
        fp16_scale_growth=params["fp16_scale_growth"],
        schedule_sampler=schedule_sampler,
        weight_decay=params["weight_decay"],
        lr_anneal_steps=params["lr_anneal_steps"],
        binary=binary,
    ).run_loop(config, max_steps=params.get("max_steps"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Training config, e.g. model_configs/config_rplan_1k.py")
    args = parser.parse_args()
    try:
        run_training(args.config)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
