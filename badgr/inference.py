"""Shared inference modes and checkpoint selection for RPLAN and ZInD."""
from pathlib import Path

import numpy as np
import torch

from badgr.data.floorplan_io import CAPACITY, Floor, input_floors
from badgr.model.inputs import model_inputs
from badgr.utils.download import benchmark_inputs, ensure_checkpoint
from badgr.utils.paths import benchmark_outputs, experiment_dir


def latest_ema(config):
    """Use the highest saved step of the newest training run for this config."""
    root = experiment_dir(config)
    rate = float(str(config.TRAIN_PARAMS["ema_rate"]).split(",")[0])
    for run in sorted(root.glob("openai_*"), reverse=True):
        # The training loop opens the optimizer file after closing all EMA files.
        steps = (p.stem[3:] for p in run.glob("opt*.pt"))
        checkpoints = {int(step): run / f"ema_{rate}_{step}.pt" for step in steps if step.isdigit()}
        for step in sorted(checkpoints, reverse=True):
            if checkpoints[step].is_file():
                return checkpoints[step]
    raise ValueError(f"No saved EMA in {root}. Train with this config or pass --local CHECKPOINT.")


def inference_weights(config):
    """Resolve a checkpoint for the selected mode, or return None for BA alone."""
    test = config.TEST_PARAMS
    mode = test["mode"]
    if mode == "ba-only":
        return None
    if mode == "badgr" and config.WEIGHT_PATH is None:
        return latest_ema(config)

    defaults = {"badgr": config.WEIGHT_PATH, "no-ba": test["plain_weights"]}
    path = Path(defaults[mode]).expanduser()
    if mode == "badgr":
        ensure_checkpoint(test["dataset"], path)
    if not path.is_file():
        if mode == "no-ba":
            raise ValueError(f"Missing checkpoint at {path}. Set TEST_PLAIN_WEIGHTS "
                             "to a checkpoint trained without BA.")
        raise ValueError(f"Missing BADGR checkpoint at {path}. Check --local or WEIGHT_PATH.")
    # The BADGR and no-BA checkpoints have identical parameter shapes.
    other = "badgr" if mode == "no-ba" else "no-ba"
    other_path = defaults[other]
    if other_path is not None and Path(other_path).is_file() and path.samefile(other_path):
        raise ValueError(f"{path} is the {other} checkpoint. Use weights trained for {mode}.")
    return path


def load_model(config, batch, device):
    """Build only the components used by the selected inference path."""
    dataset = config.TEST_PARAMS["dataset"]
    mode = config.TEST_PARAMS["mode"]
    weights = inference_weights(config)
    params = config.MODEL_PARAMS
    max_vertices, max_cameras = params["n_max_vertex"], params["n_max_pano"]
    from badgr.guided_diffusion.model_utils import create_gaussian_diffusion

    print(f"{dataset} {mode} on {device}" + (f" using {weights}" if weights else ""))
    ba = None
    if mode != "no-ba":
        from badgr.planar_ba.ba_optimizer import get_ba_layer

        ba = get_ba_layer(
            max_vertices, max_cameras, torch.tensor(config.BA_PARAMS["img_size"], device=device),
            device=device, max_iteration=100 if mode == "ba-only" else 1,
            step_size=2.0 if mode == "ba-only" else 0.8, n_mini_batch=batch,
        )
        if not callable(getattr(ba.optimizer, "_post_delta_fn", None)):
            raise ValueError("BADGR requires yuguang-li/theseus-ai with post_delta_fn. Run bash install.sh.")

    diffusion = create_gaussian_diffusion(steps=params["diffusion_steps"],
                                          noise_schedule=config.TRAIN_PARAMS["noise_schedule"])
    if mode == "ba-only":
        return None, diffusion, ba

    from badgr.model import BADGRTransformer

    state = torch.load(weights, map_location="cpu", weights_only=True)
    width = state["time_embed.0.weight"].shape[0]
    model = BADGRTransformer(
        variant=params["variant"], disable_ba=mode == "no-ba",
        in_channels=params["input_channels"], condition_channels=params["condition_channels"],
        condition_pano_channels=params["condition_pano_channels"], model_channels=width,
        out_channels=params["out_channels"], use_checkpoint=False, use_unet=params["use_unet"],
        binary=False, expand_pts=params["expand_pts"], no_pose=params["no_pose"],
        manh_edges=params["manh_edges"], n_max_vertex=max_vertices,
        n_max_pano=max_cameras, ba_layer=ba, enable_scale=False, n_ba_mini_batch=batch,
        delta_scale=params.get("delta_scale", 100.0),
    )
    model.load_state_dict(state, strict=True)
    print(f"{dataset} {model.variant} width {width}, capacity {max_vertices} vertices "
          f"and {max_cameras} cameras, device {device}")
    return model.to(device).eval(), diffusion, ba


def infer(config, *, demo=False):
    """Run the configured split or demo and return the prediction directory."""
    torch.set_num_threads(1)
    test = config.TEST_PARAMS
    dataset = test["dataset"]
    out, _ = benchmark_outputs(test, demo=demo)
    if demo:
        from badgr.demo import load_demo, save_preview

        floor, reference = load_demo(dataset)
        print("ZInD 0629, floor 2 with 10 panoramas" if dataset == "zind"
              else "RPLAN synthetic apartment with 8 rooms and 15 cameras")
        sample_floors(config, [Floor("demo", 0, lambda: floor)], out, batch=1)
        save_preview(out, dataset, floor, reference)
    else:
        inputs = benchmark_inputs(dataset, test["inputs"])
        with input_floors(inputs, dataset) as floors:
            sample_floors(config, floors[:test["limit"]], out, batch=test["batch"],
                          preview_count=test["preview_count"])
    return out


def sample_floors(config, floors, out, *, batch, preview_count=0):
    """Save one prediction per floor, using each floor's original noise seed offset."""
    if not floors:
        raise ValueError("No input floors")
    test = config.TEST_PARAMS
    dataset = test["dataset"]
    mode = test["mode"]
    device = torch.device(test["device"] or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, diffusion, ba = load_model(config, batch, device)
    out.mkdir(parents=True, exist_ok=True)
    params = config.MODEL_PARAMS
    capacity = params["n_max_vertex"], params["n_max_pano"], params["n_max_room"]
    ba_only = mode == "ba-only"
    max_vertices, max_cameras, _ = CAPACITY[dataset]
    for batch_start in range(0, len(floors), batch):
        batch_floors = floors[batch_start:batch_start + batch]
        layouts = [floor.load() for floor in batch_floors]
        inputs = [model_inputs(layout, dataset, use_ba=ba is not None, capacity=capacity)
                  for layout in layouts]
        if ba is not None:
            # Theseus constructs a fixed-size batch. Discard repeats after inference.
            inputs.extend([inputs[-1]] * (batch - len(inputs)))
        start = torch.stack([xy for xy, _ in inputs]).to(device)
        kwargs = {key: torch.stack([conditions[key] for _, conditions in inputs]).to(device)
                  for key in inputs[0][1]}
        # The plain and BA-only ZInD baselines both start directly from the layout.
        noisy = start
        if dataset == "zind" and mode == "badgr":
            # The observed input perturbation in the d2 archive is sigma=0.01727.
            # Keep camera 0 fixed. RPLAN already contains the synthetic perturbation.
            eps = torch.stack([
                torch.randn(start.shape[1:], dtype=start.dtype,
                            generator=torch.Generator().manual_seed(test["seed"] + floor.seed_offset))
                for floor in batch_floors
            ]).to(device)
            if len(batch_floors) < batch:
                eps = torch.cat([eps, eps[-1:].expand(batch - len(batch_floors), -1, -1)])
            noisy = diffusion.q_sample(start, torch.full((batch,), 10, device=device),
                                       kwargs, noise=eps, manh_edges=params["manh_edges"])
            noisy[:, :, model.n_max_vertex] = start[:, :, model.n_max_vertex]
        steps = diffusion.p_sample_loop_progressive(
            model, start.shape, ba_layer=ba, noise=noisy, clip_denoised=False,
            model_kwargs=kwargs, binary=False, manh_edges=params["manh_edges"], device=device,
            infer_mode=mode, truncated_t=1 if ba_only else 20,
            skip_door=ba_only and dataset == "zind",
        )
        for step in steps:
            prediction = step["sample"]
        xy = prediction.transpose(1, 2).cpu().numpy()
        if capacity[0] != max_vertices:
            # Always save camera rows at the benchmark offset, after its vertex slots.
            camera_rows = slice(capacity[0], capacity[0] + max_cameras)
            xy = np.concatenate((xy[:, :max_vertices], xy[:, camera_rows]), axis=1)
        for offset, (floor, result) in enumerate(zip(batch_floors, xy)):
            if not np.isfinite(result).all():
                raise ValueError(f"Non-finite prediction for {floor.key}")
            np.save(out / f"{floor.key}.npy", result)
            if batch_start + offset < preview_count:
                from badgr.visualization.preview import save_refinement

                save_refinement(out / "previews" / f"{floor.key}.png", layouts[offset], result, max_vertices)
        print(f"Finished {batch_start + len(batch_floors)}/{len(floors)}", flush=True)
