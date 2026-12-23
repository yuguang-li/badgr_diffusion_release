"""Evaluate predicted or initial geometry against matching trusted references."""
import json
import multiprocessing
import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from badgr.data.floorplan_io import CAPACITY, archive_files, input_floors
from badgr.evaluation.metrics import compute_camera_and_floorplan_errors
from badgr.utils.download import benchmark_inputs, scoring_source
from badgr.utils.paths import benchmark_outputs


@dataclass(frozen=True)
class ScoreOptions:
    """Select the reference archive, prediction source and reporting options for a split."""

    dataset: str
    source: Path
    inputs: Path | None = None
    member: str = ""
    predictions: Path | None = None
    initial: bool = False
    archived: bool = False
    exclude: Path | None = None
    include_front_door: bool = False
    zind_json: Path | None = None
    workers: int = 4
    preview_count: int = 0
    preview_dir: Path | None = None


def evaluate(config):
    """Resolve inputs and write scores for a complete benchmark run."""
    test = config.TEST_PARAMS
    dataset = test["dataset"]
    predictions, out = benchmark_outputs(test)
    if test["limit"] is not None:
        raise ValueError("Scoring requires all floors. Set TEST_LIMIT = None and run inference again.")
    if not test["initial"] and not predictions.is_dir():
        raise ValueError(f"Missing predictions in {predictions}. Run scripts/infer.py with the same config first.")
    inputs = benchmark_inputs(dataset, test["inputs"])
    source, member = scoring_source(dataset, test["source"], test["exclude"])
    options = ScoreOptions(
        dataset=dataset, inputs=inputs, source=source, member=member, exclude=test["exclude"],
        predictions=predictions, initial=test["initial"], include_front_door=test["include_front_door"],
        workers=test["workers"], preview_count=test["preview_count"],
        preview_dir=out.with_name(out.stem + "_previews"),
    )
    write_scores(options, out)


def write_scores(options, out):
    """Write per-floor metrics to JSON and print the aggregate scores."""
    result = score(options)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2))
    print(f"Scores in {out}")


def score(args):
    """Match floors to references and summarize successful and selected results."""
    torch.set_num_threads(1)
    excluded = set()
    if args.exclude:
        excluded = {s.strip().replace(",", "_") for s in args.exclude.read_text().splitlines()}
    starts = None
    if args.inputs:
        starts = {}
        with input_floors(args.inputs, args.dataset) as inputs:
            for i, floor in enumerate(inputs):
                data = floor.load()
                polygons = None
                if args.preview_dir is not None and i < args.preview_count:
                    polygons = data["polygon_classes"], data["polygon_vertex_counts"]
                starts[floor.key] = data["vertices_init"], data["camera_translations_init"], polygons
    items = ((args, key, content, starts[key] if starts is not None else None)
             for key, content in archive_files(args.source, args.member, starts))
    if args.workers == 1:
        floors = dict(map(score_floor, items))
    else:
        with multiprocessing.Pool(args.workers) as pool:
            floors = dict(pool.imap(score_floor, items))
    if starts is not None and starts.keys() != floors.keys():
        raise ValueError(f"Missing reference floors: {sorted(starts.keys() - floors.keys())}")
    successful = {key: row for key, row in floors.items() if row["status"] == "ok"}
    selected = [row for key, row in successful.items() if key not in excluded]
    if not selected:
        raise ValueError("No scored floors. Check the source and exclusion list.")
    summary = dict(
        dataset=args.dataset, units="cm" if args.dataset == "zind" else "%",
        mode="start" if args.initial else "archived" if args.archived else "fresh",
        include_front_door=args.include_front_door, total=len(floors),
        failed=sorted(floors.keys() - successful.keys()), excluded=sorted(floors.keys() & excluded),
        all=aggregate(list(successful.values())), selected=aggregate(selected),
    )
    if args.zind_json:
        capped = [row for row in selected if row["max_per_partial_room"] <= 2]
        if capped:
            summary["at_most_two"] = aggregate(capped)
    return dict(summary=summary, floors=floors)


def score_floor(item):
    """Validate one reference and score initial, archived or newly predicted geometry."""
    options, key, content, start = item
    data = pickle.loads(content)
    conditions = data["model_kwargs"]
    max_vertices, max_cameras, _ = CAPACITY[options.dataset]
    if start is not None:
        # The same floor can have multiple archived camera draws.
        vertices, translations, polygons = start
        camera_rows = slice(max_vertices, max_vertices + len(translations))
        initial_xy = data["start"][0].T.numpy()
        if (int(conditions["n_panos"]) != len(translations)
                or int(conditions["room_types"][:max_vertices].sum()) != len(vertices)
                or not np.allclose(initial_xy[:len(vertices)], vertices)
                or not np.allclose(initial_xy[camera_rows], translations)):
            raise ValueError(f"Reference archive has a different initialization for {key}")
    reference_xy = data["gt"][0].T.numpy()
    if options.initial:
        prediction_xy = data["start"][0].T.numpy()
    elif options.archived:
        if data.get("sample_ba_diff") is None:
            raise ValueError(f"No archived trajectory for {key}. Use --predictions or --initial.")
        prediction_xy = data["sample_ba_diff"][-1, 0].numpy()
    else:
        prediction_xy = np.load(options.predictions / f"{key}.npy", allow_pickle=False)
    if (reference_xy.shape != (max_vertices + max_cameras, 2)
            or prediction_xy.shape != reference_xy.shape or not np.isfinite(prediction_xy).all()):
        raise ValueError(f"Invalid floor or prediction {key}")
    if start is not None and polygons is not None:
        from badgr.visualization.preview import save_comparison

        save_comparison(options.preview_dir / f"{key}.png", *polygons, {
            "Initial" if options.initial else "Prediction": (prediction_xy, prediction_xy[camera_rows]),
            "Ground truth": (reference_xy, reference_xy[camera_rows]),
        })
    result = compute_camera_and_floorplan_errors(
        prediction_xy, reference_xy, conditions, n_max_vertex=max_vertices,
        include_front_door=options.include_front_door,
    )
    if result is None:
        return key, {"status": "alignment_failed"}
    scale = float(conditions["scale"]) * 100 if options.dataset == "zind" else 100 / 1.6
    metrics = dict(
        status="ok", panos=len(result["pose_dist"]), walls=len(result["fp_dist"]),
        translation=floor_stats(result["pose_dist"] * scale),
        visible=floor_stats(result["fp_dist_vis"] * scale),
        invisible=floor_stats(result["fp_dist_invis"] * scale),
        invisible_fraction=float(result["invis_ratio"]),
    )
    if options.dataset == "zind":
        metrics["rotation"] = floor_stats(np.asarray(result["pose_degs"]))
        if options.zind_json:
            metrics["max_per_partial_room"] = max_panos_per_room(options.zind_json, key, conditions["pano_orders"])
    return key, metrics


def aggregate(rows):
    """Summarize per-floor statistics with equal weight for each contributing floor."""
    summary = {"floors": len(rows)}
    for name in ("walls", "panos", "invisible_fraction"):
        summary[name] = float(np.mean([row[name] for row in rows]))
    for name in ("translation", "rotation", "visible", "invisible"):
        values = np.asarray([row[name] for row in rows if row.get(name) is not None])
        if len(values):
            mean, _, std, p90 = values.mean(axis=0)
            summary[name] = dict(n=len(values), mean=mean, median=np.median(values[:, 1]),
                                 std=std, p90=p90)
    return summary


def floor_stats(array):
    """Return mean, median, standard deviation and 90th percentile, or None for empty data."""
    if len(array) == 0:
        return None
    return [float(np.mean(array)), float(np.median(array)), float(np.std(array)),
            float(np.percentile(array, 90))]


def max_panos_per_room(root, key, orders):
    """Count the most selected cameras in any one ZInD partial room."""
    tour = key.split("_")[0]
    merger = json.loads((root / tour / "zind_data.json").read_text())["merger"]
    rooms = {int(pano.split("_")[-1]): (floor, room, partial)
             for floor, complete in merger.items()
             for room, parts in complete.items()
             for partial, cameras in parts.items()
             for pano in cameras if pano.startswith("pano_")}
    return max(Counter(rooms[int(order)] for order in orders).values())
