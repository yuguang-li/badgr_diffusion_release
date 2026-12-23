"""Prepare RPLAN training files and read room contours and floor plans."""
import json
import os
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from tqdm import tqdm

from badgr.utils.download import download_rplan_reader, download_rplan_source


def check_rplan_destination(dest):
    """Keep partial datasets and caches separate from newly prepared plans."""
    if (dest / "list.txt").exists() or any(dest.glob("rplan_*")) or (dest / "failed_rplan_json").exists():
        raise ValueError(f"Incomplete data in {dest}. Choose a fresh RPLAN_PROCESSED_DIR.")


def prepare_rplan_sources(png_dir, dest):
    """Prefer local PNGs, then restore the verified training ZIP."""
    if any(png_dir.glob("*.png")):
        return convert_rplan_pngs(png_dir, dest)

    check_rplan_destination(dest)
    source = download_rplan_source()
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp, ZipFile(source) as archive:
        archive.extractall(tmp)
        # Publish the manifest last so training never reads a partial extraction.
        for name in ("rplan_json", "list.txt"):
            (Path(tmp) / name).rename(dest / name)


def convert_rplan_pngs(png_dir, dest):
    """Convert numbered PNGs and publish the accepted plans in numeric order."""
    images = list(png_dir.resolve().glob("*.png"))
    if not images or any(not image.stem.isdecimal() for image in images):
        raise ValueError(f"Place numbered RPLAN PNGs in {png_dir} or set RPLAN_PNG_DIR to their directory. "
                         f"For prepared data, set RPLAN_PROCESSED_DIR to the directory with list.txt and "
                         f"rplan_json/ or the training caches. Checked {dest}. See 'Get RPLAN' in README.md.")
    check_rplan_destination(dest)
    jobs = int(os.getenv("JOBS", "8"))
    if jobs < 1:
        raise ValueError("JOBS must be positive")

    print(f"Preparing {len(images):,} RPLAN PNGs from {png_dir} in {dest}", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    # Stage the reader's relative outputs so interrupted conversions can be retried.
    with TemporaryDirectory(dir=dest) as tmp:
        staging = Path(tmp)
        with tarfile.open(download_rplan_reader(staging)) as archive:
            archive.extractall(staging, filter="data")
        converter = next(staging.glob("*/raster_to_json.py"))
        converted = staging / "rplan_json"
        rejected = staging / "failed_rplan_json"
        converted.mkdir()
        rejected.mkdir()

        def convert(image):
            try:
                subprocess.run([sys.executable, converter, "--path", image], cwd=staging, check=True)
            except subprocess.CalledProcessError as exc:
                raise ValueError(f"RPLAN conversion failed for {image}") from exc

        with ThreadPoolExecutor(max_workers=jobs) as workers:
            for _ in tqdm(workers.map(convert, images), total=len(images), unit="plan"):
                pass

        plans = sorted(converted.glob("*.json"), key=lambda path: int(path.stem))
        if not plans:
            raise ValueError(f"The RPLAN reader rejected every PNG in {png_dir}. Check the input format.")
        manifest = staging / "list.txt"
        manifest.write_text("".join(f"{plan.name}\n" for plan in plans))
        converted.rename(dest / converted.name)
        rejected.rename(dest / rejected.name)
        manifest.rename(dest / manifest.name)
    print(f"Converted {len(plans):,} plans. Rejected {len(images) - len(plans):,}.")


def read_rplan_floorplan(filename):
    """Return room types, centered edges and boxes, and the rooms sharing each edge."""
    with open(filename) as file:
        plan = json.load(file)

    boxes = np.asarray(plan['boxes']) / 256.0
    edges = np.asarray(plan['edges'])[:, :4] / 256.0
    top_left = boxes[:, :2].min(axis=0)
    bottom_right = boxes[:, 2:].max(axis=0)
    shift = (top_left + bottom_right) / 2.0 - 0.5
    for coordinates in (boxes, edges):
        coordinates[:, :2] -= shift
        coordinates[:, 2:] -= shift
    return plan['room_type'], edges, boxes, plan['ed_rm']


def remove_duplicate_corners(contours):
    """Merge neighboring contour corners within one pixel along both axes."""
    corners = contours[:, 0, :]
    duplicates = []
    for index, corner in enumerate(corners):
        next_index = (index + 1) % len(corners)
        next_corner = corners[next_index]
        delta = next_corner - corner
        if abs(delta[0]) > 1 or abs(delta[1]) > 1:
            continue
        # Keep the incoming coordinate and align the other with the outgoing edge.
        following = corners[(index + 2) % len(corners)]
        axis = np.flatnonzero(next_corner == following)[0]
        corner[axis] = next_corner[axis]
        duplicates.append(next_index)
    return np.delete(contours, duplicates, axis=0)
