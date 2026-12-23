"""Resolve data, experiment and output paths relative to the checkout."""

import os
from pathlib import Path

from dotenv import load_dotenv

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPOSITORY_ROOT / ".env", override=False)

# Optional storage overrides for the repository-relative paths in the configs.
DIRECTORY_DEFAULTS = {
    "RPLAN_PNG_DIR": "datasets/rplan/floorplan_dataset",
    "RPLAN_PROCESSED_DIR": "datasets/rplan/processed",
    "ZILLOW_PROCESSED_DIR": "datasets/zillow",
    "BADGR_CHECKPOINTS": "ckpts",
    "BADGR_BENCHMARK": "outputs/benchmark",
    "BADGR_OUTPUTS": "outputs",
    "BADGR_REFERENCES": "references",
    "BADGR_EXPERIMENTS": "experiments",
}


def env_path(name: str) -> Path:
    """Resolve a release path relative to the checkout, independent of the caller."""
    value = os.getenv(name, DIRECTORY_DEFAULTS.get(name))
    if not value:
        raise ValueError(f"Set {name} in {REPOSITORY_ROOT / '.env'} or export it in your environment.")
    return REPOSITORY_ROOT / Path(value).expanduser()


def resolve_config_path(name, value):
    if value is None and name in ("WEIGHT_PATH", "TEST_EXCLUDE"):
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty path string")
    path = Path(value).expanduser()
    for variable, directory in DIRECTORY_DEFAULTS.items():
        if path.is_relative_to(directory):
            return env_path(variable) / path.relative_to(directory)
    return REPOSITORY_ROOT / path


def experiment_dir(config):
    return env_path("BADGR_EXPERIMENTS") / Path(config.__file__).stem.removeprefix("config_")


def benchmark_outputs(test, *, demo=False):
    """Keep baseline, partial and synthetic predictions apart from full runs."""
    base = Path(test["predictions"])
    suffix = "" if test["mode"] == "badgr" else "_" + test["mode"]
    suffix += "_demo" if demo else "_smoke" if test["limit"] else ""
    predictions = base.with_name(base.name + suffix)
    name = base.name.removesuffix("_predictions") + suffix
    if test["initial"]:
        name += "_initial"
    return predictions, base.with_name(f"{name}_scores.json")
