"""Read model configs and validate settings shared by inference and evaluation."""

import ast
from pathlib import Path
from types import SimpleNamespace

from badgr.data.floorplan_io import CAPACITY
from badgr.utils.paths import env_path, resolve_config_path


def read_config_settings(path):
    """Read literal assignments without importing or executing the config."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as exc:
        raise ValueError(f"{path}:{exc.lineno}: {exc.msg}") from exc
    settings = {}
    for node in tree.body:
        where = f"{path}:{node.lineno}"
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            raise ValueError(f"{where}: expected a single NAME = value assignment")
        name = node.targets[0].id
        if name in settings:
            raise ValueError(f"{where}: duplicate setting {name}")
        try:
            value = ast.literal_eval(node.value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{where}: expected a literal value for {name}") from exc
        items = value if isinstance(value, list) else [value]
        if any(item is not None and not isinstance(item, (str, int, float)) for item in items):
            raise ValueError(f"{where}: expected a scalar or flat list for {name}")
        settings[name] = value
    return settings


def load_config(dir_exp):
    """Group flat settings for the model, training and benchmark APIs."""
    config_path = Path(dir_exp).expanduser()
    if config_path.is_dir():
        config_path = config_path / "config.py"
    if not config_path.is_file() or config_path.suffix != ".py":
        raise ValueError(f"Expected a Python config at {config_path}")
    settings = read_config_settings(config_path)
    config = SimpleNamespace(__file__=str(config_path.absolute()))
    groups = {key: {} for key in ("MODEL", "BA", "SIM", "TRAIN", "PANO", "TEST")}
    for name, value in settings.items():
        if name in ("RPLAN_PROCESSED_DIR", "ZILLOW_PROCESSED_DIR", "WEIGHT_PATH"):
            setattr(config, name, resolve_config_path(name, value))
            continue
        group, _, field = name.partition("_")
        if group not in groups or not field or not name.isupper():
            raise ValueError(f"Unknown config setting {name} in {config_path}")
        if name in ("TEST_INPUTS", "TEST_PREDICTIONS", "TEST_PLAIN_WEIGHTS", "TEST_SOURCE", "TEST_EXCLUDE"):
            value = resolve_config_path(name, value)
        elif name == "TRAIN_RESUME_CHECKPOINT" and value != "":
            value = str(resolve_config_path(name, value))
        groups[group][field.lower()] = value
    config.MODEL_PARAMS = groups["MODEL"]
    config.BA_PARAMS = groups["BA"]
    config.SIM_NOISE_PARAMS = groups["SIM"]
    config.TRAIN_PARAMS = groups["TRAIN"]
    # Older saved configs may specify their own processed directory.
    if config.TRAIN_PARAMS.get("dataset") == "rplan" and "RPLAN_PROCESSED_DIR" not in settings:
        config.RPLAN_PROCESSED_DIR = env_path("RPLAN_PROCESSED_DIR")
    if groups["PANO"]:
        config.TRAIN_PARAMS["gen_pano"] = groups["PANO"]
    config.TEST_PARAMS = groups["TEST"]
    return config


def load_benchmark_config(path, *, local=False):
    """Select matching weights and output paths for inference and scoring."""
    config = load_config(path)
    test = config.TEST_PARAMS
    if test.get("dataset") not in CAPACITY:
        raise ValueError(f"Expected TEST_DATASET to be 'zind' or 'rplan' in {path}")
    required = {"mode", "batch", "device", "limit", "seed", "inputs", "predictions", "source",
                "exclude", "include_front_door", "workers", "initial", "plain_weights", "preview_count"}
    missing = required.difference(test)
    if missing:
        names = ", ".join(f"TEST_{key.upper()}" for key in sorted(missing))
        raise ValueError(f"Missing settings in {path}: {names}")
    if test["mode"] not in ("badgr", "ba-only", "no-ba"):
        raise ValueError("TEST_MODE must be 'badgr', 'ba-only' or 'no-ba'")
    if test["mode"] != "ba-only" and config.MODEL_PARAMS.get("variant") not in ("manh", "atlanta"):
        raise ValueError("Set MODEL_VARIANT to 'manh' or 'atlanta' for your checkpoint.")
    for key in ("batch", "workers", "limit"):
        value = test[key]
        if key == "limit" and value is None:
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f"TEST_{key.upper()} must be a positive integer")
    if type(test["seed"]) is not int:
        raise ValueError("TEST_SEED must be an integer")
    count = test["preview_count"]
    if type(count) is not int or count < 0:
        raise ValueError("TEST_PREVIEW_COUNT must be a non-negative integer")
    if test["include_front_door"] and test["dataset"] != "rplan":
        raise ValueError("TEST_INCLUDE_FRONT_DOOR is only available for RPLAN")
    if local:
        if test["mode"] != "badgr":
            raise ValueError("--local requires TEST_MODE = 'badgr'.")
        config.WEIGHT_PATH = None  # Select the latest EMA for this training config.
        base = test["predictions"]
        name = base.name.removesuffix("_predictions")
        test["predictions"] = base.with_name(f"{name}_local_predictions")
    return config
