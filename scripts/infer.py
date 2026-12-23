"""Refine benchmark floors or run the demo for a BADGR config."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from badgr.config_loader import load_benchmark_config
from badgr.inference import infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Model config, e.g. model_configs/config_rplan_512.py")
    parser.add_argument("--local", nargs="?", const="latest", metavar="CHECKPOINT",
                        help="Use this config's latest EMA or a specified BADGR checkpoint and save separate predictions")
    parser.add_argument("--demo", action="store_true",
                        help="Run ZInD tour 0629 (10 panoramas) or the synthetic RPLAN apartment (15 cameras)")
    args = parser.parse_args()
    try:
        config = load_benchmark_config(args.config, local=args.local is not None)
        if args.local not in (None, "latest"):
            config.WEIGHT_PATH = Path(args.local).expanduser()
        out = infer(config, demo=args.demo)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Predictions in {out}")


if __name__ == "__main__":
    main()
