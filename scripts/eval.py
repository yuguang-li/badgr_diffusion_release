"""Score the benchmark predictions for a BADGR config."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from badgr.config_loader import load_benchmark_config
from badgr.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Same config used for inference")
    parser.add_argument("--local", action="store_true", help="Score predictions saved by infer.py --local")
    args = parser.parse_args()
    try:
        evaluate(load_benchmark_config(args.config, local=args.local))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
