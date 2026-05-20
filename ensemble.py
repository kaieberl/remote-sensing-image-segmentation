import argparse

from remote_sensing_segmentation.config import load_config
from remote_sensing_segmentation.ensemble import evaluate_ensemble_from_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    evaluate_ensemble_from_config(load_config(args.config))


if __name__ == "__main__":
    main()
