import argparse

from remote_sensing_segmentation.config import load_config
from remote_sensing_segmentation.engine import evaluate_from_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    evaluate_from_config(load_config(args.config), args.checkpoint)


if __name__ == "__main__":
    main()

