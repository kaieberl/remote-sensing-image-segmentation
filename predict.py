import argparse

from remote_sensing_segmentation.config import load_config
from remote_sensing_segmentation.inference import predict_from_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", default="predictions")
    args = parser.parse_args()
    predict_from_config(load_config(args.config), args.checkpoint, args.split, args.out)


if __name__ == "__main__":
    main()

