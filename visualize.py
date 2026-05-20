import argparse

from remote_sensing_segmentation.config import load_config
from remote_sensing_segmentation.inference import visualize_from_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="figures/predictions.png")
    parser.add_argument("--num-samples", type=int, default=4)
    args = parser.parse_args()
    visualize_from_config(load_config(args.config), args.checkpoint, args.out, args.num_samples)


if __name__ == "__main__":
    main()

