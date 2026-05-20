from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch

from .data import build_dataset
from .engine import forward_with_optional_tta
from .models import build_model
from .utils import default_device, load_checkpoint, make_rgb


@torch.no_grad()
def predict_from_config(config: dict, checkpoint: str | Path, split: str, output_dir: str | Path) -> None:
    device = torch.device(config.get("device", default_device()))
    model = build_model(config["model"]).to(device).eval()
    load_checkpoint(checkpoint, model)
    dataset = build_dataset(config, split=split, testing=(split == "test"))
    use_tta = bool(config.get("evaluation", {}).get("tta_flips", False))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for image, _, image_path in dataset:
        logits = forward_with_optional_tta(model, image.unsqueeze(0).to(device).float(), use_tta).squeeze(0).cpu()
        pred = logits.argmax(dim=0).numpy().astype(np.uint8)
        with rasterio.open(image_path, "r") as src:
            pred = cv2.resize(pred, (src.width, src.height), interpolation=cv2.INTER_NEAREST)
        output_path = output_dir / f"{Path(image_path).stem}.png"
        cv2.imwrite(str(output_path), pred)


@torch.no_grad()
def visualize_from_config(config: dict, checkpoint: str | Path, output_path: str | Path, num_samples: int = 4) -> None:
    device = torch.device(config.get("device", default_device()))
    model = build_model(config["model"]).to(device).eval()
    load_checkpoint(checkpoint, model)
    dataset = build_dataset(config, split="val")
    use_tta = bool(config.get("evaluation", {}).get("tta_flips", False))
    cols = min(num_samples, len(dataset))
    fig, axes = plt.subplots(3, cols, figsize=(cols * 1.6, 4.8))
    if cols == 1:
        axes = np.expand_dims(axes, axis=1)
    for col in range(cols):
        image, mask, _ = dataset[col]
        logits = forward_with_optional_tta(model, image.unsqueeze(0).to(device).float(), use_tta).squeeze(0).cpu()
        pred = logits.argmax(dim=0).numpy().astype(np.uint8)
        label = mask.argmax(dim=0).numpy().astype(np.uint8)
        axes[0, col].imshow(np.moveaxis(image.numpy(), 0, -1))
        axes[1, col].imshow(make_rgb(pred))
        axes[2, col].imshow(make_rgb(label))
        for row in range(3):
            axes[row, col].axis("off")
    fig.subplots_adjust(top=1, bottom=0, left=0, right=1, hspace=0.01, wspace=0.01)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
