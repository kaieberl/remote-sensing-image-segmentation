from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm

from .data import build_loader
from .engine import forward_with_optional_tta
from .metrics import MeanIoU
from .models import build_model
from .utils import default_device, load_checkpoint


@torch.no_grad()
def evaluate_ensemble_from_config(config: dict) -> float:
    device = torch.device(config.get("device", default_device()))
    models = []
    for member in config["ensemble"]:
        model = build_model(member["model"]).to(device).eval()
        load_checkpoint(Path(member["checkpoint"]), model)
        models.append(model)
    loader = build_loader(config, "val", shuffle=False)
    metric = MeanIoU(num_classes=int(config.get("num_classes", 9)))
    use_tta = bool(config.get("evaluation", {}).get("tta_flips", False))
    for images, masks, _ in tqdm(loader, desc="ensemble-eval"):
        images = images.to(device).float()
        masks = masks.to(device).float()
        probs = [torch.softmax(forward_with_optional_tta(model, images, use_tta), dim=1) for model in models]
        metric.update(torch.stack(probs, dim=0).sum(dim=0), masks)
    miou, per_class = metric.compute()
    print(f"ensemble_mIoU={miou:.4f} per_class={per_class}")
    return miou

