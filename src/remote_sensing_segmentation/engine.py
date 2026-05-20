from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm

from .data import build_loader
from .losses import build_loss
from .metrics import MeanIoU
from .models import build_model
from .utils import default_device, load_checkpoint, save_checkpoint, set_seed


def train_from_config(config: dict) -> Path:
    set_seed(int(config.get("seed", 42)))
    device = torch.device(config.get("device", default_device()))
    model = build_model(config["model"]).to(device)
    train_loader = build_loader(config, "train", shuffle=True)
    val_loader = build_loader(config, "val", shuffle=False)
    criterion = build_loss(config.get("loss"))
    optimizer = build_optimizer(model, config.get("optimizer", {}))
    scheduler = build_scheduler(optimizer, config.get("scheduler", {}), max_epochs=int(config["training"]["epochs"]))
    output_dir = Path(config.get("output_dir", "outputs")) / config.get("experiment_name", config["model"]["name"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_miou = -1.0
    epochs = int(config["training"]["epochs"])
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, config)
        val_miou = evaluate_model(model, val_loader, device, int(config["model"].get("num_classes", 9)), config)
        if scheduler is not None:
            scheduler.step()
        print(f"epoch={epoch + 1} train_loss={train_loss:.4f} val_miou={val_miou:.4f}")
        if val_miou > best_miou:
            best_miou = val_miou
            save_checkpoint(output_dir / "best.pth", model, epoch + 1, best_miou, config)
    save_checkpoint(output_dir / "last.pth", model, epochs, best_miou, config)
    return output_dir / "best.pth"


def evaluate_from_config(config: dict, checkpoint: str | Path) -> float:
    device = torch.device(config.get("device", default_device()))
    model = build_model(config["model"]).to(device)
    load_checkpoint(checkpoint, model)
    val_loader = build_loader(config, "val", shuffle=False)
    return evaluate_model(model, val_loader, device, int(config["model"].get("num_classes", 9)), config)


def build_optimizer(model: torch.nn.Module, config: dict) -> torch.optim.Optimizer:
    trainable = [param for param in model.parameters() if param.requires_grad]
    name = config.get("name", "adamw")
    lr = float(config.get("lr", 3e-4))
    weight_decay = float(config.get("weight_decay", 0.01))
    if name == "adam":
        return torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict, max_epochs: int):
    if not config or config.get("name") in (None, "none"):
        return None
    if config.get("name") == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    raise ValueError(f"Unknown scheduler: {config.get('name')}")


def train_one_epoch(model, loader, criterion, optimizer, device, config: dict) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0
    limit_batches = config.get("training", {}).get("limit_batches")
    for images, masks, _ in tqdm(loader, desc="train"):
        images = images.to(device).float()
        masks = masks.to(device).float()
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach().cpu())
        num_batches += 1
        if limit_batches is not None and num_batches >= int(limit_batches):
            break
    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate_model(model, loader, device, num_classes: int, config: dict | None = None) -> float:
    model.eval()
    metric = MeanIoU(num_classes=num_classes)
    limit_batches = (config or {}).get("evaluation", {}).get("limit_batches")
    use_tta = bool((config or {}).get("evaluation", {}).get("tta_flips", False))
    for index, (images, masks, _) in enumerate(tqdm(loader, desc="eval")):
        images = images.to(device).float()
        masks = masks.to(device).float()
        logits = forward_with_optional_tta(model, images, use_tta)
        metric.update(logits, masks)
        if limit_batches is not None and index + 1 >= int(limit_batches):
            break
    miou, per_class = metric.compute()
    print(f"mIoU={miou:.4f} per_class={per_class}")
    return miou


@torch.no_grad()
def forward_with_optional_tta(model, images: torch.Tensor, enabled: bool) -> torch.Tensor:
    if not enabled:
        return model(images)
    preds = [
        torch.softmax(model(images), dim=1),
        torch.softmax(model(images.flip(3)), dim=1).flip(3),
        torch.softmax(model(images.flip(2)), dim=1).flip(2),
        torch.softmax(model(images.flip((2, 3))), dim=1).flip((2, 3)),
    ]
    return torch.stack(preds, dim=0).sum(dim=0)
