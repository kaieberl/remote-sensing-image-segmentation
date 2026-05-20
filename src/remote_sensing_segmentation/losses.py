from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DiceLoss(nn.Module):
    def __init__(self, ignore_background: bool = True, eps: float = 1e-7):
        super().__init__()
        self.ignore_background = ignore_background
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        start = 1 if self.ignore_background else 0
        probs = probs[:, start:]
        target = target[:, start:].float()
        dims = (0, 2, 3)
        intersection = torch.sum(probs * target, dim=dims)
        denominator = torch.sum(probs + target, dim=dims)
        dice = (2 * intersection + self.eps) / (denominator + self.eps)
        return 1 - dice.mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        labels = target.argmax(dim=1)
        ce = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce)
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()


class CombinedLoss(nn.Module):
    def __init__(self, focal_weight: float = 20.0, dice_weight: float = 1.0, focal_gamma: float = 2.0):
        super().__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.focal = FocalLoss(gamma=focal_gamma)
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.focal_weight * self.focal(logits, target) + self.dice_weight * self.dice(logits, target)


def build_loss(config: dict | None) -> nn.Module:
    config = config or {}
    name = config.get("name", "combined")
    if name == "combined":
        return CombinedLoss(
            focal_weight=float(config.get("focal_weight", 20.0)),
            dice_weight=float(config.get("dice_weight", 1.0)),
            focal_gamma=float(config.get("focal_gamma", 2.0)),
        )
    if name == "dice":
        return DiceLoss()
    if name == "cross_entropy":
        return lambda logits, target: F.cross_entropy(logits, target.argmax(dim=1))
    raise ValueError(f"Unknown loss: {name}")

