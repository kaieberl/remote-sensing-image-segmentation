from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

from .constants import CLASS_GREY, CLASS_RGB


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_rgb(mask: np.ndarray) -> np.ndarray:
    out = np.zeros(mask.shape + (3,), dtype=np.uint8)
    for name, grey in CLASS_GREY.items():
        rgb = CLASS_RGB[name]
        out[mask == grey] = rgb
    return out


def save_checkpoint(path: str | Path, model: torch.nn.Module, epoch: int, score: float, config: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "best_miou": score,
            "config": config,
        },
        path,
    )


def load_checkpoint(path: str | Path, model: torch.nn.Module, strict: bool = False) -> dict:
    checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=strict)
    return checkpoint


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_path(path: str | Path) -> Path:
    return Path(os.path.expanduser(str(path))).resolve()

