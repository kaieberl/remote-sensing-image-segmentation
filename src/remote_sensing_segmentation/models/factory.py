from __future__ import annotations

from torch import nn

from .networks import UNetFormer, dcswin_base
from .sam_semantic import SamSemanticSegmenter


def build_model(config: dict) -> nn.Module:
    name = config["name"]
    num_classes = int(config.get("num_classes", 9))
    if name == "unetformer":
        return UNetFormer(
            in_channels=int(config.get("in_channels", 3)),
            n_classes=num_classes,
            backbone_name=config.get("backbone_name", "swsl_resnext50_32x4d"),
            pretrained=bool(config.get("pretrained", True)),
            dropout=float(config.get("dropout", 0.1)),
        )
    if name == "dcswin":
        return dcswin_base(
            pretrained=bool(config.get("pretrained", False)),
            num_classes=num_classes,
            weight_path=config.get("weight_path"),
        )
    if name == "sam_semantic":
        return SamSemanticSegmenter(
            checkpoint=config.get("checkpoint"),
            model_type=config.get("model_type", "vit_b"),
            num_classes=num_classes,
            freeze_sam=bool(config.get("freeze_sam", True)),
            mask_scale=int(config.get("mask_scale", 1)),
        )
    raise ValueError(f"Unknown model: {name}")
