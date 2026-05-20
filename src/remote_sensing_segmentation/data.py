from __future__ import annotations

from torch.utils.data import DataLoader

from .dataset import OpenEarthMapDataset, build_transform


def build_dataset(config: dict, split: str, testing: bool = False) -> OpenEarthMapDataset:
    dataset_cfg = config["dataset"]
    split_cfg = config.get("splits", {}).get(split, {})
    transform_cfg = split_cfg.get("transform", dataset_cfg.get("transform"))
    return OpenEarthMapDataset(
        root=dataset_cfg["root"],
        split=split_cfg.get("name", split),
        num_classes=int(config["model"].get("num_classes", 9)),
        transform=build_transform(transform_cfg),
        testing=testing,
    )


def build_loader(config: dict, split: str, shuffle: bool, testing: bool = False) -> DataLoader:
    dataset = build_dataset(config, split=split, testing=testing)
    loader_cfg = config.get("loader", {})
    return DataLoader(
        dataset,
        batch_size=int(loader_cfg.get("batch_size", 4)),
        shuffle=shuffle,
        num_workers=int(loader_cfg.get("num_workers", 2)),
        drop_last=bool(loader_cfg.get("drop_last", split == "train")),
    )

