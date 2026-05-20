from __future__ import annotations

import math
import random
import re
from pathlib import Path

import numpy as np
import rasterio
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode


def load_multiband(path: str | Path) -> np.ndarray:
    with rasterio.open(path, "r") as src:
        return np.moveaxis(src.read(), 0, -1).astype(np.uint8)


def load_grayscale(path: str | Path) -> np.ndarray:
    with rasterio.open(path, "r") as src:
        return src.read(1).astype(np.uint8)


class JointTransform:
    def __call__(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        raise NotImplementedError


class RandomRotate(JointTransform):
    def __init__(self, degrees: tuple[float, float] = (-180, 180)):
        self.degrees = degrees

    def __call__(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        angle = random.uniform(*self.degrees)
        image = TF.rotate(image, angle, InterpolationMode.BICUBIC)
        mask = TF.rotate(mask, angle, InterpolationMode.NEAREST)
        return image, mask


class RandomCropOrResize(JointTransform):
    def __init__(self, size: int | tuple[int, int]):
        self.size = (int(size), int(size)) if isinstance(size, int) else size

    def __call__(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        width, height = mask.size
        crop_h, crop_w = self.size
        if height > crop_h and width > crop_w:
            top = random.randrange(0, height - crop_h)
            left = random.randrange(0, width - crop_w)
            image = TF.crop(image, top, left, crop_h, crop_w)
            mask = TF.crop(mask, top, left, crop_h, crop_w)
        else:
            image = TF.resize(image, self.size, InterpolationMode.BICUBIC)
            mask = TF.resize(mask, self.size, InterpolationMode.NEAREST)
        return image, mask


class Resize(JointTransform):
    def __init__(self, size: int | tuple[int, int]):
        self.size = (int(size), int(size)) if isinstance(size, int) else tuple(size)

    def __call__(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        return (
            TF.resize(image, self.size, InterpolationMode.BICUBIC),
            TF.resize(mask, self.size, InterpolationMode.NEAREST),
        )


class Compose:
    def __init__(self, transforms: list[JointTransform]):
        self.transforms = transforms

    def __call__(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        for transform in self.transforms:
            image, mask = transform(image, mask)
        return image, mask


def build_transform(config: dict | None) -> Compose | None:
    if not config:
        return None
    transforms: list[JointTransform] = []
    if config.get("random_rotate", False):
        transforms.append(RandomRotate())
    if "crop_size" in config:
        transforms.append(RandomCropOrResize(int(config["crop_size"])))
    if "resize" in config:
        transforms.append(Resize(config["resize"]))
    return Compose(transforms)


class OpenEarthMapDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        num_classes: int = 9,
        transform: Compose | None = None,
        testing: bool = False,
    ):
        self.root = Path(root)
        self.split = split
        self.num_classes = num_classes
        self.transform = transform
        self.testing = testing
        split_file = self.root / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Missing split file: {split_file}")
        self.image_names = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, index: int):
        image_name = self.image_names[index]
        image_path = self._image_path(image_name)
        image = Image.fromarray(load_multiband(image_path))
        if self.testing:
            mask = Image.fromarray(np.zeros((image.height, image.width), dtype=np.uint8))
        else:
            mask = Image.fromarray(load_grayscale(self._label_path(image_name)))

        if self.transform is not None:
            image, mask = self.transform(image, mask)
        else:
            image, mask = self._pad_to_power_of_two(image, mask)

        image_tensor = TF.to_tensor(np.asarray(image, dtype=np.uint8))
        mask_array = np.asarray(mask, dtype=np.uint8)
        mask_tensor = self._one_hot(mask_array)
        return image_tensor, mask_tensor, str(image_path)

    def _image_path(self, image_name: str) -> Path:
        city = self._city_from_name(image_name)
        return self.root / city / "images" / image_name

    def _label_path(self, image_name: str) -> Path:
        city = self._city_from_name(image_name)
        return self.root / city / "labels" / image_name

    @staticmethod
    def _city_from_name(image_name: str) -> str:
        match = re.match(r"(.+?)_\d+\.tif$", image_name)
        if match is None:
            raise ValueError(f"Cannot infer city folder from image name: {image_name}")
        return match.group(1)

    @staticmethod
    def _pad_to_power_of_two(image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        width, height = mask.size
        target_h = 2 ** math.ceil(math.log2(height))
        target_w = 2 ** math.ceil(math.log2(width))
        if target_h != height or target_w != width:
            image = image.resize((target_w, target_h), resample=Image.BICUBIC)
            mask = mask.resize((target_w, target_h), resample=Image.NEAREST)
        return image, mask

    def _one_hot(self, mask: np.ndarray) -> torch.Tensor:
        channels = [(mask == class_id).astype(np.float32) for class_id in range(self.num_classes)]
        return torch.from_numpy(np.stack(channels, axis=0))

