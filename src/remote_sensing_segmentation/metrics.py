from __future__ import annotations

import numpy as np
import torch


class MeanIoU:
    def __init__(self, num_classes: int = 9, ignore_background: bool = True):
        self.num_classes = num_classes
        self.ignore_background = ignore_background
        self.intersections = np.zeros(num_classes, dtype=np.float64)
        self.unions = np.zeros(num_classes, dtype=np.float64)

    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        pred = logits.argmax(dim=1).detach().cpu().numpy()
        gt = target.argmax(dim=1).detach().cpu().numpy()
        for class_id in range(self.num_classes):
            pred_mask = pred == class_id
            gt_mask = gt == class_id
            self.intersections[class_id] += np.logical_and(pred_mask, gt_mask).sum()
            self.unions[class_id] += np.logical_or(pred_mask, gt_mask).sum()

    def compute(self) -> tuple[float, dict[int, float]]:
        start = 1 if self.ignore_background else 0
        scores: dict[int, float] = {}
        for class_id in range(start, self.num_classes):
            if self.unions[class_id] == 0:
                scores[class_id] = float("nan")
            else:
                scores[class_id] = float(self.intersections[class_id] / self.unions[class_id])
        valid = [score for score in scores.values() if not np.isnan(score)]
        return float(np.mean(valid)) if valid else 0.0, scores


def mean_iou(logits: torch.Tensor, target: torch.Tensor, num_classes: int = 9) -> float:
    metric = MeanIoU(num_classes=num_classes)
    metric.update(logits, target)
    return metric.compute()[0]

