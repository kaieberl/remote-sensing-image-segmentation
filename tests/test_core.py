import numpy as np
import torch

from remote_sensing_segmentation.losses import CombinedLoss
from remote_sensing_segmentation.metrics import mean_iou
from remote_sensing_segmentation.models import build_model
from remote_sensing_segmentation.utils import make_rgb


def test_make_rgb_shape():
    mask = np.array([[0, 1], [5, 8]], dtype=np.uint8)
    rgb = make_rgb(mask)
    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.uint8


def test_mean_iou_perfect_prediction():
    target = torch.zeros(1, 3, 2, 2)
    target[:, 1] = 1
    logits = torch.full_like(target, -10.0)
    logits[:, 1] = 10.0
    assert mean_iou(logits, target, num_classes=3) == 1.0


def test_combined_loss_backward():
    logits = torch.randn(2, 3, 8, 8, requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, 1] = 1
    loss = CombinedLoss(focal_weight=1.0, dice_weight=1.0)(logits, target)
    loss.backward()
    assert logits.grad is not None


def test_dcswin_factory_without_weights():
    model = build_model({"name": "dcswin", "num_classes": 9, "pretrained": False, "weight_path": None})
    assert model is not None

