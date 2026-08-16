"""CPU smoke tests. No downloads, no trained weights.

These check that the pieces fit together: a tiny U-Net produces a mask of the
right shape, the metrics behave on synthetic masks, the loss is finite, and the
basic dataset transform turns an image + mask into correctly shaped tensors.
"""

import numpy as np
import torch

from src.dataset import basic_transform
from src.eval import cross_dataset_report, dice_score, iou_score
from src.model import DiceBCELoss, build_tiny_unet, build_unet


def test_tiny_unet_forward_shape():
    model = build_tiny_unet()
    model.eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    # One-channel mask, same spatial size as the input.
    assert out.shape == (2, 1, 64, 64)


def test_unet_handles_non_power_of_two_size():
    model = build_unet(base_channels=4, depth=2)
    model.eval()
    x = torch.randn(1, 3, 96, 96)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 96, 96)


def test_dice_and_iou_perfect_and_disjoint():
    a = np.zeros((16, 16), dtype=np.float32)
    a[4:12, 4:12] = 1.0

    # Identical masks -> Dice and IoU near 1.
    assert dice_score(a, a) > 0.99
    assert iou_score(a, a) > 0.99

    # Disjoint masks -> both near 0.
    b = np.zeros((16, 16), dtype=np.float32)
    b[0:2, 0:2] = 1.0
    assert dice_score(a, b) < 0.2
    assert iou_score(a, b) < 0.2


def test_dice_bce_loss_is_finite():
    loss_fn = DiceBCELoss()
    logits = torch.randn(2, 1, 32, 32)
    target = (torch.rand(2, 1, 32, 32) > 0.5).float()
    loss = loss_fn(logits, target)
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_basic_transform_shapes_and_ranges():
    image = (np.random.rand(120, 90, 3) * 255).astype(np.uint8)
    mask = (np.random.rand(120, 90) * 255).astype(np.uint8)
    image_t, mask_t = basic_transform(image, mask, size=64)

    assert image_t.shape == (3, 64, 64)
    assert mask_t.shape == (1, 64, 64)
    # Mask is binarized.
    unique = set(torch.unique(mask_t).tolist())
    assert unique.issubset({0.0, 1.0})


def test_cross_dataset_report_structure():
    model = build_tiny_unet()

    def fake_loader(n):
        for _ in range(n):
            x = torch.randn(2, 3, 64, 64)
            y = (torch.rand(2, 1, 64, 64) > 0.5).float()
            yield x, y

    report = cross_dataset_report(model, list(fake_loader(2)), list(fake_loader(2)))
    assert "in_domain" in report and "external" in report
    assert "dice_drop" in report and "iou_drop" in report
    # The drop is in-domain minus external for both metrics.
    expected = report["in_domain"]["dice"] - report["external"]["dice"]
    assert abs(report["dice_drop"] - expected) < 1e-6
