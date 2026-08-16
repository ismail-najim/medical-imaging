"""CPU smoke tests. No downloads, no trained weights.

These check that the pieces fit together: a tiny U-Net produces a mask of the
right shape, the Agatston scorer computes the expected value on a synthetic
lesion and buckets it into the right risk band, connected-component labeling is
correct, Dice behaves on synthetic masks, the loss is finite, and the slice
transform produces correctly shaped tensors.
"""

import numpy as np
import torch

from src.agatston import (
    agatston_score,
    density_weight,
    label_components,
    risk_band,
    risk_category,
)
from src.dataset import basic_transform, window_ct
from src.eval import dice_score, score_agreement
from src.model import DiceBCELoss, build_tiny_unet, build_unet


def test_tiny_unet_forward_shape():
    model = build_tiny_unet()
    model.eval()
    x = torch.randn(2, 1, 64, 64)  # single-channel CT slices
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 1, 64, 64)


def test_unet_handles_non_power_of_two_size():
    model = build_unet(base_channels=4, depth=2)
    model.eval()
    x = torch.randn(1, 1, 96, 96)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 96, 96)


def test_density_weight_thresholds():
    assert density_weight(120) == 0     # below the 130 HU gate
    assert density_weight(130) == 1
    assert density_weight(250) == 2
    assert density_weight(350) == 3
    assert density_weight(500) == 4


def test_label_components_counts_two_blobs():
    binary = np.zeros((8, 8), dtype=bool)
    binary[0:2, 0:2] = True
    binary[5:7, 5:7] = True
    labels, n = label_components(binary)
    assert n == 2
    assert labels.max() == 2


def test_agatston_score_on_synthetic_lesion():
    # One 3x3 calcium lesion at 350 HU (density weight 3) on a middle slice.
    ct = np.zeros((3, 32, 32), dtype=np.float32)
    mask = np.zeros((3, 32, 32), dtype=np.uint8)
    ct[1, 10:13, 10:13] = 350.0
    mask[1, 10:13, 10:13] = 1

    score = agatston_score(ct, mask, pixel_spacing_mm=(1.0, 1.0), slice_thickness_mm=3.0)
    # area 9 mm^2 * weight 3 = 27, no thickness rescale at 3 mm.
    assert abs(score - 27.0) < 1e-6
    assert risk_category(score) == 1
    assert risk_band(score) == "1-99 (mild)"


def test_agatston_ignores_sub_threshold_hu():
    # Same lesion geometry but at 90 HU (below the 130 gate) -> score 0.
    ct = np.full((1, 32, 32), 90.0, dtype=np.float32)
    mask = np.zeros((1, 32, 32), dtype=np.uint8)
    mask[0, 10:13, 10:13] = 1
    assert agatston_score(ct, mask, (1.0, 1.0), 3.0) == 0.0


def test_agatston_slice_thickness_normalization():
    ct = np.zeros((1, 16, 16), dtype=np.float32)
    mask = np.zeros((1, 16, 16), dtype=np.uint8)
    ct[0, 4:7, 4:7] = 450.0  # weight 4
    mask[0, 4:7, 4:7] = 1
    # area 9 * weight 4 = 36; thickness 6 mm doubles it via the 3 mm convention.
    score = agatston_score(ct, mask, (1.0, 1.0), slice_thickness_mm=6.0)
    assert abs(score - 72.0) < 1e-6


def test_risk_category_boundaries():
    assert risk_category(0) == 0
    assert risk_category(50) == 1
    assert risk_category(99) == 1
    assert risk_category(100) == 2
    assert risk_category(399) == 2
    assert risk_category(400) == 3
    assert risk_category(1500) == 3


def test_dice_perfect_and_disjoint():
    a = np.zeros((16, 16), dtype=np.float32)
    a[4:12, 4:12] = 1.0
    assert dice_score(a, a) > 0.99

    b = np.zeros((16, 16), dtype=np.float32)
    b[0:2, 0:2] = 1.0
    assert dice_score(a, b) < 0.2


def test_score_agreement_structure():
    ref = [0, 40, 250, 900]
    pred = [0, 60, 300, 850]  # same risk band for every scan
    out = score_agreement(ref, pred)
    assert out["n"] == 4
    assert out["band_accuracy"] == 1.0
    assert out["mae"] >= 0.0


def test_dice_bce_loss_is_finite():
    loss_fn = DiceBCELoss()
    logits = torch.randn(2, 1, 32, 32)
    target = (torch.rand(2, 1, 32, 32) > 0.5).float()
    loss = loss_fn(logits, target)
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_window_ct_range():
    hu = np.array([[-1000, 0, 400, 2000]], dtype=np.float32)
    out = window_ct(hu, center=400, width=1200)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_basic_transform_shapes_and_binarization():
    ct_slice = (np.random.rand(40, 30) * 500).astype(np.float32)
    mask = (np.random.rand(40, 30) > 0.5).astype(np.uint8)
    image_t, mask_t = basic_transform(ct_slice, mask, size=64)

    assert image_t.shape == (1, 64, 64)
    assert mask_t.shape == (1, 64, 64)
    assert set(torch.unique(mask_t).tolist()).issubset({0.0, 1.0})
