"""CPU smoke tests. No downloads, no trained weights.

These check that the pieces fit together: the tiny two-headed net produces an EF
scalar and an LV mask of the right shape, the Dice and EF metrics behave on
synthetic data, the joint loss is finite, and the preprocessing turns a synthetic
frame + mask into correctly shaped tensors.
"""

import numpy as np
import torch

from src.dataset import basic_transform, normalize_frame
from src.eval import dice_score, ef_metrics, format_report
from src.model import EchoLoss, build_echonet, build_tiny_echonet


def test_tiny_echonet_forward_shapes():
    model = build_tiny_echonet()
    model.eval()
    x = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        mask_logits, ef = model(x)
    # One-channel mask at input resolution, and one EF value per item in [0, 1].
    assert mask_logits.shape == (2, 1, 64, 64)
    assert ef.shape == (2, 1)
    assert torch.all(ef >= 0.0) and torch.all(ef <= 1.0)


def test_echonet_handles_non_power_of_two_size():
    model = build_echonet(base_channels=4, depth=2, ef_hidden=8)
    model.eval()
    x = torch.randn(1, 1, 96, 96)
    with torch.no_grad():
        mask_logits, ef = model(x)
    assert mask_logits.shape == (1, 1, 96, 96)
    assert ef.shape == (1, 1)


def test_echo_loss_is_finite():
    loss_fn = EchoLoss(ef_weight=1.0)
    mask_logits = torch.randn(2, 1, 32, 32)
    ef_pred = torch.rand(2, 1)
    mask_target = (torch.rand(2, 1, 32, 32) > 0.5).float()
    ef_target = torch.rand(2, 1)
    loss = loss_fn(mask_logits, ef_pred, mask_target, ef_target)
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_dice_perfect_and_disjoint():
    a = np.zeros((16, 16), dtype=np.float32)
    a[4:12, 4:12] = 1.0
    assert dice_score(a, a) > 0.99

    b = np.zeros((16, 16), dtype=np.float32)
    b[0:2, 0:2] = 1.0
    assert dice_score(a, b) < 0.2


def test_ef_metrics_on_synthetic():
    true = [60.0, 55.0, 30.0, 45.0, 25.0]
    pred = [58.0, 57.0, 35.0, 44.0, 20.0]
    m = ef_metrics(true, pred)
    assert m["n"] == 5
    assert m["mae"] > 0.0
    # A perfect prediction has zero error, zero bias, zero limits of agreement.
    perfect = ef_metrics(true, true)
    assert perfect["mae"] == 0.0
    assert perfect["bias"] == 0.0
    assert perfect["loa"] == 0.0
    # Both clinical thresholds are reported.
    assert "<50" in m["thresholds"] and "<40" in m["thresholds"]
    # A study with EF 30 is correctly flagged as reduced at the 40% cut.
    reduced = ef_metrics([30.0], [32.0])
    assert reduced["thresholds"]["<40"]["sensitivity"] == 1.0


def test_format_report_runs():
    m = ef_metrics([60.0, 30.0], [58.0, 33.0])
    m["dice"] = 0.9
    text = format_report(m)
    assert "CAMUS held-out" in text
    assert "sensitivity" in text


def test_preprocessing_shapes_and_ranges():
    frame = (np.random.rand(120, 90) * 255).astype(np.uint8)
    mask = (np.random.rand(120, 90) > 0.5).astype(np.uint8)
    frame_t, mask_t = basic_transform(frame, mask, size=64)

    assert frame_t.shape == (1, 64, 64)
    assert mask_t.shape == (1, 64, 64)
    # Mask is binarized.
    unique = set(torch.unique(mask_t).tolist())
    assert unique.issubset({0.0, 1.0})


def test_normalize_frame_is_zero_mean():
    frame = (np.random.rand(50, 50) * 200 + 20).astype(np.float32)
    z = normalize_frame(frame)
    assert abs(float(z.mean())) < 1e-4
    assert abs(float(z.std()) - 1.0) < 1e-2
