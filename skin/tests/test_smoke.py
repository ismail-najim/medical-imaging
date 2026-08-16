"""CPU smoke tests — no downloads, no internet, tiny random-init backbone.

    pip install -r requirements.txt
    python -m pytest tests/ -q
"""
import numpy as np
import pandas as pd
import torch

from data.prepare import lesion_split
from src.dataset import shades_of_gray
from src.eval import (ece, fairness_table, fst_group, metrics_at_threshold,
                      threshold_for_sensitivity)
from src.model import LesionTriage


def _fake_lesion(sz=128):
    """A colored blob on skin-colored background — enough to exercise preprocessing."""
    rng = np.random.default_rng(0)
    img = np.full((sz, sz, 3), (200, 150, 120), np.uint8)          # skin-ish background
    yy, xx = np.mgrid[0:sz, 0:sz]
    blob = (yy - sz // 2) ** 2 + (xx - sz // 2) ** 2 < (sz // 4) ** 2
    img[blob] = (90, 50, 40)                                       # darker lesion
    return (img + rng.integers(0, 12, img.shape)).clip(0, 255).astype(np.uint8)


def test_color_constancy_preprocessing():
    out = shades_of_gray(_fake_lesion())
    assert out.shape == (128, 128, 3)
    assert out.dtype == np.uint8
    assert out.min() >= 0 and out.max() <= 255


def test_model_forward_tiny_offline():
    torch.manual_seed(0)
    m = LesionTriage(mode="linear_probe", backbone_name="vit_tiny_patch16_224",
                     pretrained=False).eval()
    x = torch.randn(3, 3, 224, 224)
    logit_bin, logits7 = m(x)
    assert logit_bin.shape == (3,)
    assert logits7.shape == (3, 7)
    p = m.predict_proba(x)
    assert p.shape == (3,) and (0 <= p).all() and (p <= 1).all()


def test_metrics_at_threshold():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.4, 0.8, 0.6, 0.2, 0.9])
    r = metrics_at_threshold(p, y, 0.5)
    assert 0.0 <= r["auroc"] <= 1.0
    assert 0.0 <= r["sensitivity"] <= 1.0 and 0.0 <= r["specificity"] <= 1.0
    assert r["n"] == 6
    thr = threshold_for_sensitivity(p, y, 0.90)
    assert isinstance(thr, float)
    assert 0.0 <= ece(p, y) <= 1.0


def test_fst_group_mapping():
    g = fst_group([1, 2, 3, 4, 5, 6, -1])
    assert list(g) == ["I-II", "I-II", "III-IV", "III-IV", "V-VI", "V-VI", "unknown"]


def test_fairness_table_reports_gap():
    rng = np.random.default_rng(1)
    n = 300
    fst = rng.choice([1, 3, 5], size=n)
    y = rng.integers(0, 2, size=n)
    # make the darker group deliberately noisier so a gap exists to report
    p = np.where(y == 1, rng.uniform(0.5, 1.0, n), rng.uniform(0.0, 0.5, n))
    p = np.where(fst == 5, rng.uniform(0.0, 1.0, n), p)
    df = fairness_table(p, y, fst, thr=0.5)
    assert set(df["group"]) <= {"I-II", "III-IV", "V-VI"}
    assert len(df) == 3
    assert "auroc_gap" in df.attrs and df.attrs["auroc_gap"] >= 0.0
    assert "sensitivity_gap" in df.attrs


def test_lesion_split_no_leakage():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "path": [f"img{i}.jpg" for i in range(200)],
        "lesion_id": ["les_" + str(i // 3) for i in range(200)],   # ~3 images per lesion
        "dx": "nv",
        "malignant": rng.integers(0, 2, 200),
        "fitzpatrick": -1,
        "dataset": "ham10000",
    })
    out = lesion_split(df)
    # no lesion_id lands in more than one split
    assert out.groupby("lesion_id")["split"].nunique().max() == 1
    assert set(out["split"]) == {"train", "val", "test"}


if __name__ == "__main__":
    test_color_constancy_preprocessing()
    test_model_forward_tiny_offline()
    test_metrics_at_threshold()
    test_fst_group_mapping()
    test_fairness_table_reports_gap()
    test_lesion_split_no_leakage()
    print("smoke OK")
