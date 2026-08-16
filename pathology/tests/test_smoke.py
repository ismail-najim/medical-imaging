"""CPU smoke tests. No downloads, no trained weights.

These check that the pieces fit together: the tiny random-init encoder embeds a
synthetic tile to a vector, the MIL aggregator turns a synthetic bag into a slide
logit plus attention weights that sum to one, the AUROC metric behaves on
synthetic scores, and the slide-level split does not leak a slide across sides.
"""

import numpy as np
import torch

from src.dataset import (
    InMemoryBagDataset,
    check_no_leakage,
    slide_level_split,
)
from src.encoder import build_encoder
from src.eval import accuracy, auroc, evaluate
from src.mil import build_tiny_mil, slide_probability


def test_tiny_encoder_embeds_a_tile():
    encoder = build_encoder(backbone_name=None, feature_dim=32)
    tile = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        feature = encoder(tile)
    assert feature.shape == (1, 32)
    assert torch.isfinite(feature).all()


def test_encoder_is_frozen():
    encoder = build_encoder(backbone_name=None, feature_dim=32)
    # No backbone parameter should carry gradients, even after .train().
    encoder.train()
    assert all(not p.requires_grad for p in encoder.backbone.parameters())
    assert not encoder.backbone.training


def test_mil_forward_gives_logit_and_normalized_attention():
    model = build_tiny_mil(feature_dim=32)
    model.eval()
    bag = torch.randn(40, 32)  # 40 tiles
    with torch.no_grad():
        logits, attention = model(bag)
    # One slide, two classes.
    assert logits.shape == (1, 2)
    # One attention weight per tile, summing to ~1.
    assert attention.shape == (40,)
    assert abs(float(attention.sum()) - 1.0) < 1e-5
    assert (attention >= 0).all()
    prob = slide_probability(logits)
    assert 0.0 <= prob <= 1.0


def test_encoder_to_mil_pipeline():
    # Embed a bag of tiles, then aggregate to a slide prediction.
    encoder = build_encoder(backbone_name=None, feature_dim=32)
    model = build_tiny_mil(feature_dim=32)
    tiles = torch.randn(12, 3, 224, 224)
    with torch.no_grad():
        features = encoder(tiles)
        logits, attention = model(features)
    assert features.shape == (12, 32)
    assert logits.shape == (1, 2)
    assert attention.shape == (12,)


def test_auroc_and_accuracy_on_synthetic_scores():
    labels = [0, 0, 0, 1, 1, 1]
    # Perfectly separable scores -> AUROC 1.0.
    scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    assert auroc(labels, scores) == 1.0
    assert accuracy(labels, scores, threshold=0.5) == 1.0
    # Reversed ranking -> AUROC 0.0.
    assert auroc(labels, scores[::-1]) == 0.0


def test_evaluate_over_a_bag_dataset():
    rng = np.random.default_rng(0)
    bags, labels = [], []
    for i in range(8):
        label = i % 2
        # Shift the feature mean by label so a fixed model can separate them.
        bag = torch.from_numpy(rng.normal(label, 1.0, size=(10, 32)).astype(np.float32))
        bags.append(bag)
        labels.append(label)
    dataset = InMemoryBagDataset(bags, labels)
    model = build_tiny_mil(feature_dim=32)
    report = evaluate(model, dataset)
    assert set(report) == {"auroc", "accuracy", "confusion", "n"}
    assert report["n"] == 8
    assert 0.0 <= report["accuracy"] <= 1.0


def test_slide_level_split_is_leakage_free():
    labels = {f"slide_{i}": i % 2 for i in range(20)}
    slide_ids = list(labels)
    train_ids, val_ids = slide_level_split(slide_ids, labels, val_fraction=0.25, seed=1)
    # Every slide is accounted for exactly once.
    assert sorted(train_ids + val_ids) == sorted(slide_ids)
    # No slide appears on both sides.
    assert check_no_leakage(train_ids, val_ids)


def test_leakage_check_catches_an_overlap():
    assert check_no_leakage(["a", "b"], ["c", "d"])
    assert not check_no_leakage(["a", "b"], ["b", "c"])
