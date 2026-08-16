"""Slide-level metrics and the evaluation loop.

The primary metric is slide-level AUROC — how well the ranked slide probabilities
separate tumor from normal — reported once on the held-out test slides. Accuracy
at a fixed operating point and a confusion matrix round it out.

A word on honesty: a model trained on one cohort's slides (one set of scanners
and staining protocols) tends to lose accuracy on slides from other labs. That
stain/scanner domain shift is real and expected. The right way to report it is to
test on a different cohort and show the drop, not to hide it.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch

from .mil import slide_probability


def auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve.

    Uses scikit-learn when available and falls back to a rank-based computation
    (the Mann-Whitney identity) so the metric works with no extra dependencies.
    Returns ``nan`` if only one class is present.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if len(np.unique(labels)) < 2:
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(labels, scores))
    except ImportError:  # pragma: no cover - exercised only without sklearn
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(len(scores), dtype=np.float64)
        ranks[order] = np.arange(1, len(scores) + 1)
        n_pos = int((labels == 1).sum())
        n_neg = int((labels == 0).sum())
        rank_sum = ranks[labels == 1].sum()
        return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def accuracy(labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5) -> float:
    """Fraction of slides classified correctly at a probability threshold."""
    labels = np.asarray(labels)
    preds = (np.asarray(scores) >= threshold).astype(int)
    if len(labels) == 0:
        return 0.0
    return float((preds == labels).mean())


def confusion_counts(
    labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5
) -> Dict[str, int]:
    """True/false positive and negative counts at a probability threshold."""
    labels = np.asarray(labels)
    preds = (np.asarray(scores) >= threshold).astype(int)
    return {
        "tp": int(((preds == 1) & (labels == 1)).sum()),
        "fp": int(((preds == 1) & (labels == 0)).sum()),
        "tn": int(((preds == 0) & (labels == 0)).sum()),
        "fn": int(((preds == 0) & (labels == 1)).sum()),
    }


@torch.no_grad()
def predict_slides(model, dataset, device: str = "cpu"):
    """Score every slide in a bag dataset.

    Returns three parallel lists: slide ids, integer labels, tumor probabilities.
    """
    model.eval()
    slide_ids: List[str] = []
    labels: List[int] = []
    scores: List[float] = []
    for i in range(len(dataset)):
        features, label, slide_id = dataset[i]
        logits, _ = model(features.to(device))
        slide_ids.append(slide_id)
        labels.append(int(label))
        scores.append(slide_probability(logits))
    return slide_ids, labels, scores


def evaluate(model, dataset, device: str = "cpu", threshold: float = 0.5) -> Dict[str, object]:
    """Slide-level AUROC, accuracy, and confusion counts over a bag dataset."""
    _, labels, scores = predict_slides(model, dataset, device)
    return {
        "auroc": auroc(labels, scores),
        "accuracy": accuracy(labels, scores, threshold),
        "confusion": confusion_counts(labels, scores, threshold),
        "n": len(labels),
    }


def format_report(report: Dict[str, object]) -> str:
    """Render an evaluation report as a small text block."""
    c = report["confusion"]
    lines = [
        f"slides evaluated : {report['n']}",
        f"slide-level AUROC: {report['auroc']:.4f}",
        f"accuracy @thresh : {report['accuracy']:.4f}",
        "confusion (rows = truth):",
        f"            pred normal   pred tumor",
        f"  normal    {c['tn']:>10}   {c['fp']:>10}",
        f"  tumor     {c['fn']:>10}   {c['tp']:>10}",
    ]
    return "\n".join(lines)


def main() -> None:
    import argparse

    import yaml

    from .dataset import SlideBagDataset, read_reference
    from .mil import build_mil

    parser = argparse.ArgumentParser(description="Slide-level MIL evaluation")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default="mil_best.pt")
    args = parser.parse_args()

    with open(args.config) as fh:
        config = yaml.safe_load(fh)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    labels, splits = read_reference(config["data"]["labels_csv"])
    test_ids = sorted(s for s, sp in splits.items() if sp == "test")

    model = build_mil(
        feature_dim=config["encoder"]["feature_dim"],
        hidden_dim=config["mil"]["hidden_dim"],
        attention_dim=config["mil"]["attention_dim"],
        dropout=config["mil"]["dropout"],
    ).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))

    dataset = SlideBagDataset(test_ids, labels, config["data"]["features_dir"])
    report = evaluate(model, dataset, device, threshold=config["eval"]["threshold"])
    print(format_report(report))
    print(
        "\nNote: these are in-cohort numbers. Slides from other labs (different "
        "scanners and staining) will usually score lower — that stain/scanner "
        "shift is expected, and worth measuring on a second cohort."
    )


if __name__ == "__main__":
    main()
