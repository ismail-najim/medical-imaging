"""Metrics and the honest-evaluation report.

Ejection fraction is the most inter-observer-variable number in cardiology, so a
single accuracy figure hides more than it shows. This module reports:

* LV **Dice** for the segmentation head,
* EF **MAE / RMSE** and a Bland-Altman-style **bias and 95% limits of
  agreement** for the regression head (the clinically meaningful view, since
  human test-retest limits of agreement are roughly +/- 11-13 EF points), and
* agreement on the clinical **reduced-EF thresholds** (EF < 50% and the
  guideline HFrEF cut of EF < 40%) as sensitivity and specificity.

It also prints a domain-shift note: a model trained on CAMUS and tested on
EchoNet-Dynamic (a different vendor, country, and view mix) should be expected to
lose accuracy, and that drop is the number worth reporting.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch


def dice_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1.0) -> float:
    """Dice coefficient for a single binary mask pair."""
    pred = pred.astype(np.float32)
    target = target.astype(np.float32)
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return float((2.0 * inter + smooth) / (union + smooth))


def ef_metrics(y_true, y_pred, thresholds=(50.0, 40.0)) -> Dict[str, object]:
    """EF error, Bland-Altman agreement, and per-threshold sensitivity/specificity.

    ``y_true`` and ``y_pred`` are EF percentages in [0, 100].
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.size == 0:
        return {"n": 0, "mae": 0.0, "rmse": 0.0, "bias": 0.0, "loa": 0.0, "thresholds": {}}

    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))                       # Bland-Altman mean difference
    loa = float(1.96 * np.std(diff))                  # 95% limits of agreement, +/- loa

    thr_report: Dict[str, Dict[str, float]] = {}
    for thr in thresholds:
        # "Reduced EF" (below the threshold) is the positive class.
        pos_true = y_true < thr
        pos_pred = y_pred < thr
        tp = int(np.sum(pos_true & pos_pred))
        tn = int(np.sum(~pos_true & ~pos_pred))
        fp = int(np.sum(~pos_true & pos_pred))
        fn = int(np.sum(pos_true & ~pos_pred))
        sens = tp / (tp + fn) if (tp + fn) else float("nan")
        spec = tn / (tn + fp) if (tn + fp) else float("nan")
        thr_report[f"<{thr:g}"] = {"sensitivity": sens, "specificity": spec}

    return {
        "n": int(y_true.size),
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "loa": loa,
        "thresholds": thr_report,
    }


@torch.no_grad()
def evaluate(model, loader, device: str = "cpu", threshold: float = 0.5) -> Dict[str, object]:
    """Mean LV Dice and full EF metrics over a data loader."""
    model.eval()
    dices: List[float] = []
    ef_true: List[float] = []
    ef_pred: List[float] = []
    for frames, masks, efs in loader:
        frames = frames.to(device)
        mask_logits, ef_out = model(frames)
        preds = (mask_logits.sigmoid() > threshold).float().cpu().numpy()
        gts = masks.numpy()
        for pred, gt in zip(preds, gts):
            dices.append(dice_score(pred[0], gt[0]))
        ef_true.extend((efs.numpy().reshape(-1) * 100.0).tolist())
        ef_pred.extend((ef_out.cpu().numpy().reshape(-1) * 100.0).tolist())

    report = ef_metrics(ef_true, ef_pred)
    report["dice"] = float(np.mean(dices)) if dices else 0.0
    report["ef_mae"] = report["mae"]
    return report


def format_report(in_domain: Dict[str, object], external: Dict[str, object] = None) -> str:
    """Render the metrics as a small text block, with a domain-shift row."""
    lines = [
        "                                LV Dice   EF MAE   EF RMSE   BA bias   BA LoA",
        "-----------------------------  --------  -------  --------  --------  -------",
        _row("CAMUS held-out (in-domain)", in_domain),
    ]
    if external is not None:
        lines.append(_row("EchoNet-Dynamic (external)", external))
        lines.append(
            "-----------------------------  --------  -------  --------  --------  -------"
        )
        lines.append(
            f"{'domain-shift drop':29s}  {in_domain['dice'] - external['dice']:+8.4f}  "
            f"{external['mae'] - in_domain['mae']:+7.2f}  "
            f"{external['rmse'] - in_domain['rmse']:+8.2f}"
        )
        lines.append("")
        lines.append(
            "Note: a model trained on CAMUS and tested on EchoNet-Dynamic sees a "
            "different vendor,\ncountry, and view mix. Expect a meaningful EF-error "
            "increase and Dice drop. That gap,\nreported rather than hidden, is the "
            "honest measure of how the tool travels."
        )
    lines.append("")
    lines.append(_threshold_block("CAMUS held-out (in-domain)", in_domain))
    if external is not None:
        lines.append(_threshold_block("EchoNet-Dynamic (external)", external))
    return "\n".join(lines)


def _row(name: str, m: Dict[str, object]) -> str:
    return (
        f"{name:29s}  {m['dice']:8.4f}  {m['mae']:7.2f}  {m['rmse']:8.2f}  "
        f"{m['bias']:+8.2f}  {m['loa']:7.2f}"
    )


def _threshold_block(name: str, m: Dict[str, object]) -> str:
    parts = [f"{name} — reduced-EF flag (sensitivity / specificity):"]
    for thr, sc in m.get("thresholds", {}).items():
        parts.append(
            f"  EF {thr}%   sens={sc['sensitivity']:.3f}   spec={sc['specificity']:.3f}"
        )
    return "\n".join(parts)


def _build_loaders(config: dict):
    """Build the in-domain (CAMUS) and optional external (EchoNet) loaders."""
    from torch.utils.data import DataLoader

    from .dataset import EchoFrameDataset, load_manifest

    size = config["image_size"]
    batch = config["eval"]["batch_size"]
    manifest = config["data"]["manifest"]

    test_rows = load_manifest(manifest, split="test", source="camus")
    in_domain = DataLoader(EchoFrameDataset(test_rows, size=size), batch_size=batch)

    external = None
    ext_rows = load_manifest(manifest, source="echonet")
    if ext_rows:
        external = DataLoader(EchoFrameDataset(ext_rows, size=size), batch_size=batch)
    return in_domain, external


def main() -> None:
    import argparse

    import yaml

    from .model import build_echonet

    parser = argparse.ArgumentParser(description="Evaluate the echo net honestly")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default="echonet_best.pt")
    args = parser.parse_args()

    with open(args.config) as fh:
        config = yaml.safe_load(fh)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_echonet(
        base_channels=config["model"]["base_channels"],
        depth=config["model"]["depth"],
        ef_hidden=config["model"].get("ef_hidden", 128),
    ).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))

    in_domain, external = _build_loaders(config)
    in_report = evaluate(model, in_domain, device)
    ext_report = evaluate(model, external, device) if external is not None else None
    print(format_report(in_report, ext_report))


if __name__ == "__main__":
    main()
