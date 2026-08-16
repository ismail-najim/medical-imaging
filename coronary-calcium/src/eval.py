"""Metrics: Dice for the mask, plus predicted-vs-true Agatston agreement.

Two things get measured, because two things matter:

* **Dice** on the calcium mask. Dice is unforgiving for tiny lesions, so a small
  mask offset can tank it while barely moving the score. It is a secondary check.
* **Agatston agreement.** The clinically meaningful comparison is the score and
  the risk band it implies. We report exact risk-band agreement, a linearly
  weighted kappa (a one-band miss is penalized less than a three-band miss), and
  the correlation of the log scores. This is the headline the project is built
  to expose.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch

from .agatston import RISK_BANDS, agatston_score, risk_category


def dice_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1.0) -> float:
    """Dice coefficient for a single binary mask pair."""
    pred = pred.astype(np.float32)
    target = target.astype(np.float32)
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return float((2.0 * inter + smooth) / (union + smooth))


@torch.no_grad()
def evaluate_dice(model, loader, device: str = "cpu", threshold: float = 0.5) -> Dict[str, float]:
    """Mean Dice over a slice-level data loader."""
    model.eval()
    dices = []
    for images, masks in loader:
        images = images.to(device)
        preds = (model(images).sigmoid() > threshold).float().cpu().numpy()
        gts = masks.numpy()
        for pred, gt in zip(preds, gts):
            dices.append(dice_score(pred[0], gt[0]))
    return {"dice": float(np.mean(dices)) if dices else 0.0, "n": len(dices)}


def score_agreement(
    ref_scores: Sequence[float], pred_scores: Sequence[float]
) -> Dict[str, float]:
    """Agreement between reference and predicted Agatston scores.

    Reports exact risk-band accuracy, linearly weighted Cohen's kappa on the
    ordinal band, the correlation of ``log(1 + score)`` (the score is heavily
    right-skewed), and mean absolute score error.
    """
    from sklearn.metrics import cohen_kappa_score

    ref = np.asarray(ref_scores, dtype=np.float64)
    pred = np.asarray(pred_scores, dtype=np.float64)
    if ref.shape != pred.shape:
        raise ValueError("ref_scores and pred_scores must be the same length")

    ref_cat = np.array([risk_category(s) for s in ref])
    pred_cat = np.array([risk_category(s) for s in pred])
    band_accuracy = float((ref_cat == pred_cat).mean()) if len(ref) else 0.0

    try:
        kappa = float(
            cohen_kappa_score(ref_cat, pred_cat, weights="linear", labels=[0, 1, 2, 3])
        )
    except ValueError:
        kappa = float("nan")

    log_ref, log_pred = np.log1p(ref), np.log1p(pred)
    if len(ref) > 1 and log_ref.std() > 0 and log_pred.std() > 0:
        log_r = float(np.corrcoef(log_ref, log_pred)[0, 1])
    else:
        log_r = float("nan")

    mae = float(np.abs(ref - pred).mean()) if len(ref) else 0.0
    return {
        "n": len(ref),
        "band_accuracy": band_accuracy,
        "weighted_kappa": kappa,
        "log_score_r": log_r,
        "mae": mae,
    }


def format_agreement(dice: Dict[str, float], agreement: Dict[str, float]) -> str:
    """Render the mask Dice and the Agatston agreement as a small text block."""
    lines = [
        f"calcium mask Dice (n={dice['n']}):      {dice['dice']:.4f}",
        "",
        f"Agatston agreement (n={agreement['n']} scans):",
        f"  risk-band accuracy:     {agreement['band_accuracy']:.4f}",
        f"  weighted kappa (band):  {agreement['weighted_kappa']:.4f}",
        f"  log-score correlation:  {agreement['log_score_r']:.4f}",
        f"  mean abs score error:   {agreement['mae']:.1f}",
    ]
    return "\n".join(lines)


@torch.no_grad()
def predict_volume_score(
    model,
    ct_hu: np.ndarray,
    pixel_spacing_mm,
    slice_thickness_mm: float,
    device: str = "cpu",
    threshold: float = 0.5,
    size: int = 256,
    center: float = None,
    width: float = None,
) -> float:
    """Segment every slice of a volume and return its predicted Agatston score."""
    from .dataset import (
        DEFAULT_WINDOW_CENTER,
        DEFAULT_WINDOW_WIDTH,
        resize_pair,
        window_ct,
    )

    center = DEFAULT_WINDOW_CENTER if center is None else center
    width = DEFAULT_WINDOW_WIDTH if width is None else width

    model.eval()
    pred_mask = np.zeros_like(ct_hu, dtype=np.uint8)
    for z in range(ct_hu.shape[0]):
        h, w = ct_hu[z].shape
        windowed = window_ct(ct_hu[z], center, width)
        small, _ = resize_pair(windowed, windowed, size)
        tensor = torch.from_numpy(np.ascontiguousarray(small)).unsqueeze(0).unsqueeze(0).float()
        prob = model(tensor.to(device)).sigmoid()[0, 0].cpu().numpy()
        # Resize the probability map back to the native slice grid.
        ys = np.linspace(0, prob.shape[0] - 1, h).round().astype(int)
        xs = np.linspace(0, prob.shape[1] - 1, w).round().astype(int)
        pred_mask[z] = (prob[np.ix_(ys, xs)] > threshold).astype(np.uint8)

    return agatston_score(ct_hu, pred_mask, pixel_spacing_mm, slice_thickness_mm)


def main() -> None:
    import argparse

    import yaml

    from .dataset import CalciumSliceDataset, list_volumes
    from .model import build_unet

    parser = argparse.ArgumentParser(description="Evaluate the calcium U-Net")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default="unet_best.pt")
    args = parser.parse_args()

    with open(args.config) as fh:
        config = yaml.safe_load(fh)

    from torch.utils.data import DataLoader

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_unet(
        base_channels=config["model"]["base_channels"],
        depth=config["model"]["depth"],
    ).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))

    cts, masks = list_volumes(
        config["data"]["test_ct"], config["data"]["test_masks"]
    )
    loader = DataLoader(
        CalciumSliceDataset(cts, masks, size=config["image_size"]),
        batch_size=config["eval"]["batch_size"],
    )
    dice = evaluate_dice(model, loader, device, config["eval"]["threshold"])

    # Per-volume Agatston agreement against the reference masks.
    from .dataset import load_nifti

    ref_scores, pred_scores = [], []
    for ct_path, mask_path in zip(cts, masks):
        ct, spacing, thickness = load_nifti(ct_path)
        ref_mask, _, _ = load_nifti(mask_path)
        ref_scores.append(agatston_score(ct, ref_mask, spacing, thickness))
        pred_scores.append(
            predict_volume_score(model, ct, spacing, thickness, device,
                                 config["eval"]["threshold"], config["image_size"])
        )

    agreement = score_agreement(ref_scores, pred_scores)
    print(format_agreement(dice, agreement))
    print("\nrisk bands:", ", ".join(f"{k}={v}" for k, v in RISK_BANDS.items()))


if __name__ == "__main__":
    main()
