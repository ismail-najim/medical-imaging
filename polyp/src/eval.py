"""Metrics and the cross-dataset generalization test.

The headline experiment: train on Kvasir-SEG, evaluate on both a held-out
Kvasir-SEG split (in-domain) and all of CVC-ClinicDB (external, never seen in
training). The gap between the two Dice scores is the number this project is
built to expose. A drop is expected, not a bug.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def dice_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1.0) -> float:
    """Dice coefficient for a single binary mask pair."""
    pred = pred.astype(np.float32)
    target = target.astype(np.float32)
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return float((2.0 * inter + smooth) / (union + smooth))


def iou_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1.0) -> float:
    """Intersection-over-union (Jaccard) for a single binary mask pair."""
    pred = pred.astype(np.float32)
    target = target.astype(np.float32)
    inter = (pred * target).sum()
    union = ((pred + target) > 0).sum()
    return float((inter + smooth) / (union + smooth))


@torch.no_grad()
def evaluate(model, loader, device: str = "cpu", threshold: float = 0.5) -> Dict[str, float]:
    """Mean Dice and IoU over a data loader."""
    model.eval()
    dices, ious = [], []
    for images, masks in loader:
        images = images.to(device)
        logits = model(images)
        preds = (logits.sigmoid() > threshold).float().cpu().numpy()
        gts = masks.numpy()
        for pred, gt in zip(preds, gts):
            dices.append(dice_score(pred[0], gt[0]))
            ious.append(iou_score(pred[0], gt[0]))
    return {
        "dice": float(np.mean(dices)) if dices else 0.0,
        "iou": float(np.mean(ious)) if ious else 0.0,
        "n": len(dices),
    }


def cross_dataset_report(
    model, in_domain_loader, external_loader, device: str = "cpu"
) -> Dict[str, object]:
    """Evaluate on the in-domain and external sets and report the drop."""
    in_domain = evaluate(model, in_domain_loader, device)
    external = evaluate(model, external_loader, device)
    return {
        "in_domain": in_domain,
        "external": external,
        "dice_drop": in_domain["dice"] - external["dice"],
        "iou_drop": in_domain["iou"] - external["iou"],
    }


def format_report(report: Dict[str, object]) -> str:
    """Render the cross-dataset report as a small text table."""
    a = report["in_domain"]
    b = report["external"]
    lines = [
        "test set                          Dice     IoU",
        "-------------------------------  ------  ------",
        f"Kvasir-SEG (in-domain)           {a['dice']:.4f}  {a['iou']:.4f}",
        f"CVC-ClinicDB (external)          {b['dice']:.4f}  {b['iou']:.4f}",
        "-------------------------------  ------  ------",
        f"cross-dataset drop               {report['dice_drop']:+.4f}  {report['iou_drop']:+.4f}",
    ]
    return "\n".join(lines)


def _build_loaders(config: dict):
    """Build the in-domain and external loaders from a config dict."""
    from torch.utils.data import DataLoader

    from .dataset import PolypDataset, list_pairs

    size = config["image_size"]
    batch = config["eval"]["batch_size"]

    kv_imgs, kv_masks = list_pairs(
        config["data"]["kvasir_test_images"], config["data"]["kvasir_test_masks"]
    )
    cvc_imgs, cvc_masks = list_pairs(
        config["data"]["clinicdb_images"], config["data"]["clinicdb_masks"]
    )
    in_domain = DataLoader(
        PolypDataset(kv_imgs, kv_masks, size=size, augment=False), batch_size=batch
    )
    external = DataLoader(
        PolypDataset(cvc_imgs, cvc_masks, size=size, augment=False), batch_size=batch
    )
    return in_domain, external


def main() -> None:
    import argparse

    import yaml

    from .model import build_unet

    parser = argparse.ArgumentParser(description="Cross-dataset polyp evaluation")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default="unet_best.pt")
    args = parser.parse_args()

    with open(args.config) as fh:
        config = yaml.safe_load(fh)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_unet(
        base_channels=config["model"]["base_channels"],
        depth=config["model"]["depth"],
    ).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))

    in_domain, external = _build_loaders(config)
    report = cross_dataset_report(model, in_domain, external, device)
    print(format_report(report))


if __name__ == "__main__":
    main()
