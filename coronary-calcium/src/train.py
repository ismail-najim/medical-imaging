"""Train the calcium U-Net with a Dice+BCE loss and an AMP loop.

Optimizer is AdamW with cosine annealing. Mixed precision is used automatically
on GPU. Weights & Biases logging is optional and guarded: if the library is not
installed or logging is turned off in the config, training still runs.

The dataset is class-imbalanced in the extreme — most axial slices contain no
calcium at all — so the training loader keeps only calcium-bearing slices
(``positive_only``), while validation keeps every slice.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch.utils.data import DataLoader

from .dataset import CalciumSliceDataset, list_volumes
from .eval import evaluate_dice
from .model import DiceBCELoss, build_unet


class _NullLogger:
    """Stand-in used when W&B is disabled or unavailable."""

    def log(self, *_args, **_kwargs) -> None:
        pass

    def finish(self) -> None:
        pass


def _make_logger(config: dict):
    if not config.get("wandb", {}).get("enabled", False):
        return _NullLogger()
    try:
        import wandb
    except ImportError:
        print("wandb requested but not installed; continuing without logging.")
        return _NullLogger()
    wandb.init(project=config["wandb"].get("project", "coronary-calcium"), config=config)
    return wandb


def train(config: dict, device: Optional[str] = None) -> float:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger = _make_logger(config)

    size = config["image_size"]
    train_cts, train_masks = list_volumes(
        config["data"]["train_ct"], config["data"]["train_masks"]
    )
    val_cts, val_masks = list_volumes(
        config["data"]["val_ct"], config["data"]["val_masks"]
    )

    train_ds = CalciumSliceDataset(train_cts, train_masks, size=size, positive_only=True)
    val_ds = CalciumSliceDataset(val_cts, val_masks, size=size, positive_only=False)

    train_dl = DataLoader(
        train_ds,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=config["train"].get("num_workers", 2),
        drop_last=True,
    )
    val_dl = DataLoader(val_ds, batch_size=config["eval"]["batch_size"])

    model = build_unet(
        base_channels=config["model"]["base_channels"],
        depth=config["model"]["depth"],
    ).to(device)
    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["train"]["lr"],
        weight_decay=config["train"]["weight_decay"],
    )
    epochs = config["train"]["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    use_amp = device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_dice = 0.0
    for epoch in range(epochs):
        model.train()
        for images, masks in train_dl:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = criterion(model(images), masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        metrics = evaluate_dice(model, val_dl, device, config["eval"]["threshold"])
        logger.log({"epoch": epoch, "val_dice": metrics["dice"]})
        print(f"epoch {epoch:03d}  val_dice={metrics['dice']:.4f}")

        if metrics["dice"] > best_dice:
            best_dice = metrics["dice"]
            torch.save(model.state_dict(), config["train"]["checkpoint"])

    logger.finish()
    print(f"best val Dice: {best_dice:.4f}  ->  saved to {config['train']['checkpoint']}")
    return best_dice


def main() -> None:
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description="Train the coronary calcium U-Net")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    with open(args.config) as fh:
        config = yaml.safe_load(fh)
    train(config)


if __name__ == "__main__":
    main()
