"""Train the two-headed echo net on a CAMUS manifest.

Loss is a joint objective: Dice+BCE on the LV mask plus MSE on ejection
fraction. Optimizer is AdamW with cosine annealing. Mixed precision is used
automatically on GPU. Weights & Biases logging is optional and guarded: if the
library is not installed or logging is turned off in the config, training still
runs.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch.utils.data import DataLoader

from .dataset import EchoFrameDataset, load_manifest
from .eval import evaluate
from .model import EchoLoss, build_echonet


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
    wandb.init(project=config["wandb"].get("project", "echo-ef"), config=config)
    return wandb


def train(config: dict, device: Optional[str] = None) -> float:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger = _make_logger(config)

    size = config["image_size"]
    manifest = config["data"]["manifest"]
    train_rows = load_manifest(manifest, split="train")
    val_rows = load_manifest(manifest, split="val")

    train_ds = EchoFrameDataset(train_rows, size=size, augment=config["train"]["augment"])
    val_ds = EchoFrameDataset(val_rows, size=size, augment=False)

    train_dl = DataLoader(
        train_ds,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=config["train"].get("num_workers", 2),
        drop_last=True,
    )
    val_dl = DataLoader(val_ds, batch_size=config["eval"]["batch_size"])

    model = build_echonet(
        base_channels=config["model"]["base_channels"],
        depth=config["model"]["depth"],
        ef_hidden=config["model"].get("ef_hidden", 128),
    ).to(device)
    criterion = EchoLoss(ef_weight=config["train"].get("ef_weight", 1.0))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["train"]["lr"],
        weight_decay=config["train"]["weight_decay"],
    )
    epochs = config["train"]["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    use_amp = device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Lower is better for the combined score (EF error, in fraction) minus Dice.
    best_score = float("inf")
    for epoch in range(epochs):
        model.train()
        for frames, masks, efs in train_dl:
            frames, masks, efs = frames.to(device), masks.to(device), efs.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                mask_logits, ef_pred = model(frames)
                loss = criterion(mask_logits, ef_pred, masks, efs)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        metrics = evaluate(model, val_dl, device)
        logger.log(
            {
                "epoch": epoch,
                "val_dice": metrics["dice"],
                "val_ef_mae": metrics["ef_mae"],
            }
        )
        print(
            f"epoch {epoch:03d}  val_dice={metrics['dice']:.4f}  "
            f"val_ef_mae={metrics['ef_mae']:.2f}%"
        )

        # Track the checkpoint that best trades off both tasks.
        score = metrics["ef_mae"] / 100.0 - metrics["dice"]
        if score < best_score:
            best_score = score
            torch.save(model.state_dict(), config["train"]["checkpoint"])

    logger.finish()
    print(f"best val score  ->  saved to {config['train']['checkpoint']}")
    return best_score


def main() -> None:
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description="Train the two-headed echo net")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    with open(args.config) as fh:
        config = yaml.safe_load(fh)
    train(config)


if __name__ == "__main__":
    main()
