"""Train the attention-MIL aggregator on cached tile features.

Because the encoder is frozen and its outputs are already cached, this loop never
touches an image or the big backbone. It reads one slide bag at a time, pools it
with the aggregator, and backpropagates a slide-level cross-entropy loss. That is
why it trains in minutes on a T4 — and runs on CPU too.

Optimizer is AdamW with cosine annealing. Automatic mixed precision is optional
and only engages on GPU. Weights & Biases logging is optional and guarded, so
training runs whether or not the library is installed.
"""

from __future__ import annotations

from typing import Optional

import torch

from .dataset import (
    SlideBagDataset,
    read_reference,
    slide_level_split,
)
from .eval import evaluate
from .mil import build_mil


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
    wandb.init(project=config["wandb"].get("project", "pathology-mil"), config=config)
    return wandb


def train_aggregator(
    model,
    train_dataset,
    val_dataset,
    epochs: int = 40,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    amp: bool = True,
    device: str = "cpu",
    checkpoint: Optional[str] = None,
    logger=None,
) -> float:
    """Train the aggregator and return the best validation AUROC.

    One bag (one slide) is a training example. The best validation checkpoint is
    written to ``checkpoint`` if a path is given.
    """
    logger = logger or _NullLogger()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    criterion = torch.nn.CrossEntropyLoss()

    use_amp = amp and device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    order = list(range(len(train_dataset)))
    best_auroc = 0.0
    for epoch in range(epochs):
        model.train()
        # Shuffle the slide order each epoch.
        for idx in torch.randperm(len(order)).tolist():
            features, label, _ = train_dataset[idx]
            features = features.to(device)
            target = torch.tensor([label], device=device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits, _ = model(features)
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        metrics = evaluate(model, val_dataset, device)
        val_auroc = metrics["auroc"] if metrics["auroc"] == metrics["auroc"] else 0.0
        logger.log({"epoch": epoch, "val_auroc": val_auroc, "val_accuracy": metrics["accuracy"]})
        print(f"epoch {epoch:03d}  val_auroc={val_auroc:.4f}  val_acc={metrics['accuracy']:.4f}")

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            if checkpoint is not None:
                torch.save(model.state_dict(), checkpoint)

    logger.finish()
    return best_auroc


def train(config: dict, device: Optional[str] = None) -> float:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger = _make_logger(config)

    labels, splits = read_reference(config["data"]["labels_csv"])
    train_pool = sorted(s for s, sp in splits.items() if sp == "train")
    train_ids, val_ids = slide_level_split(
        train_pool,
        labels,
        val_fraction=config["train"]["val_fraction"],
        seed=config["train"]["seed"],
    )

    features_dir = config["data"]["features_dir"]
    train_ds = SlideBagDataset(train_ids, labels, features_dir)
    val_ds = SlideBagDataset(val_ids, labels, features_dir)

    model = build_mil(
        feature_dim=config["encoder"]["feature_dim"],
        hidden_dim=config["mil"]["hidden_dim"],
        attention_dim=config["mil"]["attention_dim"],
        dropout=config["mil"]["dropout"],
    )

    best = train_aggregator(
        model,
        train_ds,
        val_ds,
        epochs=config["train"]["epochs"],
        lr=config["train"]["lr"],
        weight_decay=config["train"]["weight_decay"],
        amp=config["train"]["amp"],
        device=device,
        checkpoint=config["train"]["checkpoint"],
        logger=logger,
    )
    print(f"best val AUROC: {best:.4f}  ->  saved to {config['train']['checkpoint']}")
    return best


def main() -> None:
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description="Train the attention-MIL aggregator")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    with open(args.config) as fh:
        config = yaml.safe_load(fh)
    train(config)


if __name__ == "__main__":
    main()
