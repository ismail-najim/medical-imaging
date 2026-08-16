"""Training loop: AMP, class-balanced sampling, lesion-grouped splits.

Trains on the HAM10000 manifest (which carries the grouped `split` column built
by data/prepare.py). Experiment tracking with Weights & Biases is optional — pass
`--no-wandb` to skip it entirely.

Usage:  python -m src.train              # with W&B if installed / configured
        python -m src.train --no-wandb   # no tracking, no wandb dependency
"""
import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn


def seed_all(s=42):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def balanced_sampler(ds):
    """Oversample the rare malignant class so each batch is roughly balanced."""
    from torch.utils.data import WeightedRandomSampler
    y = ds.df["malignant"].values.astype(float)
    pos = max(y.mean(), 1e-3)
    w = np.where(y == 1, 1.0 / pos, 1.0 / max(1 - pos, 1e-3))
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(w), replacement=True)


def train(cfg, use_wandb=True):
    from torch.cuda.amp import GradScaler, autocast
    from torch.utils.data import DataLoader

    from src.dataset import LesionDS
    from src.model import LesionTriage

    seed_all(cfg["seed"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = LesionDS(f"{cfg['data']}/ham_manifest.parquet", "train", train=True)
    va = LesionDS(f"{cfg['data']}/ham_manifest.parquet", "val")
    dl_tr = DataLoader(tr, cfg["bs"], sampler=balanced_sampler(tr),
                       num_workers=4, pin_memory=True, drop_last=True)
    dl_va = DataLoader(va, cfg["bs"], shuffle=False, num_workers=4, pin_memory=True)

    model = LesionTriage(mode=cfg["mode"], lora_r=cfg["lora_r"]).to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg["lr"], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg["epochs"] * len(dl_tr), 1))
    prev = max(tr.df["malignant"].mean(), 1e-3)
    pos_w = torch.tensor([(1 - prev) / prev], device=dev)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)             # class-balanced triage loss
    ce = nn.CrossEntropyLoss(ignore_index=-100)             # 7-way aux, ignores unlabeled
    scaler = GradScaler(enabled=(dev == "cuda"))

    if use_wandb:
        import wandb
        wandb.init(project="skin-triage-fair", config=cfg)

    best_auroc = 0.0
    for ep in range(cfg["epochs"]):
        model.train()
        for x, yb, y7, _ in dl_tr:
            x, yb, y7 = x.to(dev), yb.to(dev), y7.to(dev)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=(dev == "cuda")):
                lb, l7 = model(x)
                loss = bce(lb, yb) + cfg["aux_w"] * ce(l7, y7)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            if use_wandb:
                wandb.log({"loss": float(loss.item()), "lr": sched.get_last_lr()[0]})
        auroc = quick_val_auroc(model, dl_va, dev)
        if use_wandb:
            wandb.log({"val_auroc": auroc, "epoch": ep})
        if auroc > best_auroc:
            best_auroc = auroc
            torch.save(model.state_dict(), f"{cfg['out']}/best.pt")
    if use_wandb:
        wandb.finish()
    return best_auroc


@torch.no_grad()
def quick_val_auroc(model, dl, dev):
    from sklearn.metrics import roc_auc_score
    model.eval()
    P, Y = [], []
    for x, yb, _, _ in dl:
        P.append(model.predict_proba(x.to(dev)).cpu().numpy())
        Y.append(yb.numpy())
    p, y = np.concatenate(P), np.concatenate(Y)
    return float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-wandb", action="store_true", help="disable Weights & Biases tracking")
    args = ap.parse_args()
    cfg = dict(seed=42, data="data", out="out", mode="lora", lora_r=16,
               bs=32, lr=1e-3, epochs=10, aux_w=0.3)
    os.makedirs(cfg["out"], exist_ok=True)
    print("best malignant AUROC:", train(cfg, use_wandb=not args.no_wandb))
