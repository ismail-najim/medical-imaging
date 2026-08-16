"""Evaluation: accuracy/AUROC in-domain + external domain-shift + a skin-tone
fairness report stratified by Fitzpatrick group, plus calibration and abstention.

The metric helpers (`metrics_at_threshold`, `fst_group`, `fairness_table`,
`threshold_for_sensitivity`, `ece`) are pure functions over numpy arrays, so they
run in the smoke test with no model and no data download.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

from src.dataset import LesionDS
from src.model import LesionTriage

FST_GROUPS = ["I-II", "III-IV", "V-VI"]


def metrics_at_threshold(p, y, thr):
    """AUROC (threshold-free) + sensitivity/specificity/PPV/NPV at `thr`."""
    p, y = np.asarray(p), np.asarray(y).astype(int)
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(
        auroc=float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else float("nan"),
        accuracy=float((yhat == y).mean()),
        sensitivity=float(recall_score(y, yhat, zero_division=0)),
        specificity=float(tn / max(tn + fp, 1)),
        ppv=float(precision_score(y, yhat, zero_division=0)),
        npv=float(tn / max(tn + fn, 1)),
        n=int(len(y)), prevalence=float(y.mean()))


def threshold_for_sensitivity(p, y, target_sens=0.90):
    """Melanoma-safe operating point: lowest threshold that still hits target sensitivity."""
    p, y = np.asarray(p), np.asarray(y).astype(int)
    if len(set(y.tolist())) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= target_sens)[0]
    return float(thr[ok[-1]]) if len(ok) else 0.5


def ece(p, y, bins=15):
    """Expected calibration error — how far confidence drifts from reality."""
    p, y = np.asarray(p), np.asarray(y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi)
        if m.sum():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def fst_group(fst):
    """Map a Fitzpatrick scale value (1-6) to a skin-tone group label."""
    fst = np.asarray(fst)
    return np.select(
        [np.isin(fst, [1, 2]), np.isin(fst, [3, 4]), np.isin(fst, [5, 6])],
        FST_GROUPS, default="unknown")


def fairness_table(p, y, fst, thr, min_n=10):
    """Per-Fitzpatrick-group metrics + the light-vs-dark AUROC gap.

    This is the centerpiece: the same threshold applied within each skin-tone
    group so any accuracy/sensitivity gap on darker skin is visible, not averaged
    away. Groups with fewer than `min_n` samples are skipped (too noisy to report).
    """
    p, y, g = np.asarray(p), np.asarray(y).astype(int), fst_group(fst)
    rows = []
    for grp in FST_GROUPS:
        m = g == grp
        if m.sum() < min_n:
            continue
        r = metrics_at_threshold(p[m], y[m], thr)
        r["group"] = grp
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        aurocs = df["auroc"].dropna()
        df.attrs["auroc_gap"] = float(aurocs.max() - aurocs.min()) if len(aurocs) > 1 else 0.0
        sens = df["sensitivity"]
        df.attrs["sensitivity_gap"] = float(sens.max() - sens.min()) if len(sens) > 1 else 0.0
    return df


def abstention_curve(p, y, thr, entropy_gate):
    """Defer high-uncertainty cases; report metrics on the retained set + coverage."""
    p, y = np.asarray(p), np.asarray(y).astype(int)
    ent = -(p * np.log(p + 1e-9) + (1 - p) * np.log(1 - p + 1e-9))
    keep = ent <= entropy_gate
    if keep.sum() == 0:
        return dict(coverage=0.0)
    return dict(coverage=float(keep.mean()), **metrics_at_threshold(p[keep], y[keep], thr))


@torch.no_grad()
def infer(model, ds, dev="cuda", tta=False):
    dl = DataLoader(ds, 64, shuffle=False, num_workers=4)
    model.eval()
    P, Y, F = [], [], []
    for x, yb, _, fst in dl:
        p = model.predict_proba(x.to(dev))
        if tta:                                   # test-time flip averaging
            p = 0.5 * (p + model.predict_proba(torch.flip(x, dims=[3]).to(dev)))
        P.append(p.cpu().numpy()); Y.append(yb.numpy()); F.append(fst.numpy())
    return np.concatenate(P), np.concatenate(Y), np.concatenate(F)


def fit_temperature(model, val_ds, dev="cuda"):
    """Temperature scaling on the validation logits so probabilities mean something."""
    dl = DataLoader(val_ds, 64, shuffle=False)
    logits, ys = [], []
    model.eval()
    with torch.no_grad():
        for x, yb, _, _ in dl:
            lb, _ = model(x.to(dev))
            logits.append(lb.cpu()); ys.append(yb)
    logits, ys = torch.cat(logits), torch.cat(ys)
    T = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([T], lr=0.01, max_iter=60)
    bce = torch.nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad(); loss = bce(logits / T, ys); loss.backward(); return loss

    opt.step(closure)
    model.temperature.fill_(float(T.detach()))
    return float(T.detach())


def fairness_report(model, manifest, thr, dev="cuda"):
    """Run inference over a fairness test set and return the per-group table."""
    p, y, f = infer(model, LesionDS(manifest), dev)
    return fairness_table(p, y, f, thr)


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = LesionTriage(mode="lora").to(dev)
    model.load_state_dict(torch.load("out/best.pt", map_location=dev))
    model.temperature.fill_(1.0)
    fit_temperature(model, LesionDS("data/ham_manifest.parquet", "val"), dev)

    # 1. in-domain HAM10000 test + pick a melanoma-safe operating point
    p, y, _ = infer(model, LesionDS("data/ham_manifest.parquet", "test"), dev)
    thr = threshold_for_sensitivity(p, y, 0.90)
    print("HAM in-domain:", metrics_at_threshold(p, y, thr), "| ECE", round(ece(p, y), 3))

    # 2. external domain shift — expect a real drop; that drop is the honest signal
    for name in ["ddi", "fitz17k", "pad"]:
        pp, yy, _ = infer(model, LesionDS(f"data/{name}_manifest.parquet"), dev)
        print(f"EXTERNAL {name}:", metrics_at_threshold(pp, yy, thr))

    # 3. fairness — Fitzpatrick I-II / III-IV / V-VI on DDI (gold) + Fitzpatrick17k (scale)
    ddi_fair = fairness_report(model, "data/ddi_manifest.parquet", thr, dev)
    print("DDI fairness by skin tone:\n", ddi_fair)
    print("AUROC gap (light vs dark):", ddi_fair.attrs.get("auroc_gap"),
          "| sensitivity gap:", ddi_fair.attrs.get("sensitivity_gap"))
