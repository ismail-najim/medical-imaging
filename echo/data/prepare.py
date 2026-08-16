"""Index a downloaded CAMUS dataset and build patient-grouped splits.

CAMUS is not a direct download: you register a free academic account, accept the
non-commercial research terms, and download the patient archive. This script
takes that already-extracted folder and writes a manifest CSV the training and
evaluation code reads.

Expected CAMUS layout (per patient)::

    patient0001/
      patient0001_2CH_ED.mhd  patient0001_2CH_ED_gt.mhd
      patient0001_2CH_ES.mhd  patient0001_2CH_ES_gt.mhd
      patient0001_4CH_ED.mhd  ... (and 4CH ES, plus sequences)
      Info_2CH.cfg  Info_4CH.cfg      # key: value lines incl. LVef, ImageQuality, ED, ES

Manifest columns::

    patient_id, source, view, phase, image_path, mask_path, ef, image_quality, split

Splits are made with ``StratifiedGroupKFold`` grouped by patient, so no patient
appears in two splits (avoiding the classic near-duplicate-frame leakage), and
stratified by EF band and image-quality grade so each split has a comparable mix.
EchoNet-Dynamic (Stanford Research Use Agreement) can be appended as an external
test source; see the note printed at the end.
"""

from __future__ import annotations

import argparse
import configparser
import csv
import glob
import os
from typing import Dict, List

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
QUALITY_MAP = {"Good": 2, "Medium": 1, "Poor": 0}
FIELDS = [
    "patient_id",
    "source",
    "view",
    "phase",
    "image_path",
    "mask_path",
    "ef",
    "image_quality",
    "split",
]


def _read_cfg(path: str) -> Dict[str, str]:
    """Read a CAMUS ``Info_*.cfg`` file (key: value lines, no section header)."""
    cfg = configparser.ConfigParser()
    with open(path) as fh:
        cfg.read_string("[d]\n" + fh.read())
    return dict(cfg["d"])


def index_camus(root: str) -> List[Dict[str, object]]:
    """Walk a CAMUS folder and list every ED/ES frame with a matching mask."""
    rows: List[Dict[str, object]] = []
    for pdir in sorted(glob.glob(os.path.join(root, "patient*"))):
        pid = os.path.basename(pdir)
        for view in ("2CH", "4CH"):
            cfg_path = os.path.join(pdir, f"Info_{view}.cfg")
            if not os.path.exists(cfg_path):
                continue
            info = _read_cfg(cfg_path)
            ef = float(info.get("LVef", "nan"))
            iq = QUALITY_MAP.get(info.get("ImageQuality", "Medium"), 1)
            for phase in ("ED", "ES"):
                img = os.path.join(pdir, f"{pid}_{view}_{phase}.mhd")
                gt = os.path.join(pdir, f"{pid}_{view}_{phase}_gt.mhd")
                if os.path.exists(img) and os.path.exists(gt) and not np.isnan(ef):
                    rows.append(
                        {
                            "patient_id": pid,
                            "source": "camus",
                            "view": view,
                            "phase": phase,
                            "image_path": img,
                            "mask_path": gt,
                            "ef": ef,
                            "image_quality": iq,
                        }
                    )
    return rows


def _ef_band(ef: float) -> int:
    """Coarse EF band for stratification: reduced / mid / preserved."""
    if ef < 40:
        return 0
    if ef < 50:
        return 1
    return 2


def assign_splits(
    rows: List[Dict[str, object]], seed: int = 42, n_splits: int = 5
) -> None:
    """Add a train/val/test ``split`` to each row, grouped by patient.

    One held-out fold becomes ``test``; a slice of the remaining patients becomes
    ``val``; the rest is ``train``. Stratification uses ``EF band x image quality``.
    """
    patients = [r["patient_id"] for r in rows]
    groups = np.array(patients)
    strata = np.array([_ef_band(float(r["ef"])) * 3 + int(r["image_quality"]) for r in rows])
    y = strata  # StratifiedGroupKFold needs a per-sample label

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(np.zeros(len(rows)), y, groups))
    train_idx, test_idx = folds[0]

    # Carve a validation set out of the training patients (not just frames).
    train_patients = sorted({patients[i] for i in train_idx})
    rng = np.random.default_rng(seed)
    rng.shuffle(train_patients)
    n_val = max(1, len(train_patients) // 8)
    val_patients = set(train_patients[:n_val])

    test_set = set(test_idx.tolist())
    for i, row in enumerate(rows):
        if i in test_set:
            row["split"] = "test"
        elif row["patient_id"] in val_patients:
            row["split"] = "val"
        else:
            row["split"] = "train"


def write_manifest(rows: List[Dict[str, object]], out_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in FIELDS})


def main() -> None:
    parser = argparse.ArgumentParser(description="Index CAMUS and build patient-grouped splits")
    parser.add_argument(
        "--camus",
        required=True,
        help="path to the extracted CAMUS folder (contains patient0001/, ...)",
    )
    parser.add_argument("--out", default=os.path.join(HERE, "manifest.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = index_camus(args.camus)
    if not rows:
        raise SystemExit(
            "No CAMUS frames found. Register a free academic account on the CAMUS "
            "portal (CREATIS), accept the non-commercial research terms, download and "
            "extract the patient archive, then point --camus at it."
        )
    assign_splits(rows, seed=args.seed)
    write_manifest(rows, args.out)

    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["split"]] = counts.get(r["split"], 0) + 1
    print(f"wrote {len(rows)} frames to {args.out}")
    print("split sizes:", counts)
    print(
        "\nTo add an external test source, sign the Stanford Research Use Agreement for\n"
        "EchoNet-Dynamic, rasterize its VolumeTracings into LV masks, and append rows\n"
        "with source='echonet' to the manifest. src.eval then reports the CAMUS->EchoNet\n"
        "domain shift automatically."
    )


if __name__ == "__main__":
    main()
