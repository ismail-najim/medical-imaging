"""Download the open coronary-calcium CT set and build patient-level splits.

Primary dataset (open, one-click, commercial-clean):

    Open coronary artery calcium CT set on Zenodo
      203 non-gated chest CT volumes with expert per-voxel labels (background +
      tissue classes + a coronary-calcium class), released under the MIT license
      (commercial use permitted). No account or agreement needed.

Optional second dataset (research registration, non-commercial):

    COCA — Stanford AIMI
      789 gated cardiac CT volumes with reference Agatston scores, released under
      the Stanford Research Use Agreement (non-commercial). Sign the agreement on
      the Stanford AIMI page, download the series, and drop them into a raw folder
      following the same ``ct/`` + ``masks/`` layout.

This script converts the multi-class labels down to a binary coronary-calcium
mask, computes a reference Agatston score per volume so the split can be
stratified on risk band (the set is dominated by zero-calcium scans), and writes
a patient-level train/val/test split.

Layout produced under ``data/``::

    data/
      train/ct, train/masks
      val/ct,   val/masks
      test/ct,  test/masks
      manifest.csv          # per-volume: id, split, spacing, ref score, band

Splits are grouped by patient id so no patient straddles the train/test
boundary, and stratified on risk band with scikit-learn's StratifiedGroupKFold.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import urllib.request
import zipfile
from typing import List, Tuple

import numpy as np

# The coronary-calcium class id(s) in the source label maps. The open set uses a
# multi-class labeling; reduce it to a binary coronary-calcium vs rest mask.
# Adjust if your copy of the labels uses a different id for coronary calcium.
CALCIUM_CLASSES = (1,)

# Set this to the archive URL of the open Zenodo record you downloaded from, or
# pass --url on the command line. Left blank so the script never fetches an
# unverified location on its own; --skip-download works from an extracted folder.
ZENODO_ARCHIVE_URL = ""

HERE = os.path.dirname(os.path.abspath(__file__))


def _download(url: str, dest: str) -> None:
    if os.path.exists(dest):
        print(f"already downloaded: {dest}")
        return
    if not url:
        raise SystemExit(
            "No download URL set. Open the Zenodo coronary-calcium record, copy "
            "the archive link, and pass it with --url (or extract it yourself and "
            "run with --skip-download)."
        )
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest)


def _reduce_to_binary(mask: np.ndarray) -> np.ndarray:
    """Collapse a multi-class label map to a binary coronary-calcium mask."""
    return np.isin(mask, list(CALCIUM_CLASSES)).astype(np.uint8)


def _risk_band(score: float) -> int:
    if score == 0:
        return 0
    if score < 100:
        return 1
    if score < 400:
        return 2
    return 3


def _find_pairs(raw_dir: str) -> List[Tuple[str, str, str]]:
    """Find (patient_id, ct_path, mask_path) triples in a raw folder.

    Expects ``ct/`` and ``masks/`` subfolders of matching NIfTI filenames.
    """
    ct_dir = os.path.join(raw_dir, "ct")
    mask_dir = os.path.join(raw_dir, "masks")
    if not (os.path.isdir(ct_dir) and os.path.isdir(mask_dir)):
        raise SystemExit(
            f"expected {ct_dir} and {mask_dir}. Arrange the raw data as "
            "ct/<id>.nii.gz + masks/<id>.nii.gz."
        )
    masks = set(os.listdir(mask_dir))
    pairs = []
    for name in sorted(os.listdir(ct_dir)):
        if not name.endswith((".nii", ".nii.gz")):
            continue
        if name in masks:
            pid = name.replace(".nii.gz", "").replace(".nii", "")
            pairs.append((pid, os.path.join(ct_dir, name), os.path.join(mask_dir, name)))
    return pairs


def _write_split(rows, out_dir: str) -> None:
    """Copy CT volumes and write binary masks into a split folder."""
    import nibabel as nib

    ct_out = os.path.join(out_dir, "ct")
    mask_out = os.path.join(out_dir, "masks")
    os.makedirs(ct_out, exist_ok=True)
    os.makedirs(mask_out, exist_ok=True)
    for pid, ct_path, mask_path, _score, _band in rows:
        name = f"{pid}.nii.gz"
        shutil.copy(ct_path, os.path.join(ct_out, name))
        mask_img = nib.load(mask_path)
        binary = _reduce_to_binary(np.asarray(mask_img.dataobj))
        nib.save(nib.Nifti1Image(binary, mask_img.affine, mask_img.header),
                 os.path.join(mask_out, name))


def prepare(raw_dir: str, out_dir: str, seed: int = 42) -> None:
    from sklearn.model_selection import StratifiedGroupKFold

    from src.agatston import agatston_score
    from src.dataset import load_nifti

    pairs = _find_pairs(raw_dir)
    print(f"found {len(pairs)} CT/mask pairs")

    rows = []
    for pid, ct_path, mask_path in pairs:
        ct, spacing, thickness = load_nifti(ct_path)
        mask, _, _ = load_nifti(mask_path)
        binary = _reduce_to_binary(mask)
        score = agatston_score(ct, binary, spacing, thickness)
        rows.append((pid, ct_path, mask_path, score, _risk_band(score)))

    bands = np.array([r[4] for r in rows])
    groups = np.arange(len(rows))  # one patient per volume in the open set

    # Patient-level, band-stratified: hold out one fifth as test, one fifth as val.
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(sgkf.split(rows, bands, groups))
    test_idx = folds[0][1]
    val_idx = folds[1][1]
    train_idx = np.array(
        [i for i in range(len(rows)) if i not in set(test_idx) | set(val_idx)]
    )

    _write_split([rows[i] for i in train_idx], os.path.join(out_dir, "train"))
    _write_split([rows[i] for i in val_idx], os.path.join(out_dir, "val"))
    _write_split([rows[i] for i in test_idx], os.path.join(out_dir, "test"))

    with open(os.path.join(out_dir, "manifest.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["patient_id", "split", "ref_agatston", "risk_band"])
        split_of = {}
        for i in train_idx:
            split_of[i] = "train"
        for i in val_idx:
            split_of[i] = "val"
        for i in test_idx:
            split_of[i] = "test"
        for i, r in enumerate(rows):
            writer.writerow([r[0], split_of[i], f"{r[3]:.1f}", r[4]])

    print(
        f"split: {len(train_idx)} train / {len(val_idx)} val / {len(test_idx)} test"
    )
    print(f"wrote {os.path.join(out_dir, 'manifest.csv')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download data and build splits")
    parser.add_argument("--root", default=HERE, help="where to place the split folders")
    parser.add_argument("--url", default=ZENODO_ARCHIVE_URL, help="Zenodo archive URL")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="use an already-extracted raw/ folder instead of downloading",
    )
    args = parser.parse_args()

    raw = os.path.join(args.root, "raw")
    os.makedirs(raw, exist_ok=True)

    if not args.skip_download:
        archive = os.path.join(raw, "coronary-calcium.zip")
        _download(args.url, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(raw)

    prepare(raw, args.root, seed=args.seed)
    print("done. See config.yaml for the paths the training and eval scripts expect.")


if __name__ == "__main__":
    main()
