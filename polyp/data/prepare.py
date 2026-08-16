"""Download Kvasir-SEG and CVC-ClinicDB, then build the splits.

Layout produced under ``data/``::

    data/
      kvasir-seg/
        train/images, train/masks
        val/images,   val/masks
        test/images,  test/masks
      cvc-clinicdb/
        images, masks           # the entire set, reserved as the external test

Kvasir-SEG is split 80/10/10 into train / val / in-domain-test. CVC-ClinicDB is
never split for training: the whole dataset is the external test set, which is
the point of the generalization experiment.

Note on leakage: Kvasir-SEG frames can come from the same colonoscopy video.
Where sequence or patient identifiers are available you should group by them so
near-duplicate frames do not straddle the train/test boundary. The public
Kvasir-SEG release does not ship those identifiers, so this script does a
frame-level random split and this limitation is disclosed in the model card.
"""

from __future__ import annotations

import argparse
import os
import shutil
import urllib.request
import zipfile
from typing import List, Tuple

from sklearn.model_selection import train_test_split

# Official open-download release URLs (research use).
KVASIR_URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
CLINICDB_URL = "https://www.dropbox.com/s/p5qe9eotetjnbmq/CVC-ClinicDB.rar?dl=1"

HERE = os.path.dirname(os.path.abspath(__file__))


def _download(url: str, dest: str) -> None:
    if os.path.exists(dest):
        print(f"already downloaded: {dest}")
        return
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest)


def _copy_subset(
    pairs: List[Tuple[str, str]], img_out: str, mask_out: str
) -> None:
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(mask_out, exist_ok=True)
    for img_path, mask_path in pairs:
        shutil.copy(img_path, os.path.join(img_out, os.path.basename(img_path)))
        shutil.copy(mask_path, os.path.join(mask_out, os.path.basename(mask_path)))


def prepare_kvasir(raw_dir: str, out_dir: str, seed: int = 42) -> None:
    """Split the extracted Kvasir-SEG into train/val/test (80/10/10)."""
    img_dir = os.path.join(raw_dir, "Kvasir-SEG", "images")
    mask_dir = os.path.join(raw_dir, "Kvasir-SEG", "masks")
    names = sorted(os.listdir(img_dir))
    pairs = [
        (os.path.join(img_dir, n), os.path.join(mask_dir, n)) for n in names
    ]

    train, rest = train_test_split(pairs, test_size=0.2, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, random_state=seed)

    _copy_subset(train, os.path.join(out_dir, "train", "images"), os.path.join(out_dir, "train", "masks"))
    _copy_subset(val, os.path.join(out_dir, "val", "images"), os.path.join(out_dir, "val", "masks"))
    _copy_subset(test, os.path.join(out_dir, "test", "images"), os.path.join(out_dir, "test", "masks"))
    print(f"Kvasir-SEG split: {len(train)} train / {len(val)} val / {len(test)} test")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download datasets and build splits")
    parser.add_argument("--root", default=HERE, help="where to place the data folders")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="use already-extracted raw folders instead of downloading",
    )
    args = parser.parse_args()

    raw = os.path.join(args.root, "raw")
    os.makedirs(raw, exist_ok=True)

    if not args.skip_download:
        kvasir_zip = os.path.join(raw, "kvasir-seg.zip")
        _download(KVASIR_URL, kvasir_zip)
        with zipfile.ZipFile(kvasir_zip) as zf:
            zf.extractall(raw)
        print(
            "CVC-ClinicDB ships as a .rar archive. Download it from:\n"
            f"  {CLINICDB_URL}\n"
            "extract it, and place frames under data/cvc-clinicdb/images and "
            "masks under data/cvc-clinicdb/masks."
        )

    prepare_kvasir(raw, os.path.join(args.root, "kvasir-seg"), seed=args.seed)
    print("done. See config.yaml for the paths the training and eval scripts expect.")


if __name__ == "__main__":
    main()
