"""Lesion image loading + preprocessing (color constancy) + LesionDS.

Images are read with Pillow and color-corrected with a pure-numpy
`shades_of_gray` step, so those functions stay importable without the heavy
augmentation stack. `albumentations` is imported lazily inside the transform
builders, which keeps the smoke test lean (no albumentations, no OpenCV needed).
"""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# HAM10000 7-way class order and the malignant/pre-malignant subset used for triage.
DX7 = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
DX7_IDX = {d: i for i, d in enumerate(DX7)}
MALIGNANT_DX = {"mel", "bcc", "akiec"}          # melanoma, basal-cell, actinic keratosis / in-situ


def shades_of_gray(img, power=6):
    """Shades-of-Gray color constancy.

    Rebalances the image against a global illuminant estimate so lighting
    differences (which happen to correlate with skin tone) are damped, while the
    lesion's own color is preserved. Deliberately targets illumination, NOT
    melanin — the point of the fairness work is to measure real skin-tone
    performance, not to normalize skin tone away. Expects/returns uint8 RGB.
    """
    x = img.astype(np.float32)
    illum = np.power(np.power(x, power).mean(axis=(0, 1)), 1.0 / power)
    illum = illum / (np.sqrt((illum ** 2).sum()) + 1e-6)
    x = x / (illum * np.sqrt(3) + 1e-6)
    return np.clip(x, 0, 255).astype(np.uint8)


def load_rgb(path):
    """Read an image file into a uint8 RGB numpy array (H, W, 3)."""
    return np.array(Image.open(path).convert("RGB"))


def train_tf(sz=224):
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    return A.Compose([
        A.RandomResizedCrop(size=(sz, sz), scale=(0.7, 1.0)),
        A.HorizontalFlip(), A.VerticalFlip(), A.RandomRotate90(),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=20, p=0.5),
        # Mild only — heavy jitter would destroy the lesion-color signal.
        A.HueSaturationValue(hue_shift_limit=6, sat_shift_limit=10, val_shift_limit=8, p=0.3),
        A.CoarseDropout(p=0.3),                 # cheap hair / occlusion proxy
        A.Normalize(IMAGENET_MEAN, IMAGENET_STD), ToTensorV2(),
    ])


def eval_tf(sz=224):
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    return A.Compose([
        A.SmallestMaxSize(int(sz * 1.14)), A.CenterCrop(sz, sz),
        A.Normalize(IMAGENET_MEAN, IMAGENET_STD), ToTensorV2(),
    ])


class LesionDS(Dataset):
    """Wrap a manifest (parquet path or in-memory DataFrame) of lesion images.

    Each row carries `path`, `malignant` (0/1 triage label), `dx` (7-way class or
    "unknown"), and `fitzpatrick` (skin-tone group anchor, or -1 if unlabeled).
    An unknown `dx` maps to the sentinel -100, which the 7-way loss ignores, so
    the fairness test sets (which have no 7-way labels) still flow through.
    """

    def __init__(self, manifest, split=None, train=False, sz=224, color_constancy=True):
        df = pd.read_parquet(manifest) if isinstance(manifest, str) else manifest
        if split is not None:
            df = df[df["split"] == split]
        self.df = df.reset_index(drop=True)
        self.tf = train_tf(sz) if train else eval_tf(sz)
        self.color_constancy = color_constancy

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = load_rgb(r["path"])
        if self.color_constancy:
            img = shades_of_gray(img)
        x = self.tf(image=img)["image"]
        y_bin = torch.tensor(float(r["malignant"]), dtype=torch.float32)
        y7 = torch.tensor(DX7_IDX.get(r["dx"], -100), dtype=torch.long)
        fst = torch.tensor(int(r["fitzpatrick"]), dtype=torch.long)
        return x, y_bin, y7, fst
