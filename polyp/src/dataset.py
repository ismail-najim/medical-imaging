"""Load colonoscopy image + mask pairs and turn them into model-ready tensors.

Two transform paths:

* A plain resize + normalize path built on numpy/OpenCV, always available.
* A strong-augmentation path built on ``albumentations``, imported lazily so the
  library is only required when you actually ask for heavy augmentation.

Strong photometric augmentation is the cheapest lever against domain shift: it
pushes the model to key on polyp shape and texture instead of one scanner's
color signature, which is exactly what helps on the external test set.
"""

from __future__ import annotations

import os
from typing import Callable, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize_image(img: np.ndarray) -> np.ndarray:
    """Scale an RGB uint8 image to ImageNet-normalized float32."""
    img = img.astype(np.float32) / 255.0
    return (img - IMAGENET_MEAN) / IMAGENET_STD


def resize_pair(
    image: np.ndarray, mask: np.ndarray, size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize an image (bilinear) and its mask (nearest) to ``size`` x ``size``."""
    import cv2

    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return image, mask


def basic_transform(
    image: np.ndarray, mask: np.ndarray, size: int = 352
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Resize, normalize, binarize. No external dependencies beyond OpenCV.

    Returns an image tensor of shape ``[3, size, size]`` and a mask tensor of
    shape ``[1, size, size]`` with values in {0, 1}.
    """
    image, mask = resize_pair(image, mask, size)
    image = normalize_image(image)
    image_t = torch.from_numpy(image).permute(2, 0, 1).contiguous().float()

    mask = (mask > 127).astype(np.float32) if mask.max() > 1 else (mask > 0.5).astype(np.float32)
    mask_t = torch.from_numpy(mask).unsqueeze(0).float()
    return image_t, mask_t


def build_train_augmentation(size: int = 352) -> Callable:
    """Return a heavy albumentations pipeline (geometric + photometric).

    Imported lazily so albumentations is only needed on the strong-aug path.
    """
    try:
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
    except ImportError as exc:  # pragma: no cover - exercised only without the lib
        raise ImportError(
            "Strong augmentation needs 'albumentations'. Install it with "
            "`pip install albumentations`, or use basic_transform instead."
        ) from exc

    return A.Compose(
        [
            A.Resize(size, size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05, scale_limit=0.2, rotate_limit=25, p=0.5
            ),
            A.ElasticTransform(alpha=1, sigma=50, p=0.2),
            # Photometric: force invariance to scanner and lighting.
            A.RandomBrightnessContrast(0.3, 0.3, p=0.5),
            A.HueSaturationValue(20, 30, 20, p=0.4),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.Normalize(mean=tuple(IMAGENET_MEAN), std=tuple(IMAGENET_STD)),
            ToTensorV2(),
        ]
    )


class PolypDataset(Dataset):
    """Image + mask pairs from disk.

    Args:
        image_paths: list of frame paths.
        mask_paths: matching list of ground-truth mask paths.
        size: square side the images are resized to.
        augment: if True, use the albumentations training pipeline; otherwise the
            plain resize+normalize path (used for validation and both test sets).
    """

    def __init__(
        self,
        image_paths: Sequence[str],
        mask_paths: Sequence[str],
        size: int = 352,
        augment: bool = False,
    ) -> None:
        if len(image_paths) != len(mask_paths):
            raise ValueError("image_paths and mask_paths must be the same length")
        self.image_paths: List[str] = list(image_paths)
        self.mask_paths: List[str] = list(mask_paths)
        self.size = size
        self.augment = augment
        self._aug = build_train_augmentation(size) if augment else None

    def __len__(self) -> int:
        return len(self.image_paths)

    def _read_pair(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        import cv2

        image = cv2.imread(self.image_paths[idx])
        if image is None:
            raise FileNotFoundError(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(self.mask_paths[idx])
        return image, mask

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image, mask = self._read_pair(idx)

        if self._aug is not None:
            mask = (mask > 127).astype(np.float32)
            out = self._aug(image=image, mask=mask)
            return out["image"].float(), out["mask"].unsqueeze(0).float()

        return basic_transform(image, mask, self.size)


def list_pairs(image_dir: str, mask_dir: str) -> Tuple[List[str], List[str]]:
    """Pair up frames and masks that share a filename across two folders."""
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    images, masks = [], []
    names = sorted(os.listdir(image_dir))
    mask_names = {os.path.splitext(n)[0]: n for n in os.listdir(mask_dir)}
    for name in names:
        stem, ext = os.path.splitext(name)
        if ext.lower() not in exts:
            continue
        if stem in mask_names:
            images.append(os.path.join(image_dir, name))
            masks.append(os.path.join(mask_dir, mask_names[stem]))
    return images, masks
