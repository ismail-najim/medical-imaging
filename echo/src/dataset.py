"""Load echo frames + LV masks and turn them into model-ready tensors.

Each training sample is a single end-diastole or end-systole frame, its expert
LV-cavity mask, and the per-patient ejection fraction. Samples are listed in a
CSV manifest built by ``data/prepare.py``.

Heavy or format-specific dependencies are imported lazily:

* OpenCV (``cv2``) for ordinary image files and resizing.
* SimpleITK for the MetaImage/NIfTI volumes CAMUS ships (``*.mhd`` / ``*.nii``).

so the light path (a plain PNG frame) works without SimpleITK installed, and
nothing heavy is imported until you actually read data.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

# Value CAMUS uses for the LV cavity class in its ground-truth masks.
CAMUS_LV_LABEL = 1


def read_frame(path: str) -> np.ndarray:
    """Read a single grayscale frame as a float32 array.

    MetaImage/NIfTI volumes (CAMUS) are read with SimpleITK and squeezed to 2D;
    everything else is read as a grayscale image with OpenCV.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in {".mhd", ".mha", ".nii", ".gz", ".nrrd"}:
        import SimpleITK as sitk

        arr = sitk.GetArrayFromImage(sitk.ReadImage(path)).astype(np.float32)
        return np.squeeze(arr)

    import cv2

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img.astype(np.float32)


def read_mask(path: str) -> np.ndarray:
    """Read an LV mask and reduce it to a binary {0, 1} LV-cavity map."""
    ext = os.path.splitext(path)[1].lower()
    if ext in {".mhd", ".mha", ".nii", ".gz", ".nrrd"}:
        import SimpleITK as sitk

        arr = np.squeeze(sitk.GetArrayFromImage(sitk.ReadImage(path)))
        return (arr == CAMUS_LV_LABEL).astype(np.float32)

    import cv2

    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    # A multi-label mask keeps the LV label; a plain binary mask keeps anything on.
    if m.max() > 1 and CAMUS_LV_LABEL < m.max():
        return (m == CAMUS_LV_LABEL).astype(np.float32)
    return (m > 0).astype(np.float32)


def normalize_frame(img: np.ndarray) -> np.ndarray:
    """Z-score a single frame (echo has no fixed intensity scale)."""
    img = img.astype(np.float32)
    return (img - img.mean()) / (img.std() + 1e-6)


def resize_pair(
    image: np.ndarray, mask: np.ndarray, size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize a frame (bilinear) and its mask (nearest) to ``size`` x ``size``."""
    import cv2

    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return image, mask


def basic_transform(
    frame: np.ndarray, mask: np.ndarray, size: int = 256
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Resize, z-score, binarize. No dependencies beyond OpenCV.

    Returns a frame tensor of shape ``[1, size, size]`` and a mask tensor of
    shape ``[1, size, size]`` with values in {0, 1}.
    """
    frame, mask = resize_pair(frame, mask, size)
    frame = normalize_frame(frame)
    frame_t = torch.from_numpy(frame).unsqueeze(0).float()

    mask = (mask > 0.5).astype(np.float32)
    mask_t = torch.from_numpy(mask).unsqueeze(0).float()
    return frame_t, mask_t


def _augment(frame: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
    """Light, dependency-free augmentation: horizontal flip + Gaussian noise.

    Kept deliberately mild — an echo view is not left-right symmetric in the
    clinical sense, but a flip is a reasonable regularizer for the LV cavity, and
    additive noise pushes the model off one machine's speckle signature.
    """
    if rng.random() < 0.5:
        frame = np.ascontiguousarray(frame[:, ::-1])
        mask = np.ascontiguousarray(mask[:, ::-1])
    if rng.random() < 0.3:
        frame = frame + rng.normal(0.0, 0.05 * (frame.std() + 1e-6), frame.shape)
    return frame, mask


class EchoFrameDataset(Dataset):
    """Frame + LV mask + EF triples listed in a manifest.

    Args:
        samples: list of dicts with keys ``image_path``, ``mask_path``, ``ef``
            (EF as a percentage in [0, 100]).
        size: square side frames and masks are resized to.
        augment: if True, apply the light flip/noise augmentation.
        seed: RNG seed for the augmentation.
    """

    def __init__(
        self,
        samples: Sequence[Dict[str, str]],
        size: int = 256,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.samples: List[Dict[str, str]] = list(samples)
        self.size = size
        self.augment = augment
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        row = self.samples[idx]
        frame = read_frame(row["image_path"])
        mask = read_mask(row["mask_path"])
        if self.augment:
            frame, mask = _augment(frame, mask, self._rng)
        frame_t, mask_t = basic_transform(frame, mask, self.size)
        ef = float(row["ef"]) / 100.0
        ef_t = torch.tensor([ef], dtype=torch.float32)
        return frame_t, mask_t, ef_t


def load_manifest(
    csv_path: str, split: Optional[str] = None, source: Optional[str] = None
) -> List[Dict[str, str]]:
    """Read the manifest CSV, optionally filtered by split and/or source."""
    rows: List[Dict[str, str]] = []
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            if split is not None and row.get("split") != split:
                continue
            if source is not None and row.get("source") != source:
                continue
            rows.append(row)
    return rows
