"""Load CT slices + calcium masks and turn them into model-ready tensors.

Real cardiac and chest CT arrives as NIfTI volumes or DICOM series. Both readers
are imported lazily (``nibabel`` for NIfTI, ``pydicom`` for DICOM series), so the
model, the Agatston scorer, and the tests all run without those libraries
installed.

Two things matter for calcium scoring and both are handled here:

* The **network input** is windowed: HU are clipped to a calcium-friendly range
  and scaled to ``[0, 1]`` so the U-Net sees stable contrast.
* The **raw HU** are preserved separately, because the Agatston score depends on
  the absolute HU scale (the 130 HU gate and the density weights). Never score on
  the windowed array.
"""

from __future__ import annotations

import os
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

# Default window for the network input. Centered high so calcium and bone stand
# out; wide enough to keep surrounding anatomy for context.
DEFAULT_WINDOW_CENTER = 400.0
DEFAULT_WINDOW_WIDTH = 1200.0


def window_ct(hu: np.ndarray, center: float, width: float) -> np.ndarray:
    """Clip HU to a window and scale to ``[0, 1]`` float32 for the network."""
    low = center - width / 2.0
    high = center + width / 2.0
    clipped = np.clip(hu.astype(np.float32), low, high)
    return (clipped - low) / max(high - low, 1e-6)


def load_nifti(path: str) -> Tuple[np.ndarray, Tuple[float, float], float]:
    """Read a NIfTI volume as ``(Z, H, W)`` raw HU with spacing metadata.

    Returns the HU array, the in-plane pixel spacing ``(row_mm, col_mm)``, and the
    slice thickness in mm. ``nibabel`` is imported lazily.
    """
    import nibabel as nib

    img = nib.load(path)
    # nibabel gives (H, W, Z); move the slice axis to the front.
    vol = np.asarray(img.dataobj).astype(np.float32)
    vol = np.transpose(vol, (2, 0, 1))
    zooms = img.header.get_zooms()
    row_mm, col_mm = float(zooms[0]), float(zooms[1])
    thickness = float(zooms[2]) if len(zooms) > 2 else 3.0
    return vol, (row_mm, col_mm), thickness


def load_dicom_series(directory: str) -> Tuple[np.ndarray, Tuple[float, float], float]:
    """Read a DICOM series folder as ``(Z, H, W)`` calibrated HU.

    Applies the rescale slope/intercept so the array is in true Hounsfield units,
    and sorts slices by position. ``pydicom`` is imported lazily.
    """
    import pydicom

    files = [
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if not f.startswith(".")
    ]
    slices = [pydicom.dcmread(f) for f in files]
    slices = [s for s in slices if hasattr(s, "ImagePositionPatient")]
    slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))

    first = slices[0]
    row_mm, col_mm = (float(v) for v in first.PixelSpacing)
    thickness = float(getattr(first, "SliceThickness", 3.0))

    volume = []
    for s in slices:
        pixels = s.pixel_array.astype(np.float32)
        slope = float(getattr(s, "RescaleSlope", 1.0))
        intercept = float(getattr(s, "RescaleIntercept", 0.0))
        volume.append(pixels * slope + intercept)  # -> Hounsfield units
    return np.stack(volume, axis=0), (row_mm, col_mm), thickness


def resize_pair(
    ct_slice: np.ndarray, mask: np.ndarray, size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbour resize of a windowed CT slice and its mask to ``size``.

    Nearest-neighbour keeps the mask crisply binary and avoids introducing new HU
    values; it needs no image-processing dependency.
    """
    def _resize(arr: np.ndarray) -> np.ndarray:
        h, w = arr.shape
        ys = (np.linspace(0, h - 1, size)).round().astype(int)
        xs = (np.linspace(0, w - 1, size)).round().astype(int)
        return arr[np.ix_(ys, xs)]

    return _resize(ct_slice), _resize(mask)


def basic_transform(
    ct_slice: np.ndarray,
    mask: np.ndarray,
    size: int = 256,
    center: float = DEFAULT_WINDOW_CENTER,
    width: float = DEFAULT_WINDOW_WIDTH,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Window, resize, and binarize one slice into tensors.

    Args:
        ct_slice: a single axial slice in raw HU, shape ``(H, W)``.
        mask: matching binary calcium mask, shape ``(H, W)``.

    Returns an image tensor of shape ``[1, size, size]`` and a mask tensor of
    shape ``[1, size, size]`` with values in {0, 1}.
    """
    windowed = window_ct(ct_slice, center, width)
    windowed, mask = resize_pair(windowed, mask, size)

    image_t = torch.from_numpy(np.ascontiguousarray(windowed)).unsqueeze(0).float()
    mask_bin = (mask > 0.5).astype(np.float32)
    mask_t = torch.from_numpy(mask_bin).unsqueeze(0).float()
    return image_t, mask_t


class CalciumSliceDataset(Dataset):
    """Axial-slice view over a set of CT volumes and their calcium masks.

    On construction it reads each volume's header to build a flat index of
    ``(volume, slice)`` positions. Volumes are read (and briefly cached) on
    demand so a full set does not have to sit in memory.

    Args:
        ct_paths: NIfTI volume paths (raw HU).
        mask_paths: matching binary calcium mask paths.
        size: square side each slice is resized to.
        positive_only: if True, keep only slices that contain calcium (a strong
            lever against the zero-inflation of a calcium set, where most slices
            are empty). Validation and test should keep every slice.
    """

    def __init__(
        self,
        ct_paths: Sequence[str],
        mask_paths: Sequence[str],
        size: int = 256,
        positive_only: bool = False,
    ) -> None:
        if len(ct_paths) != len(mask_paths):
            raise ValueError("ct_paths and mask_paths must be the same length")
        self.ct_paths: List[str] = list(ct_paths)
        self.mask_paths: List[str] = list(mask_paths)
        self.size = size
        self._cache_idx = -1
        self._cache: Tuple[np.ndarray, np.ndarray] = (None, None)  # type: ignore

        self.index: List[Tuple[int, int]] = []
        for vi, mask_path in enumerate(self.mask_paths):
            mask, _, _ = load_nifti(mask_path)
            for z in range(mask.shape[0]):
                if positive_only and not (mask[z] > 0).any():
                    continue
                self.index.append((vi, z))

    def __len__(self) -> int:
        return len(self.index)

    def _load_volume(self, vi: int) -> Tuple[np.ndarray, np.ndarray]:
        if vi != self._cache_idx:
            ct, _, _ = load_nifti(self.ct_paths[vi])
            mask, _, _ = load_nifti(self.mask_paths[vi])
            self._cache = (ct, mask)
            self._cache_idx = vi
        return self._cache

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        vi, z = self.index[idx]
        ct, mask = self._load_volume(vi)
        return basic_transform(ct[z], mask[z], self.size)


def list_volumes(ct_dir: str, mask_dir: str) -> Tuple[List[str], List[str]]:
    """Pair CT volumes and masks that share a filename across two folders."""
    exts = (".nii", ".nii.gz")
    cts, masks = [], []
    mask_names = set(os.listdir(mask_dir))
    for name in sorted(os.listdir(ct_dir)):
        if not name.endswith(exts):
            continue
        if name in mask_names:
            cts.append(os.path.join(ct_dir, name))
            masks.append(os.path.join(mask_dir, name))
    return cts, masks
