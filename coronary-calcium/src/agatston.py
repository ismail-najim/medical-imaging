"""The Agatston calcium score, computed deterministically from a mask + CT values.

The learned part of this project is only *where* the calcium is (the mask). The
score itself is the classic Agatston calculation: a transparent, auditable
function of the mask and the raw Hounsfield units (HU). Keeping the number
deterministic means it is reproducible and inspectable, which is exactly what a
clinically meaningful measurement should be.

The algorithm, per axial slice:

1. Keep pixels that are both inside the predicted calcium mask and at or above
   130 HU (the Agatston density gate).
2. Group those pixels into connected lesions (4-connectivity, per slice).
3. Reject lesions smaller than a minimum area (noise).
4. Weight each lesion by its peak HU (1 / 2 / 3 / 4 for 130-199 / 200-299 /
   300-399 / >=400 HU) times its area in mm^2.
5. Sum over every lesion on every slice, then normalize to the historical 3 mm
   slice-thickness convention.

The total maps to a standard risk band: 0, 1-99, 100-399, or 400+.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

# Agatston density threshold in Hounsfield units.
HU_THRESHOLD = 130.0

# Standard coronary-calcium risk bands keyed by category index 0..3.
RISK_BANDS = {
    0: "0 (none)",
    1: "1-99 (mild)",
    2: "100-399 (moderate)",
    3: "400+ (severe)",
}


def density_weight(peak_hu: float) -> int:
    """Agatston density factor from a lesion's peak HU."""
    if peak_hu >= 400:
        return 4
    if peak_hu >= 300:
        return 3
    if peak_hu >= 200:
        return 2
    if peak_hu >= HU_THRESHOLD:
        return 1
    return 0


def label_components(binary: np.ndarray) -> Tuple[np.ndarray, int]:
    """Label 4-connected components of a 2D boolean array.

    Returns an integer label image (0 = background, 1..n = components) and the
    component count. Implemented with an explicit flood fill so the scorer needs
    no image-processing dependency beyond numpy.
    """
    binary = np.asarray(binary, dtype=bool)
    labels = np.zeros(binary.shape, dtype=np.int32)
    height, width = binary.shape
    current = 0
    for i in range(height):
        for j in range(width):
            if not binary[i, j] or labels[i, j] != 0:
                continue
            current += 1
            stack: List[Tuple[int, int]] = [(i, j)]
            labels[i, j] = current
            while stack:
                y, x = stack.pop()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if (
                        0 <= ny < height
                        and 0 <= nx < width
                        and binary[ny, nx]
                        and labels[ny, nx] == 0
                    ):
                        labels[ny, nx] = current
                        stack.append((ny, nx))
    return labels, current


def _as_volume(arr: np.ndarray) -> np.ndarray:
    """Treat a 2D slice as a single-slice volume so one code path handles both."""
    arr = np.asarray(arr)
    return arr[None, ...] if arr.ndim == 2 else arr


def agatston_score(
    ct_hu: np.ndarray,
    calcium_mask: np.ndarray,
    pixel_spacing_mm: Tuple[float, float] = (1.0, 1.0),
    slice_thickness_mm: float = 3.0,
    min_area_mm2: float = 1.0,
) -> float:
    """Compute the total Agatston score.

    Args:
        ct_hu: CT volume in raw Hounsfield units, shape ``(Z, H, W)`` or a single
            slice ``(H, W)``. Do not normalize this array — the score depends on
            the absolute HU scale.
        calcium_mask: predicted binary calcium mask, same shape as ``ct_hu``.
        pixel_spacing_mm: in-plane pixel spacing ``(row_mm, col_mm)``.
        slice_thickness_mm: slice thickness; the score is normalized to the 3 mm
            Agatston convention.
        min_area_mm2: lesions below this area (mm^2) are treated as noise.

    Returns:
        The total Agatston score as a float.
    """
    ct = _as_volume(ct_hu).astype(np.float32)
    mask = _as_volume(calcium_mask)
    if ct.shape != mask.shape:
        raise ValueError(f"ct_hu {ct.shape} and mask {mask.shape} must match")

    row_mm, col_mm = pixel_spacing_mm
    pixel_area = float(row_mm) * float(col_mm)

    total = 0.0
    for z in range(ct.shape[0]):
        gated = (mask[z] > 0) & (ct[z] >= HU_THRESHOLD)
        if not gated.any():
            continue
        labels, n = label_components(gated)
        for k in range(1, n + 1):
            comp = labels == k
            area = float(comp.sum()) * pixel_area
            if area < min_area_mm2:
                continue
            peak = float(ct[z][comp].max())
            total += area * density_weight(peak)

    return total * (float(slice_thickness_mm) / 3.0)


def risk_category(score: float) -> int:
    """Map a total Agatston score to a risk-band index in ``0..3``.

    Bands: 0 (none), 1-99 (mild), 100-399 (moderate), 400+ (severe).
    """
    return int(np.digitize(score, [1, 100, 400]))


def risk_band(score: float) -> str:
    """Human-readable risk band for a score."""
    return RISK_BANDS[risk_category(score)]
