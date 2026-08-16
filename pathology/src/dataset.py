"""A bag-of-cached-tile-features dataset, grouped and split at the slide level.

After the one heavy encoding pass, each slide lives on disk as a small ``.pt``
file holding its tile features (``[n_tiles, feature_dim]``) and the tile
coordinates. This module reads a reference table of slide -> label and yields one
bag per slide.

The split is done at the **slide level**, which is the patient unit here. A slide
must never be partly in train and partly in test: tiles from one slide are highly
correlated, so letting them straddle the split leaks the answer and inflates every
number. :func:`slide_level_split` enforces that grouping, and
:func:`check_no_leakage` is a guard the tests call.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class SlideBagDataset(Dataset):
    """One cached feature bag per slide.

    Args:
        slide_ids: slide identifiers to include.
        labels: slide -> integer label (0 normal, 1 tumor).
        features_dir: directory holding ``<slide_id>.pt`` feature files.
    """

    def __init__(
        self,
        slide_ids: Sequence[str],
        labels: Dict[str, int],
        features_dir: str,
    ) -> None:
        self.slide_ids: List[str] = list(slide_ids)
        self.labels = labels
        self.features_dir = features_dir

    def __len__(self) -> int:
        return len(self.slide_ids)

    def feature_path(self, slide_id: str) -> str:
        return os.path.join(self.features_dir, f"{slide_id}.pt")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        slide_id = self.slide_ids[idx]
        blob = torch.load(self.feature_path(slide_id), map_location="cpu")
        features = blob["features"].float()
        return features, int(self.labels[slide_id]), slide_id


class InMemoryBagDataset(Dataset):
    """A bag dataset backed by in-memory tensors, for tests and quick runs.

    Args:
        bags: list of ``[n_tiles, feature_dim]`` tensors.
        labels: matching list of integer labels.
        slide_ids: optional identifiers; defaults to ``slide_0``, ``slide_1`` ...
    """

    def __init__(
        self,
        bags: Sequence[torch.Tensor],
        labels: Sequence[int],
        slide_ids: Optional[Sequence[str]] = None,
    ) -> None:
        if len(bags) != len(labels):
            raise ValueError("bags and labels must be the same length")
        self.bags = list(bags)
        self.labels = list(labels)
        self.slide_ids = (
            list(slide_ids) if slide_ids is not None else [f"slide_{i}" for i in range(len(bags))]
        )

    def __len__(self) -> int:
        return len(self.bags)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        return self.bags[idx].float(), int(self.labels[idx]), self.slide_ids[idx]


def read_reference(labels_csv: str) -> Tuple[Dict[str, int], Dict[str, str]]:
    """Read a ``slide_id,label,split`` reference table.

    ``label`` is ``tumor``/``normal`` (or ``1``/``0``); ``split`` is
    ``train``/``test``. Returns a slide -> label map and a slide -> split map.
    """
    labels: Dict[str, int] = {}
    splits: Dict[str, str] = {}
    with open(labels_csv, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            slide_id = row["slide_id"].strip()
            labels[slide_id] = _parse_label(row["label"])
            splits[slide_id] = row.get("split", "train").strip() or "train"
    return labels, splits


def _parse_label(raw: str) -> int:
    value = raw.strip().lower()
    if value in {"1", "tumor", "positive", "metastasis"}:
        return 1
    if value in {"0", "normal", "negative"}:
        return 0
    raise ValueError(f"unrecognized label: {raw!r}")


def slide_level_split(
    slide_ids: Sequence[str],
    labels: Dict[str, int],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Carve a validation set out of the training slides, stratified by label.

    The unit is the whole slide, so a slide lands entirely in train or entirely
    in validation. Stratifying keeps the tumor/normal balance similar on both
    sides.
    """
    rng = np.random.default_rng(seed)
    train_ids: List[str] = []
    val_ids: List[str] = []
    for label_value in (0, 1):
        group = [s for s in slide_ids if labels[s] == label_value]
        group = list(rng.permutation(group))
        n_val = int(round(len(group) * val_fraction))
        val_ids.extend(group[:n_val])
        train_ids.extend(group[n_val:])
    return sorted(train_ids), sorted(val_ids)


def check_no_leakage(*id_groups: Sequence[str]) -> bool:
    """Return True if no slide id appears in more than one split.

    A cheap, explicit guard against the most damaging mistake in this pipeline:
    the same slide showing up in two splits.
    """
    seen: set = set()
    for group in id_groups:
        group_set = set(group)
        if seen & group_set:
            return False
        seen |= group_set
    return True
