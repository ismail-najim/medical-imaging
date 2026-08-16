"""Turn whole-slide images into cached tile features, one file per slide.

This is the one expensive pass in the whole pipeline. For every slide it:

1. finds the tiles that actually contain tissue (a saturation-threshold mask
   drops the glass and background),
2. reads each tile at roughly 20x magnification,
3. runs it through the frozen encoder to get a feature vector, and
4. saves ``<slide_id>.pt`` = ``{"features": [n_tiles, dim], "coords": [n_tiles, 2]}``.

Everything downstream (training the aggregator, tuning it, evaluating it) reads
these cached files and never touches an image again, so you pay the big-backbone
cost exactly once.

Primary dataset: **CAMELYON16** — 400 breast sentinel-lymph-node whole-slide
images (270 train / 130 test) with slide-level tumor/normal labels, released
**CC0** with a direct, credential-free download and an official train/test split.
Slide is the patient unit; the label is positive if the slide contains any
metastasis. The pixel lesion annotations are not used for training here.

Smaller alternative for a quick sanity check: **PatchCamelyon (PCam)** — 327,680
pre-tiled 96x96 patches derived from CAMELYON16, also CC0, which loads in seconds
and lets you validate the encoder-plus-head plumbing before touching a full slide.
(**NCT-CRC-HE-100K**, 100k colorectal patches under CC-BY, is another small,
T4-friendly patch set.)

The heavy dependencies — ``openslide`` to read slides and ``timm`` for a
pretrained encoder — are imported lazily. Pass ``--tiny-encoder`` to cache
features with the random-init encoder and no downloads, which is handy for a full
dry run of the plumbing.
"""

from __future__ import annotations

import argparse
import os
from typing import List, Tuple

import numpy as np
import torch

# Official CAMELYON16 mirror (CC0, no account). The release ships pyramidal .tif
# slides plus reference.csv mapping each slide to its tumor/normal label.
CAMELYON16_INFO = "https://camelyon17.grand-challenge.org/Data/"

HERE = os.path.dirname(os.path.abspath(__file__))


def tissue_tile_coords(
    slide,
    tile_size: int = 256,
    target_mag: float = 20.0,
    saturation_threshold: int = 15,
    tissue_fraction: float = 0.5,
    thumbnail_size: int = 2048,
) -> List[Tuple[int, int, int, int]]:
    """Find the top-left coordinates of tiles that contain tissue.

    A low-resolution thumbnail is converted to HSV and thresholded on the
    saturation channel — stained tissue is colorful, glass and background are not.
    Only tiles whose thumbnail footprint is mostly above the threshold are kept.

    Returns a list of ``(x0, y0, level, read_size)`` where ``x0, y0`` are level-0
    pixel coordinates, ``level`` is the pyramid level to read from, and
    ``read_size`` is how many level-0 pixels the tile spans (resized to
    ``tile_size`` after reading).
    """
    import openslide

    base_mag = float(
        slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, 40)
    )
    downsample = base_mag / target_mag
    level = slide.get_best_level_for_downsample(downsample)
    read_size = int(tile_size * downsample)
    step = read_size

    thumb = slide.get_thumbnail((thumbnail_size, thumbnail_size)).convert("HSV")
    saturation = np.asarray(thumb)[:, :, 1]
    width, height = slide.dimensions
    sx = thumb.size[0] / width
    sy = thumb.size[1] / height

    coords: List[Tuple[int, int, int, int]] = []
    for y in range(0, height - step, step):
        for x in range(0, width - step, step):
            ty0, tx0 = int(y * sy), int(x * sx)
            patch = saturation[ty0 : ty0 + max(1, int(step * sy)), tx0 : tx0 + max(1, int(step * sx))]
            if patch.size and (patch > saturation_threshold).mean() > tissue_fraction:
                coords.append((x, y, level, read_size))
    return coords


@torch.no_grad()
def cache_slide_features(
    slide_path: str,
    encoder,
    transform,
    out_path: str,
    tile_size: int = 256,
    batch_size: int = 64,
    device: str = "cpu",
) -> int:
    """Embed every tissue tile of one slide and save the feature bag.

    Returns the number of tiles cached. The encoder is expected to be frozen.
    """
    import openslide

    slide = openslide.OpenSlide(slide_path)
    try:
        coords = tissue_tile_coords(slide, tile_size=tile_size)
        features: List[torch.Tensor] = []
        batch: List[torch.Tensor] = []

        def flush() -> None:
            if not batch:
                return
            tiles = torch.stack(batch).to(device)
            features.append(encoder(tiles).cpu())
            batch.clear()

        for x, y, level, read_size in coords:
            tile = slide.read_region((x, y), level, (read_size, read_size)).convert("RGB")
            batch.append(transform(tile))
            if len(batch) == batch_size:
                flush()
        flush()

        if features:
            feats = torch.cat(features, dim=0)
        else:
            feats = torch.empty((0, encoder.feature_dim))
        coord_tensor = torch.tensor([(c[0], c[1]) for c in coords], dtype=torch.long)
    finally:
        slide.close()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save({"features": feats, "coords": coord_tensor}, out_path)
    return int(feats.shape[0])


def _list_slides(slides_dir: str) -> List[str]:
    exts = {".tif", ".tiff", ".svs", ".ndpi"}
    names = sorted(os.listdir(slides_dir))
    return [n for n in names if os.path.splitext(n)[1].lower() in exts]


def main() -> None:
    from src.encoder import build_encoder, build_tile_transform

    parser = argparse.ArgumentParser(
        description="Tile whole-slide images and cache frozen-encoder features"
    )
    parser.add_argument(
        "--slides-dir",
        default=os.path.join(HERE, "slides"),
        help="folder of .tif whole-slide images",
    )
    parser.add_argument(
        "--features-dir",
        default=os.path.join(HERE, "features"),
        help="where to write <slide_id>.pt feature bags",
    )
    parser.add_argument(
        "--backbone-name",
        default="hf-hub:bioptimus/H-optimus-0",
        help="timm encoder name (Apache-2.0 H-optimus-0 is the default)",
    )
    parser.add_argument(
        "--tiny-encoder",
        action="store_true",
        help="use the random-init encoder (no downloads) for a plumbing dry run",
    )
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--feature-dim", type=int, default=1536)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.isdir(args.slides_dir):
        print(
            "No slides folder found. CAMELYON16 (CC0) is a direct download; see:\n"
            f"  {CAMELYON16_INFO}\n"
            f"Place the .tif slides under {args.slides_dir} and its reference.csv "
            "next to config.yaml, then rerun. For a quick check without whole "
            "slides, PatchCamelyon (PCam, CC0) is a pre-tiled alternative."
        )
        return

    encoder = build_encoder(
        backbone_name=None if args.tiny_encoder else args.backbone_name,
        pretrained=not args.tiny_encoder,
        feature_dim=args.feature_dim,
        device=device,
    )
    transform = build_tile_transform(tile_size=args.tile_size)

    slides = _list_slides(args.slides_dir)
    if not slides:
        print(f"no whole-slide images found under {args.slides_dir}")
        return

    for name in slides:
        slide_id = os.path.splitext(name)[0]
        out_path = os.path.join(args.features_dir, f"{slide_id}.pt")
        if os.path.exists(out_path):
            print(f"already cached: {slide_id}")
            continue
        n = cache_slide_features(
            os.path.join(args.slides_dir, name),
            encoder,
            transform,
            out_path,
            tile_size=args.tile_size,
            device=device,
        )
        print(f"cached {slide_id}: {n} tiles -> {out_path}")

    print("done. Train the aggregator with `python -m src.train --config config.yaml`.")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, os.path.dirname(HERE))
    main()
