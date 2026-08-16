"""Gradio demo: get a slide-level cancer probability and an attention heatmap.

Two ways to feed it:

* **A cached feature bag** (a ``.pt`` file with ``features`` and ``coords``, as
  produced by ``data/prepare.py``) — the realistic path for a whole slide that
  has already been tiled and embedded. The heatmap is painted from the tile
  coordinates.
* **A small image** — the demo tiles it into a grid on the fly, embeds each tile
  with the encoder, and lays the attention weights back over the grid. Handy for
  a quick look without a gigapixel slide; with the random-init encoder it only
  exercises the plumbing, not real pathology.

Everything shown is an assistive visualization for a pathologist, not a diagnosis.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.encoder import build_encoder, build_tile_transform  # noqa: E402
from src.mil import build_mil, slide_probability  # noqa: E402


def load_aggregator(weights: str, config: dict, device: str):
    model = build_mil(
        feature_dim=config["encoder"]["feature_dim"],
        hidden_dim=config["mil"]["hidden_dim"],
        attention_dim=config["mil"]["attention_dim"],
        dropout=config["mil"]["dropout"],
    ).to(device)
    if os.path.exists(weights):
        model.load_state_dict(torch.load(weights, map_location=device))
    else:
        print(f"warning: weights '{weights}' not found; using an untrained aggregator.")
    model.eval()
    return model


def _colorize(weights_grid: np.ndarray) -> np.ndarray:
    """Turn a 2-D array of attention weights into an RGB heatmap image."""
    import matplotlib.cm as cm

    span = weights_grid.max() - weights_grid.min()
    normed = (weights_grid - weights_grid.min()) / (span + 1e-8)
    rgb = cm.get_cmap("jet")(normed)[:, :, :3]
    return (rgb * 255).astype(np.uint8)


def heatmap_from_coords(coords: torch.Tensor, attention: torch.Tensor, canvas: int = 256) -> np.ndarray:
    """Paint per-tile attention onto a grid using each tile's slide coordinates."""
    coords = coords.numpy()
    attn = attention.detach().numpy()
    if len(coords) == 0:
        return np.zeros((canvas, canvas, 3), dtype=np.uint8)

    max_xy = coords.max(axis=0) + 1
    scale = canvas / max(max_xy.max(), 1)
    grid = np.zeros((canvas, canvas), dtype=np.float32)
    cell = max(1, int(round(scale * (np.median(np.diff(np.unique(coords[:, 0]))) if len(coords) > 1 else 1))))
    for (x, y), w in zip(coords, attn):
        cx, cy = int(x * scale), int(y * scale)
        grid[cy : cy + cell, cx : cx + cell] = w
    return _colorize(grid)


def make_predict_fn(model, encoder, transform, device: str, tile_size: int, grid: int = 8):
    @torch.no_grad()
    def predict(feature_file, image):
        # Path A: a cached feature bag uploaded as a .pt file.
        if feature_file is not None:
            blob = torch.load(feature_file.name, map_location="cpu")
            features = blob["features"].float().to(device)
            coords = blob.get("coords", torch.zeros((len(features), 2), dtype=torch.long))
            logits, attention = model(features)
            prob = slide_probability(logits)
            heat = heatmap_from_coords(coords.cpu(), attention.cpu())
            return {"tumor": prob, "normal": 1 - prob}, heat

        # Path B: tile a small image into a grid, embed, aggregate.
        if image is None:
            return {"tumor": 0.0, "normal": 0.0}, None
        from PIL import Image

        h, w = image.shape[:2]
        th, tw = h // grid, w // grid
        tiles, positions = [], []
        for gy in range(grid):
            for gx in range(grid):
                patch = image[gy * th : (gy + 1) * th, gx * tw : (gx + 1) * tw]
                tiles.append(transform(Image.fromarray(patch)))
                positions.append((gx, gy))
        features = encoder(torch.stack(tiles).to(device))
        logits, attention = model(features)
        prob = slide_probability(logits)

        attn_grid = attention.cpu().numpy().reshape(grid, grid)
        import cv2

        heat = cv2.resize(_colorize(attn_grid), (w, h), interpolation=cv2.INTER_NEAREST)
        overlay = (0.5 * image + 0.5 * heat).astype(np.uint8)
        return {"tumor": prob, "normal": 1 - prob}, overlay

    return predict


def build_interface(predict_fn):
    import gradio as gr

    return gr.Interface(
        fn=predict_fn,
        inputs=[
            gr.File(label="Cached tile features (.pt) — optional"),
            gr.Image(label="Or a small tissue image", type="numpy"),
        ],
        outputs=[
            gr.Label(label="Slide prediction"),
            gr.Image(label="Attention heatmap (regions that drove the call)"),
        ],
        title="pathology — detect cancer in a biopsy slide, and show where",
        description=(
            "Upload a cached feature bag or a small tissue image to see a "
            "slide-level cancer probability and an attention heatmap. Assistive "
            "visualization for a pathologist, not a diagnosis."
        ),
    )


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description="Launch the pathology MIL demo")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default="mil_best.pt")
    parser.add_argument(
        "--tiny-encoder",
        action="store_true",
        help="use the random-init encoder for the image path (no downloads)",
    )
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    with open(args.config) as fh:
        config = yaml.safe_load(fh)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_aggregator(args.weights, config, device)
    encoder = build_encoder(
        backbone_name=None if args.tiny_encoder else config["encoder"]["backbone_name"],
        pretrained=not args.tiny_encoder and config["encoder"]["pretrained"],
        feature_dim=config["encoder"]["feature_dim"],
        device=device,
    )
    transform = build_tile_transform(tile_size=config["encoder"]["tile_size"])
    predict_fn = make_predict_fn(model, encoder, transform, device, config["encoder"]["tile_size"])
    build_interface(predict_fn).launch(share=args.share)


if __name__ == "__main__":
    main()
