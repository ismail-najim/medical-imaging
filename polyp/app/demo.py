"""Gradio demo: upload an endoscopy frame, get the predicted polyp mask overlaid.

The overlay is a semi-transparent red region on top of the original frame. This
is an assistive visualization to help a clinician's eye, not a diagnosis.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import basic_transform  # noqa: E402
from src.model import build_unet  # noqa: E402


def load_model(weights: str, base_channels: int, depth: int, device: str):
    model = build_unet(base_channels=base_channels, depth=depth).to(device)
    if os.path.exists(weights):
        model.load_state_dict(torch.load(weights, map_location=device))
    else:
        print(f"warning: weights '{weights}' not found; using an untrained model.")
    model.eval()
    return model


def make_segment_fn(model, device: str, size: int, threshold: float = 0.5):
    @torch.no_grad()
    def segment(image: np.ndarray) -> np.ndarray:
        if image is None:
            return None
        h, w = image.shape[:2]
        dummy_mask = np.zeros((h, w), dtype=np.uint8)
        image_t, _ = basic_transform(image, dummy_mask, size)
        logits = model(image_t.unsqueeze(0).to(device))
        prob = logits.sigmoid()[0, 0].cpu().numpy()

        import cv2

        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = (prob > threshold).astype(np.uint8)

        overlay = image.copy()
        red = np.array([255, 0, 0], dtype=np.float32)
        sel = mask == 1
        overlay[sel] = (0.5 * overlay[sel] + 0.5 * red).astype(np.uint8)
        return overlay

    return segment


def build_interface(segment_fn):
    import gradio as gr

    return gr.Interface(
        fn=segment_fn,
        inputs=gr.Image(label="Colonoscopy frame", type="numpy"),
        outputs=gr.Image(label="Predicted polyp mask (overlay)", type="numpy"),
        title="polyp — outline polyps in colonoscopy images",
        description=(
            "Upload an endoscopy frame to see the predicted polyp region. "
            "Assistive visualization only, not a diagnosis."
        ),
    )


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description="Launch the polyp segmentation demo")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default="unet_best.pt")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    with open(args.config) as fh:
        config = yaml.safe_load(fh)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(
        args.weights, config["model"]["base_channels"], config["model"]["depth"], device
    )
    segment_fn = make_segment_fn(model, device, config["image_size"])
    build_interface(segment_fn).launch(share=args.share)


if __name__ == "__main__":
    main()
