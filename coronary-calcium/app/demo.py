"""Gradio demo: upload a heart CT, get a calcium overlay + score + risk band.

Upload a NIfTI volume (``.nii`` / ``.nii.gz``). The model segments calcium on
every axial slice, the deterministic Agatston scorer turns the mask + raw HU into
a total score, and the score maps to a standard risk band. The overlay is drawn
on the slice that carries the most predicted calcium.

This is an assistive pre-score for a clinician to confirm, not a diagnosis. On a
non-gated chest CT the number is a flag for formal gated scoring, not a
substitute for it.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agatston import agatston_score, risk_band  # noqa: E402
from src.dataset import (  # noqa: E402
    DEFAULT_WINDOW_CENTER,
    DEFAULT_WINDOW_WIDTH,
    load_nifti,
    resize_pair,
    window_ct,
)
from src.model import build_unet  # noqa: E402


def load_model(weights: str, base_channels: int, depth: int, device: str):
    model = build_unet(base_channels=base_channels, depth=depth).to(device)
    if os.path.exists(weights):
        model.load_state_dict(torch.load(weights, map_location=device))
    else:
        print(f"warning: weights '{weights}' not found; using an untrained model.")
    model.eval()
    return model


def _predict_mask(model, ct_hu: np.ndarray, device: str, size: int, threshold: float) -> np.ndarray:
    pred = np.zeros_like(ct_hu, dtype=np.uint8)
    for z in range(ct_hu.shape[0]):
        h, w = ct_hu[z].shape
        windowed = window_ct(ct_hu[z], DEFAULT_WINDOW_CENTER, DEFAULT_WINDOW_WIDTH)
        small, _ = resize_pair(windowed, windowed, size)
        tensor = torch.from_numpy(np.ascontiguousarray(small)).unsqueeze(0).unsqueeze(0).float()
        with torch.no_grad():
            prob = model(tensor.to(device)).sigmoid()[0, 0].cpu().numpy()
        ys = np.linspace(0, prob.shape[0] - 1, h).round().astype(int)
        xs = np.linspace(0, prob.shape[1] - 1, w).round().astype(int)
        pred[z] = (prob[np.ix_(ys, xs)] > threshold).astype(np.uint8)
    return pred


def _overlay(ct_slice: np.ndarray, mask_slice: np.ndarray) -> np.ndarray:
    """Draw the calcium mask in red over a windowed grayscale slice."""
    gray = window_ct(ct_slice, DEFAULT_WINDOW_CENTER, DEFAULT_WINDOW_WIDTH)
    rgb = np.stack([gray, gray, gray], axis=-1)
    sel = mask_slice > 0
    rgb[sel] = 0.5 * rgb[sel] + 0.5 * np.array([1.0, 0.0, 0.0], dtype=np.float32)
    return (rgb * 255).astype(np.uint8)


def make_infer_fn(model, device: str, size: int, threshold: float = 0.5):
    def infer(nifti_file):
        if nifti_file is None:
            return None, "Upload a CT volume (.nii or .nii.gz)."
        ct, spacing, thickness = load_nifti(nifti_file.name)
        mask = _predict_mask(model, ct, device, size, threshold)
        score = agatston_score(ct, mask, spacing, thickness)

        per_slice = mask.reshape(mask.shape[0], -1).sum(axis=1)
        z = int(per_slice.argmax()) if per_slice.max() > 0 else ct.shape[0] // 2
        overlay = _overlay(ct[z], mask[z])

        text = (
            f"Agatston calcium score: {score:.0f}\n"
            f"Risk band: {risk_band(score)}\n\n"
            "Assistive pre-score, not a diagnosis. A clinician confirms every "
            "score. On a non-gated chest CT this is a flag for formal gated "
            "calcium scoring, not a replacement for it."
        )
        return overlay, text

    return infer


def build_interface(infer_fn):
    import gradio as gr

    return gr.Interface(
        fn=infer_fn,
        inputs=gr.File(label="Heart CT (.nii / .nii.gz)"),
        outputs=[
            gr.Image(label="Calcium overlay (highest-calcium slice)", type="numpy"),
            gr.Textbox(label="Calcium score and risk band"),
        ],
        title="coronary-calcium — score artery calcium from a heart CT",
        description=(
            "Upload a heart CT to see the predicted coronary calcium, its Agatston "
            "score, and the risk band. Assistive pre-score only, not a diagnosis."
        ),
    )


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description="Launch the calcium scoring demo")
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
    infer_fn = make_infer_fn(model, device, config["image_size"], config["eval"]["threshold"])
    build_interface(infer_fn).launch(share=args.share)


if __name__ == "__main__":
    main()
