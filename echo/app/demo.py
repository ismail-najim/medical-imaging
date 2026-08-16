"""Gradio demo: upload an echo frame, get an EF estimate and the LV outline.

The LV cavity is drawn as a semi-transparent overlay with its contour on top of
the frame, and the EF estimate is printed as a percentage with a plain reduced-EF
note. This is an assistive read to support a clinician, not a diagnosis.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import basic_transform  # noqa: E402
from src.model import build_echonet  # noqa: E402


def load_model(weights: str, base_channels: int, depth: int, ef_hidden: int, device: str):
    model = build_echonet(base_channels=base_channels, depth=depth, ef_hidden=ef_hidden).to(device)
    if os.path.exists(weights):
        model.load_state_dict(torch.load(weights, map_location=device))
    else:
        print(f"warning: weights '{weights}' not found; using an untrained model.")
    model.eval()
    return model


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        import cv2

        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return image.astype(np.float32)


def make_infer_fn(model, device: str, size: int, threshold: float = 0.5):
    @torch.no_grad()
    def infer(image: np.ndarray):
        if image is None:
            return None, "Upload an apical echo frame to get an EF estimate."
        gray = _to_gray(image)
        h, w = gray.shape[:2]
        dummy_mask = np.zeros((h, w), dtype=np.uint8)
        frame_t, _ = basic_transform(gray, dummy_mask, size)
        mask_logits, ef_out = model(frame_t.unsqueeze(0).to(device))

        import cv2

        prob = mask_logits.sigmoid()[0, 0].cpu().numpy()
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = (prob > threshold).astype(np.uint8)

        # Build an RGB overlay: filled LV region + contour.
        base = image if image.ndim == 3 else cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        overlay = base.astype(np.float32).copy()
        blue = np.array([0, 128, 255], dtype=np.float32)
        overlay[mask == 1] = 0.5 * overlay[mask == 1] + 0.5 * blue
        overlay = overlay.astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 0), 2)

        ef = float(ef_out.item()) * 100.0
        verdict = "reduced (< 50%) — flag for review" if ef < 50 else "within the normal range"
        text = (
            f"Estimated ejection fraction: {ef:.0f}%  ({verdict}).\n\n"
            "Assistive pre-read only. A clinician confirms every value; this is not a "
            "diagnosis or a medical device."
        )
        return overlay, text

    return infer


def build_interface(infer_fn):
    import gradio as gr

    return gr.Interface(
        fn=infer_fn,
        inputs=gr.Image(label="Apical echo frame", type="numpy"),
        outputs=[
            gr.Image(label="LV outline", type="numpy"),
            gr.Textbox(label="EF estimate"),
        ],
        title="echo — estimate ejection fraction and outline the left ventricle",
        description=(
            "Upload an apical echocardiogram frame to see the left-ventricle outline "
            "and an ejection-fraction estimate. Assistive visualization only, not a "
            "diagnosis."
        ),
    )


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description="Launch the echo EF + LV demo")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default="echonet_best.pt")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    with open(args.config) as fh:
        config = yaml.safe_load(fh)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(
        args.weights,
        config["model"]["base_channels"],
        config["model"]["depth"],
        config["model"].get("ef_hidden", 128),
        device,
    )
    infer_fn = make_infer_fn(model, device, config["image_size"])
    build_interface(infer_fn).launch(share=args.share)


if __name__ == "__main__":
    main()
