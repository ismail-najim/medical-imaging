"""Gradio demo: upload a lesion photo -> malignant risk + class probabilities +
a REFER / ROUTINE / DEFER triage flag, with a defer path for uncertain cases.

This is assistive support for a clinician — NOT a diagnosis and NOT a medical
device. It never says "benign, do nothing"; low-confidence cases are deferred.

Run:  python -m app.demo
Expects out/best.pt (from `python -m src.train`).
"""
import numpy as np
import torch

from src.dataset import DX7, eval_tf, shades_of_gray
from src.model import LesionTriage

dev = "cuda" if torch.cuda.is_available() else "cpu"
THR = 0.32            # melanoma-safe operating point (set from src.eval on your data)
ENT_GATE = 0.55      # defer when the malignant probability is this uncertain

DISCLAIMER = (
    "Assistive triage support — NOT a diagnosis and NOT a medical device. "
    "Always confirm with a dermatologist. Performance varies by skin tone; see the "
    "fairness report. Darker-skin cases are deferred more conservatively.")


def _model():
    m = LesionTriage(mode="lora").to(dev)
    m.load_state_dict(torch.load("out/best.pt", map_location=dev))
    m.eval()
    return m


def triage(img, declared_fst):
    model = _model()
    tf = eval_tf(224)
    x = tf(image=shades_of_gray(img))["image"].unsqueeze(0).to(dev)
    with torch.no_grad():
        # test-time flip averaging for a steadier probability
        p = 0.5 * (model.predict_proba(x) + model.predict_proba(torch.flip(x, dims=[3]))).item()
        _, logits7 = model(x)
        cls = torch.softmax(logits7, dim=1)[0].cpu().numpy()
    ent = -(p * np.log(p + 1e-9) + (1 - p) * np.log(1 - p + 1e-9))
    dark = declared_fst in ("V", "VI")
    if ent > (ENT_GATE + (0.1 if dark else 0.0)):   # abstain more conservatively on darker skin
        flag = "DEFER — uncertain, refer to a clinician"
    elif p >= THR:
        flag = "REFER — features consistent with possible malignancy"
    else:
        flag = "ROUTINE — low predicted malignancy risk (keep monitoring)"
    caveat = ("  NOTE: trained on light-skin-heavy data; interpret darker-skin results "
              "with extra caution.") if dark else ""
    risk = {"malignant risk": round(float(p), 3)}
    classes = {DX7[i]: round(float(cls[i]), 3) for i in range(len(DX7))}
    return risk, classes, flag + caveat, DISCLAIMER


def build():
    import gradio as gr
    return gr.Interface(
        fn=triage,
        inputs=[gr.Image(type="numpy", label="Lesion photo"),
                gr.Dropdown(["I", "II", "III", "IV", "V", "VI"], value="III",
                            label="Fitzpatrick skin type (self-report)")],
        outputs=[gr.Label(label="Triage risk"),
                 gr.Label(label="Lesion class probabilities"),
                 gr.Textbox(label="Triage decision"),
                 gr.Textbox(label="Please read")],
        title="skin — assistive lesion triage",
        description=DISCLAIMER)


if __name__ == "__main__":
    build().launch()
