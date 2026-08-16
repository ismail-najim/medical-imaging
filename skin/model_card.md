# Model card — skin

**One line:** a DINOv2 vision backbone with two heads — a malignant-vs-benign
**triage** signal and a 7-way lesion class — evaluated not only for accuracy but
for how it performs **across Fitzpatrick skin-tone groups**.

## Intended use
- **Assistive triage support** for a clinician or trained user: given a lesion
  photo, output a calibrated malignant-risk probability and a
  **REFER / ROUTINE / DEFER** flag, with the reasoning surfaced.
- It is **not** an autonomous diagnostic device. It never returns
  "benign, do nothing," and it defers ambiguous or low-confidence cases to a
  human.

## Out of scope
Autonomous diagnosis; unsupervised patient-facing use; deployment on populations,
cameras, or skin tones outside the evaluation; any commercial deployment built on
the non-commercial datasets below.

## Data
- **HAM10000** (`kmader/skin-cancer-mnist-ham10000`, Kaggle) — 10,015 dermoscopy
  images, 7 classes. **Train + in-domain test.** License: **CC-BY-NC-SA 4.0**
  (non-commercial, research use).
- **DDI — Diverse Dermatology Images** — 656 pathology-confirmed images,
  Fitzpatrick-matched, includes darker skin (V-VI). **Gold fairness test set.**
  Stanford AIMI research-use (non-commercial); free registration.
- **Fitzpatrick17k** — ~16,577 clinical images with Fitzpatrick I-VI labels.
  **Fairness test set at scale.** License: **CC-BY-NC** (research).
- **PAD-UFES-20** — 2,298 smartphone/clinical images. **Modality-shift test** and
  the one commercial-clean set. License: **CC-BY 4.0**.

All test sets are **external only** — never trained on. Splits on HAM10000 are
grouped by `lesion_id` so no lesion straddles train/val/test.

## Method
- **Backbone:** `vit_large_patch14_dinov2.lvd142m` via timm (Apache-2.0),
  linear-probe or LoRA on the attention `qkv` projections.
- **Heads:** a malignant-triage logit (the operating signal) and an auxiliary
  7-way class logit (interpretability).
- **Loss:** class-balanced `BCEWithLogitsLoss` for triage (malignant lesions are
  rare), cross-entropy for the 7-way head, plus a class-balanced sampler.
- **Calibration + abstention:** temperature scaling on the validation set, then a
  melanoma-safe operating threshold and a defer-when-uncertain rule (with a more
  conservative gate on darker skin).

## Metrics (report your measured values)
- **In-domain:** malignant-vs-benign AUROC / accuracy, plus
  sensitivity / specificity / PPV / NPV at a melanoma-safe (≥90% sensitivity)
  operating point, and calibration error (ECE).
- **Domain shift:** the same metrics on DDI, Fitzpatrick17k, and PAD-UFES-20 —
  expect a real drop from dermoscopy to clinical/smartphone images. That drop,
  reported plainly, is the honest signal.
- **Fairness (the headline):** AUROC and sensitivity **per Fitzpatrick group
  (I-II / III-IV / V-VI)** on DDI and Fitzpatrick17k, and the **gap** between the
  best and worst group. A missed malignancy on darker skin is the harm that
  matters most.

Models trained on light-skin-heavy data typically show their **largest drop on
Fitzpatrick V-VI**. Surfacing that gap honestly — with per-group counts, and wide
confidence intervals where the darker-skin sample is small — is the point of this
tool, not something to hide.

## Limitations & risks
Skin-tone accuracy gap (measured, and to be narrowed, not concealed); domain
shift across cameras and modalities; low PPV at low prevalence (a flood of false
referrals); automation bias (mitigated by the visible reasoning and the explicit
DEFER path); small darker-skin test samples (noisy metrics); lesion-level leakage
(guarded by grouped splits).

## License
This is a research and educational project. The code carries the repository's
shared license. The datasets it builds on are more restrictive: HAM10000, DDI, and
Fitzpatrick17k are **non-commercial / research-only**, so a run using them is
**for research use, not commercial deployment**. PAD-UFES-20 (CC-BY 4.0) is the
one commercial-clean slice. **Not a medical device.**
