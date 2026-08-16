# Model card — whole-slide cancer triage

## What it is

A slide-level cancer detector for whole-slide images. It uses a frozen pathology
tile encoder to turn each tissue tile into a feature vector, then trains a small
attention multiple-instance-learning (MIL) aggregator that maps the bag of tile
features for a slide to a single tumor-vs-normal prediction — plus per-tile
attention weights that highlight the regions that drove the call. No per-pixel
annotation is used; the only training signal is one weak label per slide.

## Intended use

An assistive triage aid for a pathologist: flag slides that are likely positive
and point to suspicious regions to review first. It is **not** a diagnosis and
**not** a medical device. It does not decide whether cancer is present or grade
it. A qualified pathologist makes every clinical judgement.

## The two-stage design

The tile encoder is **frozen** — never fine-tuned. Its features are cached once,
and only the lightweight aggregator learns. This is why the whole pipeline fits on
a single modest GPU: the expensive backbone runs once, and every modeling
experiment afterward reads small cached vectors.

## Tile encoders

- **H-optimus-0** (`bioptimus/H-optimus-0`, ViT-G/14, 1536-d) — **Apache-2.0**.
  The commercial-clean default: redistributable, modifiable, usable in a product.
  This is the recommended backbone.
- **UNI2-h** (`MahmoodLab/UNI2-h`, ViT-H/14, 1536-d) — a strong encoder released
  under a **research-only** license (no commercial use, no redistribution of
  modified weights). Usable for benchmarking comparisons only; it can never ship
  in a product.

Only H-optimus-0 numbers are "shippable." Reading and honoring that license split
is part of the design.

## Training data

- **CAMELYON16** — 400 breast sentinel-lymph-node whole-slide images (270 train /
  130 test), slide-level tumor/normal labels, released **CC0** with a direct,
  credential-free download and an official train/test split. A slide is positive
  if it contains any metastasis. The pixel lesion annotations are not used for
  training (they are reserved for an optional attention-localization check).

Smaller open alternatives for a quick plumbing check: **PatchCamelyon (PCam)**,
327,680 pre-tiled patches, **CC0**; and **NCT-CRC-HE-100K**, 100k colorectal
patches, **CC-BY**.

## Evaluation

- Slide-level **AUROC** on the held-out test slides is the primary metric,
  reported once. Accuracy at a fixed operating point and a confusion matrix
  accompany it.
- The split unit is the **whole slide** (the patient unit). Tiles from one slide
  are highly correlated, so a slide is kept entirely on one side of the split. A
  leakage guard checks this.

## Known limitations

- **Stain and scanner shift.** Different labs' staining and scanners move the
  feature distribution, so a model tuned on one cohort usually scores lower on
  another. This is expected, not a bug; the honest way to report it is to test on
  a second cohort and show the drop.
- **Micro-metastases.** Tiny tumor regions produce few positive tiles, and the
  attention pooling can wash them out. Slide-level AUROC hides these; report
  sensitivity on the small-lesion subset separately where the metadata allows.
- **Weak labels only.** With a single label per slide, attention highlights are
  explanatory, not certified detections. Present them as regions of interest.
- **Attention is not ground truth.** High-attention tiles are where the model
  looked, which is not proof of tumor. Validate against lesion annotations when
  available.

## Ethical and safety notes

Use as decision support only, with a pathologist in the loop. A missed or spurious
region can mislead if the tool is trusted blindly. Slides near the decision
threshold, or with diffuse attention, are cases to defer to the pathologist rather
than assert an answer for.

## Licensing

CAMELYON16, PCam (CC0) and NCT-CRC-HE-100K (CC-BY) are open. H-optimus-0 is
Apache-2.0 (commercial-clean); UNI2-h is research-only. Check each asset's terms
before any downstream or commercial use. The code in this repository is covered by
the license at the repository root.
