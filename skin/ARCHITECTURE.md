# Architecture

A code-level tour of the repository: what each file does, how the pieces connect,
and where to reach in to change things, described against the real source in
`src/`, `data/`, `app/`, `tests/`, and `config.yaml`.

## Mental model

This is a **skin-lesion triage classifier with a skin-tone fairness check**. A
single lesion photo is color-corrected, pushed through a DINOv2 ViT-L encoder
(with a tiny random-init fallback for tests), and splits into **two heads**: a
*malignant-vs-benign* triage head that drives a REFER / ROUTINE / DEFER decision,
and an auxiliary *7-way lesion class* head for interpretability. The model is
trained only on HAM10000 (dermoscopy, light-skin-heavy). The interesting part is
the evaluation: on top of ordinary accuracy/AUROC it measures performance
**stratified by Fitzpatrick skin-tone group** on external, skin-tone-labeled data
(DDI, Fitzpatrick17k), and reports the gap between the best and worst group.
Everything stays assistive — the tool produces a triage flag with a defer path,
never a diagnosis.

Data flow, one line:

```
lesion photo
  → shades-of-gray color constancy → resize/crop → ImageNet normalize
  → DINOv2 ViT-L encoder (linear-probe or LoRA; tiny random-init in tests)
  → { malignant head → prob → REFER / ROUTINE / DEFER }
  ‖ { 7-way class head → nv/mel/bkl/bcc/akiec/vasc/df }
  → eval: accuracy/AUROC + calibration + Fitzpatrick-stratified fairness table
```

## File by file

### `src/dataset.py` — preprocessing + the Dataset

Turns a lesion image file into a normalized tensor plus its labels. Images are
read with Pillow and color-corrected with a pure-numpy step, so those functions
import without the heavy augmentation stack; `albumentations` is imported **lazily**
inside the transform builders, which is what lets the smoke test run without it.

- **`shades_of_gray(img, power=6)`** — Shades-of-Gray color constancy. It estimates
  a global illuminant (the `power`-mean over pixels, then L2-normalized) and
  rebalances the image against it, damping lighting differences that happen to
  correlate with skin tone while preserving the lesion's own color. It deliberately
  targets **illumination, not melanin** — the fairness work needs real skin-tone
  performance to remain measurable, so skin tone is never normalized away.
- **`load_rgb(path)`** — reads a file into a uint8 RGB numpy array via Pillow.
- **`train_tf(sz=224)` / `eval_tf(sz=224)`** — albumentations pipelines. Train adds
  a random resized crop, flips, `RandomRotate90`, mild `ShiftScaleRotate`, a
  deliberately **mild** `HueSaturationValue` (heavy color jitter would destroy the
  lesion-color signal), and a `CoarseDropout` as a cheap hair/occlusion proxy. Eval
  is resize-shorter-side + center-crop. Both end with ImageNet `Normalize` and
  `ToTensorV2`.
- **`LesionDS(Dataset)`** — wraps a manifest (a parquet path or an in-memory
  DataFrame; the tests pass a DataFrame), optionally filters to one `split`, and
  picks `train_tf` vs `eval_tf`. `__getitem__` reads the image, applies color
  constancy and the transform, and returns `(x, y_bin, y7, fst)`. An unknown `dx`
  maps to the sentinel `-100`, which the 7-way loss ignores, so the fairness test
  sets (which have no 7-way labels) still flow through. `DX7` fixes the 7-class
  order and `MALIGNANT_DX = {mel, bcc, akiec}` defines the triage-positive classes.

### `src/model.py` — backbone + two heads

- **`LesionTriage(nn.Module)`** — the model.
  - `__init__` builds a timm backbone headless (`num_classes=0`). The default is
    `vit_large_patch14_dinov2.lvd142m`; a **`backbone_name` / `pretrained`
    override** lets the smoke test build a tiny `vit_tiny_patch16_224` with
    `pretrained=False` — a random-init model that needs no network and no weights.
    For `mode in ("linear_probe", "lora")` it **freezes the backbone**; for
    `"lora"` it then wraps the backbone with PEFT LoRA adapters on the attention
    `qkv` projections, so only the adapters and heads train. `"full"` fine-tunes
    everything. Both heads are `LayerNorm → Dropout → Linear`: `head_bin` emits one
    malignant logit, `head7` emits 7 class logits. A `temperature` buffer (init 1.0)
    is registered for calibration. Head dims read from `self.bb.num_features`, so
    they adapt to whichever backbone loaded (1024 for ViT-L, 192 for ViT-tiny).
  - `forward(x)` runs the backbone once and returns `(malignant_logit [B], class_logits [B,7])`.
  - `predict_proba(x)` is the triage number: the malignant logit, temperature-scaled
    (with `clamp_min(1e-3)` guarding a zero temperature), through a sigmoid.

### `src/train.py` — the training loop

- **`seed_all(s=42)`** seeds `random`, numpy, and torch (including CUDA).
- **`balanced_sampler(ds)`** builds a `WeightedRandomSampler` that oversamples the
  rare malignant class so batches are roughly balanced.
- **`train(cfg, use_wandb=True)`** — the loop. It loads the HAM10000 train/val
  manifests (grouped `split` column from `data/prepare.py`), builds the model in
  `cfg["mode"]`, an AdamW optimizer over **only trainable params**, a cosine
  schedule, and an AMP `GradScaler` (enabled only on CUDA). The loss combines a
  **class-balanced** `BCEWithLogitsLoss` (with a `pos_weight` from the malignant
  prevalence) for triage and a `CrossEntropyLoss(ignore_index=-100)` for the 7-way
  head, weighted by `aux_w`. Weights & Biases is **optional**: every `wandb` call is
  guarded by `use_wandb`, and `wandb` is imported only when it is on. After each
  epoch it validates malignant AUROC and checkpoints improvements to `out/best.pt`.
- **`quick_val_auroc(...)`** — eval-mode pass over the HAM *val* split returning the
  malignant AUROC (the checkpoint-selection signal).
- **`__main__`** parses `--no-wandb`, builds a `cfg` mirroring `config.yaml`, makes
  the output dir, and prints the best AUROC.

### `src/eval.py` — accuracy + calibration + the fairness report

The metric helpers are **pure functions over numpy arrays**, so they run in the
smoke test with no model and no data.

- **`metrics_at_threshold(p, y, thr)`** — AUROC (threshold-free) plus accuracy,
  sensitivity, specificity, PPV, NPV, count, and prevalence at a threshold, from the
  confusion matrix.
- **`threshold_for_sensitivity(p, y, target_sens=0.90)`** — the melanoma-safe
  operating point: the lowest threshold that still clears the target sensitivity
  (you would rather over-refer than miss a malignancy).
- **`ece(p, y, bins=15)`** — expected calibration error, how far confidence drifts
  from observed frequency across probability bins.
- **`fst_group(fst)`** — maps a Fitzpatrick scale value (1-6) to a group label
  `I-II` / `III-IV` / `V-VI` (or `unknown`).
- **`fairness_table(p, y, fst, thr)`** — the centerpiece. It applies the **same
  threshold within each skin-tone group** and returns a per-group metrics table, so
  any accuracy/sensitivity gap on darker skin is visible instead of averaged away.
  Groups below `min_n` are skipped as too noisy. It stashes `auroc_gap` and
  `sensitivity_gap` (best minus worst group) in `df.attrs`.
- **`abstention_curve(...)`** — defers high-entropy cases and reports metrics on the
  retained set versus coverage.
- **`infer(...)`** — batched inference returning malignant probs, labels, and
  Fitzpatrick values, with optional test-time flip averaging.
- **`fit_temperature(...)`** — temperature scaling via LBFGS on the validation
  logits, written into the model's `temperature` buffer.
- **`fairness_report(...)`** — runs `infer` over a test manifest and hands the
  arrays to `fairness_table`.
- **`__main__`** — the full report: HAM in-domain metrics at a melanoma-safe
  threshold + ECE; the **external** drop on DDI / Fitzpatrick17k / PAD-UFES-20; and
  the **Fitzpatrick-stratified** fairness table on DDI with the light-vs-dark AUROC
  and sensitivity gaps.

### `data/prepare.py` — manifests + lesion-grouped split

- **`get_ham()`** shells out to the Kaggle CLI, reads `HAM10000_metadata.csv`, maps
  image ids to file paths, derives `malignant` from the class (`{mel, bcc, akiec}`),
  and emits six harmonized columns (`path, lesion_id, dx, malignant, fitzpatrick,
  dataset`).
- **`get_ddi` / `get_fitz17k` / `get_pad`** — the external test sets, each emitting
  the same six columns. DDI carries the pathology-confirmed `malignant` label and a
  skin-tone bucket; Fitzpatrick17k carries the Fitzpatrick scale and a three-way
  malignancy label; PAD-UFES-20 is the smartphone modality-shift set. These are
  **test only** — never trained on.
- **`lesion_split(df, ...)`** — groups by `lesion_id` (stratified on `malignant`)
  with `StratifiedGroupKFold`, assigns fold 0 → test, fold 1 → val, the rest →
  train. The load-bearing line is the leakage assertion:

  ```python
  assert df.groupby("lesion_id")["split"].nunique().max() == 1, "LEAKAGE: lesion in >1 split"
  ```

- **`__main__`** writes the HAM manifest and the three external manifests and prints
  the split sizes and malignant prevalence.

### `app/demo.py` — the Gradio demo

Upload a lesion photo and a self-reported Fitzpatrick type; get back the malignant
risk, the 7-way class probabilities, a **REFER / ROUTINE / DEFER** flag, and a
standing disclaimer.

- Constants: `THR` (melanoma-safe threshold), `ENT_GATE` (abstention entropy gate),
  and a `DISCLAIMER` string.
- **`triage(img, declared_fst)`** — preprocesses with color constancy, computes the
  malignant probability with test-time flip averaging, computes its binary entropy,
  and picks the flag by a three-way rule where high uncertainty → **DEFER** *before*
  REFER/ROUTINE are considered — and the entropy gate is raised for darker skin, so
  those cases defer more conservatively. It never emits "benign, ignore." It also
  returns the softmax over the 7 lesion classes and a caveat string for darker skin.
- **`build()`** — a `gr.Interface` wiring the inputs and outputs.

### `tests/test_smoke.py` — CPU smoke tests

Proves the pipeline imports and runs on CPU with **no data download and no network**,
using a tiny random-init backbone.

- **`test_color_constancy_preprocessing`** — `shades_of_gray` returns a valid uint8
  image on a synthetic lesion.
- **`test_model_forward_tiny_offline`** — a batch forward through the tiny
  `vit_tiny_patch16_224` gives a malignant logit `(B,)` and class logits `(B,7)`,
  with `predict_proba` in `[0,1]`.
- **`test_metrics_at_threshold`** — the metric helpers and `ece` return sane ranges.
- **`test_fst_group_mapping`** — the Fitzpatrick-to-group mapping is exact.
- **`test_fairness_table_reports_gap`** — a synthetic three-group set produces a
  full per-group table with non-negative AUROC and sensitivity gaps.
- **`test_lesion_split_no_leakage`** — a synthetic frame with several images per
  lesion never lands a `lesion_id` in more than one split.

### `config.yaml` — training hyperparameters

Mirrors the `train.py` `__main__` cfg (`mode`, `lora_r`, `bs`, `lr`, `epochs`,
`aux_w`, plus `seed/data/out`). Note that `train.py`'s `__main__` builds its cfg
inline rather than reading this YAML, so editing the YAML alone does not change a
`python -m src.train` run.

## Extending the code

- **Add a fairness-mitigation ablation.** Fine-tune on a disjoint slice of
  Fitzpatrick17k with group-balanced sampling (or a worst-group-loss objective),
  keep DDI as a pure held-out test, and report the DDI skin-tone gap **before vs
  after**. `fairness_table`'s `auroc_gap` / `sensitivity_gap` are the before/after
  numbers.
- **Add a saliency overlay.** Wrap `LesionTriage` with a Grad-CAM on the last
  attention block and surface the heatmap in `app/demo.py` next to the triage flag.
- **Fuse patient metadata.** PAD-UFES-20 ships age, site, and symptom fields; add a
  small tabular head alongside the image head and a late-fusion combine.
- **Change image size.** The plumbing threads `sz`, but the backbone has a fixed
  input resolution, so a bare size change breaks position embeddings — pick a
  matching timm variant (or enable pos-embed interpolation) and update `sz` and the
  backbone name together.
