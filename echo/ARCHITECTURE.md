# Architecture

A plain map of the code, file by file.

## The idea

From one apical echocardiogram frame, do two things at once: outline the left
ventricle (LV) cavity, and estimate ejection fraction (EF). A single small
encoder feeds both a segmentation decoder and a regression head, so the two
tasks share features and train together. Training and the in-domain test use
CAMUS; an optional EchoNet-Dynamic external set measures how the model travels to
a different vendor's echos.

## Files

### `src/model.py`
The two-headed network in plain PyTorch. An encoder downsamples the frame through
`DoubleConv` blocks to a bottleneck. From the bottleneck, a U-Net-style decoder
upsamples back to full resolution — concatenating the matching encoder features
at each step — to produce the LV mask, and a small MLP (global-average-pool then
two linear layers) produces one EF value, squashed to `[0, 1]`. Channel width,
depth, and the EF hidden size are arguments, so the same class gives a full-size
training model (`build_echonet`) or a tiny model that constructs instantly
(`build_tiny_echonet`) for tests. `EchoLoss` combines soft-Dice + BCE on the mask
with MSE on EF, weighted by `ef_weight`.

### `src/dataset.py`
Loads a frame, its LV mask, and the per-patient EF, and turns them into tensors.
`read_frame` and `read_mask` handle both ordinary images (OpenCV) and CAMUS
MetaImage/NIfTI volumes (SimpleITK, imported lazily), reducing the mask to a
binary LV-cavity map. `basic_transform` resizes, z-scores, and binarizes with
only OpenCV and numpy. `EchoFrameDataset` reads manifest rows; with
`augment=True` it applies a light, dependency-free flip and noise. `load_manifest`
reads the CSV and filters by split and source.

### `src/train.py`
The training loop. AdamW with cosine annealing, the joint Dice+BCE+MSE loss, and
automatic mixed precision on GPU. It evaluates each epoch and keeps the
checkpoint that best trades off LV Dice against EF error. Weights & Biases
logging is optional and guarded by a null logger, so training runs whether or not
the library is installed.

### `src/eval.py`
The metrics and the honest report. `dice_score` for the mask; `ef_metrics`
returns EF MAE/RMSE, a Bland-Altman bias with 95% limits of agreement, and
sensitivity/specificity at the reduced-EF thresholds (EF < 50% and < 40%).
`evaluate` runs both heads over a loader. `format_report` prints the table, and
when an EchoNet-Dynamic external set is present it adds the CAMUS-to-EchoNet
domain-shift row and note. Run as a module to evaluate a checkpoint.

### `data/prepare.py`
Indexes a downloaded CAMUS folder into a manifest CSV. `index_camus` walks the
per-patient folders, reads EF and image quality from the `Info_*.cfg` files, and
lists every ED/ES frame with a matching mask. `assign_splits` uses
`StratifiedGroupKFold` grouped by patient (so no patient straddles a split) and
stratified by EF band and image quality. It points you at EchoNet-Dynamic for the
external test.

### `app/demo.py`
A Gradio app. Upload an apical frame, get the LV cavity drawn as a filled overlay
with its contour, plus the EF estimate and a plain reduced-EF note. Falls back to
an untrained model with a warning if no weights are present, so the interface
always launches.

### `tests/test_smoke.py`
CPU-only, no downloads. Builds the tiny network and checks it returns an EF scalar
in range and a mask at input resolution, checks the joint loss is finite, checks
the Dice and EF metrics on synthetic data (including the reduced-EF flag and a
perfect-prediction case), and checks the preprocessing produces correctly shaped,
binarized tensors.

## Data flow

```
CAMUS ── prepare.py ──> manifest.csv  (patient-grouped train / val / test)
                              │
                train.py ─────┘ ── joint loss ──> echonet_best.pt
                                                        │
EchoNet-Dynamic (external, optional) ─────────┐        │
                                              ▼        ▼
                            eval.py: LV Dice + EF error + threshold agreement
                                      + CAMUS -> EchoNet domain-shift drop
```
