# Architecture

A plain map of the code, file by file.

## The idea

A heart CT goes in; a coronary calcium score and a risk band come out. The
pipeline has a learned part and a deterministic part, kept deliberately separate:

- **Learned:** a small U-Net predicts, for every pixel of an axial slice, whether
  it is coronary calcium.
- **Deterministic:** the classic Agatston algorithm turns that mask plus the raw
  Hounsfield units into a score. The score is a transparent function of the mask,
  not a learned output, so the clinically meaningful number stays reproducible
  and auditable.

The score buckets into four standard risk bands: 0, 1-99, 100-399, 400+.

## Files

### `src/model.py`
A small U-Net in plain PyTorch. An encoder downsamples a single-channel CT slice
through `DoubleConv` blocks, a bottleneck sits at the bottom, and a decoder
upsamples back to full resolution, concatenating the matching encoder features at
each step (the skip connections). The output is a one-channel mask of logits.
Channel width and depth are arguments, so the same class gives a full-size
training model (`build_unet`) or a tiny model that constructs instantly
(`build_tiny_unet`) for tests. `DiceBCELoss` combines soft-Dice (good under the
heavy class imbalance — calcium is a tiny fraction of the pixels) with binary
cross-entropy.

### `src/agatston.py`
The deterministic scorer, and the heart of the project. `agatston_score` walks
each axial slice, keeps pixels that are both inside the predicted mask and at or
above 130 HU, groups them into connected lesions with `label_components` (a
dependency-free flood fill), rejects sub-threshold-area noise, weights each
lesion by its peak HU (`density_weight`, 1/2/3/4) times its area in mm², sums
across every lesion and slice, and normalizes to the 3 mm slice convention.
`risk_category` and `risk_band` map the total to the standard bands. Everything
here is plain numpy — no learned parameters.

### `src/dataset.py`
Reads CT slices and calcium masks and turns them into tensors. `load_nifti`
(lazy `nibabel`) and `load_dicom_series` (lazy `pydicom`, applying rescale
slope/intercept to get true HU) read real volumes. `window_ct` clips HU to a
calcium-friendly window and scales to [0, 1] for the network input, while the raw
HU are kept separately for scoring. `basic_transform` windows, resizes, and
binarizes one slice. `CalciumSliceDataset` builds a flat index of
`(volume, slice)` positions and can keep calcium-bearing slices only, which
matters because most slices in a calcium set are empty.

### `src/train.py`
The training loop. AdamW with cosine annealing, Dice+BCE loss, and automatic
mixed precision on GPU. Training keeps only calcium-bearing slices; validation
keeps every slice. It tracks the best validation Dice and saves those weights.
Weights & Biases logging is optional and guarded by a null logger, so training
runs whether or not the library is installed.

### `src/eval.py`
Two families of metrics. `dice_score` and `evaluate_dice` measure the mask.
`score_agreement` measures the number that matters: exact risk-band accuracy, a
linearly weighted kappa on the ordinal band, the correlation of the log scores,
and mean absolute score error. `predict_volume_score` runs the model over a whole
volume and returns its predicted Agatston score. Run as a module to score a
checkpoint against the test volumes.

### `data/prepare.py`
Downloads the open coronary-calcium set, reduces the multi-class labels to a
binary calcium mask, computes a reference Agatston score per scan, and writes a
patient-level train/val/test split stratified on risk band with scikit-learn's
`StratifiedGroupKFold`. Also documents where the optional COCA (Stanford) data
slots in.

### `app/demo.py`
A Gradio app. Upload a NIfTI heart CT, get the calcium overlaid in red on the
highest-calcium slice, plus the Agatston score and risk band. Falls back to an
untrained model with a warning if no weights are present, so the interface always
launches.

### `tests/test_smoke.py`
CPU-only, no downloads. Builds the tiny U-Net and checks the output shape, checks
the Agatston score on a synthetic lesion of known area and HU (and that a
sub-threshold lesion scores zero), checks the risk-band boundaries and the
connected-component labeling, checks Dice on synthetic masks, and checks the
slice transform produces correctly shaped, binarized tensors.

## Data flow

```
heart CT (raw HU) ──> window ──> U-Net ──> calcium mask (Dice)
        │                                        │
        └──────────── raw HU ────────────────────┤
                                                  ▼
                        Agatston: per-slice components -> area x density weight
                                                  ▼
                        total score ──> band {0, 1-99, 100-399, 400+}
```
