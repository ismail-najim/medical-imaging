# Architecture

A plain map of the code, file by file.

## The idea

Train a segmentation model on one hospital's colonoscopy images and test it on
another hospital's. The model predicts, for every pixel, whether it belongs to a
polyp. Training uses Kvasir-SEG (Norway). The external test uses CVC-ClinicDB
(Spain), which the model never sees during training. The gap between the two
scores is the result we care about.

## Files

### `src/model.py`
A small U-Net written in plain PyTorch. An encoder downsamples the image through
`DoubleConv` blocks, a bottleneck sits at the bottom, and a decoder upsamples
back to full resolution, concatenating the matching encoder features at each
step (the skip connections). The output is a single-channel mask of logits.

Channel width and depth are arguments, so the same class gives you a full-size
training model (`build_unet`) or a tiny model that constructs instantly
(`build_tiny_unet`) for tests. `DiceBCELoss` combines soft-Dice (good under heavy class imbalance)
with binary cross-entropy.

### `src/dataset.py`
Loads image + mask pairs from disk and turns them into tensors. Two paths:
`basic_transform` resizes and normalizes with only OpenCV and numpy, used for
validation and both test sets. `PolypDataset` with `augment=True` uses a strong
albumentations pipeline (flips, shift/scale/rotate, elastic, brightness,
contrast, hue) imported lazily, so albumentations is only needed when you train
with heavy augmentation. `list_pairs` matches frames to masks by filename.

### `src/train.py`
The training loop. AdamW with cosine annealing, Dice+BCE loss, and automatic
mixed precision on GPU. It tracks the best validation Dice and saves those
weights. Weights & Biases logging is optional and guarded by a null logger, so
training runs whether or not the library is installed.

### `src/eval.py`
The metrics (`dice_score`, `iou_score`) and the `evaluate` loop over a data
loader. `cross_dataset_report` runs the evaluation on the in-domain set and the
external set and reports the drop for both metrics. `format_report` prints the
small table. Run as a module to evaluate a checkpoint against both datasets.

### `data/prepare.py`
Downloads Kvasir-SEG, splits it 80/10/10 into train/val/in-domain-test, and
points you at the CVC-ClinicDB download. All of CVC-ClinicDB is kept as the
external test set. Frames are split at the frame level; the leakage caveat is
noted in the code and the model card.

### `app/demo.py`
A Gradio app. Upload a frame, get the predicted polyp region overlaid in
semi-transparent red. Falls back to an untrained model with a warning if no
weights are present, so the interface always launches.

### `tests/test_smoke.py`
CPU-only, no downloads. Builds the tiny U-Net and checks the output shape,
checks the metrics on synthetic masks, checks the loss is finite, and checks the
dataset transform produces correctly shaped, binarized tensors.

## Data flow

```
Kvasir-SEG ── prepare.py ──> train / val / test splits
                                  │
                    train.py ─────┘ ── learns weights ──> unet_best.pt
                                                              │
CVC-ClinicDB (external, untouched) ───────────────────┐      │
                                                       ▼      ▼
                                            eval.py: in-domain vs external ── the drop
```
