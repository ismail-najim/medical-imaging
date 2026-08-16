# Architecture

A plain map of the code, file by file.

## The idea: embed once, then train a small aggregator

A whole-slide image is a gigapixel picture — far too large to feed to a network
whole. So the slide is cut into thousands of small tissue tiles, and each tile is
turned into a single feature vector by a pretrained pathology encoder. That
encoder is **frozen**: it is never trained, run once in eval mode, and its outputs
are cached to disk.

Once cached, a slide is just a small `[n_tiles, dim]` tensor with one label. A
lightweight attention aggregator learns to weight the tiles and pool them into a
slide-level prediction. Because the aggregator only ever sees the cached vectors,
it trains in minutes on CPU, and you pay the heavy encoder cost exactly once — no
matter how many aggregator experiments you run afterward.

The attention weights are the interpretable by-product: painting them back over
the slide shows which tiles drove the prediction.

## Files

### `src/encoder.py`
The frozen tile encoder. `build_encoder` wraps a `timm` backbone —
`hf-hub:bioptimus/H-optimus-0` (Apache-2.0, the commercial-clean default) or the
research-only UNI2-h — in a `FrozenEncoder` that stays in eval mode with all
gradients disabled. A `backbone_name`/`pretrained` override selects the model, and
passing `backbone_name=None` builds a tiny random-init `TinyEncoder` so the tests
and a first dry run need no downloads. `build_tile_transform` is the resize +
normalize a real tile goes through (H-optimus-0 statistics).

### `src/mil.py`
The attention multiple-instance-learning aggregator — the only thing that learns.
`AttentionMIL` takes a bag `[n_tiles, dim]`, projects each tile, scores it with a
gated-attention branch (a tanh branch times a sigmoid gate), softmaxes the scores
into weights that sum to one over the tiles, pools the tiles into one slide vector,
and classifies it. It returns the slide logit and the per-tile attention.
`build_mil` is the full model; `build_tiny_mil` is the instant CPU version for
tests.

### `src/dataset.py`
The bag-of-cached-features dataset. `SlideBagDataset` yields one `(features,
label, slide_id)` per slide from the cached `.pt` files; `InMemoryBagDataset` does
the same from tensors in memory (used by the tests). `read_reference` parses the
slide -> label/split table. `slide_level_split` carves a validation set at the
**slide level** so a slide never straddles the split, and `check_no_leakage` is
the explicit guard the tests call.

### `src/train.py`
The training loop for the aggregator. AdamW with cosine annealing and a
cross-entropy loss over one slide bag at a time. Automatic mixed precision is
optional and only engages on GPU. Weights & Biases logging is optional and guarded
by a null logger, so training runs with or without the library. It tracks the best
validation AUROC and saves those weights.

### `src/eval.py`
The metrics and the evaluation loop. `auroc` (scikit-learn with a rank-based
fallback), `accuracy`, and `confusion_counts` at a chosen threshold; `predict_slides`
scores every slide; `evaluate` bundles the metrics; `format_report` prints the
small table. Run as a module to score a checkpoint, with an explicit note that
in-cohort numbers overstate performance on slides from other labs.

### `data/prepare.py`
The one heavy pass. For each whole-slide image it builds a tissue mask
(saturation threshold on a thumbnail), reads the tissue tiles at ~20x, embeds each
with the frozen encoder, and saves `<slide_id>.pt` = `{features, coords}`. Targets
CAMELYON16 (CC0); notes PCam and NCT-CRC-HE-100K as smaller alternatives.
`openslide` and `timm` are imported lazily, and `--tiny-encoder` runs the whole
thing with the random-init encoder and no downloads.

### `app/demo.py`
A Gradio app. Upload a cached feature bag (`.pt`) or a small tissue image; get a
slide-level cancer probability and an attention heatmap. The image path tiles the
picture into a grid on the fly, embeds each tile, and overlays the attention.
Falls back to an untrained aggregator with a warning so the interface always
launches.

### `tests/test_smoke.py`
CPU-only, no downloads. Checks the tiny encoder embeds a tile to a vector and
stays frozen, the aggregator returns a slide logit with attention weights summing
to one, the encoder-to-aggregator pipeline runs end to end, AUROC/accuracy behave
on synthetic scores, and the slide-level split is leakage-free.

## Data flow

```
whole-slide .tif ── prepare.py ──> tissue tiles ── frozen encoder ──> cached
                                                                       features
                                                                       (slide.pt)
                                                                          │
                            train.py (reads cache only) ──> aggregator ──> mil_best.pt
                                                                          │
held-out test slides ─────────────────────────────────────────┐         │
                                                               ▼         ▼
                                        eval.py: slide AUROC + accuracy + heatmap
```
