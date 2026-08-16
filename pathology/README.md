# pathology — detect cancer in a biopsy slide, and show where

Takes a digitized biopsy slide (a whole-slide image), predicts how likely it is
to contain cancer, and draws a heatmap over the regions the model found
suspicious. It is an assistive aid for a pathologist's review, not a diagnosis.

The method is the standard one for gigapixel slides: cut the slide into thousands
of small tiles, turn each tile into a feature vector with a frozen pretrained
encoder (cached once), then train a small attention model over the bag of tile
features. The attention weights are what become the heatmap.

## What you need

- Python 3.11.
- A GPU helps for the one heavy step — encoding all the tiles of every slide.
  The tests and the demo run fine on CPU.
- The data is an open download:
  - **CAMELYON16** — 400 breast lymph-node slides (270 train / 130 test) with
    slide-level tumor/normal labels, released CC0, direct download, official
    train/test split.
  - **PatchCamelyon (PCam)** — 327,680 pre-tiled patches, also CC0, a quick
    plumbing check before you touch a full slide. (**NCT-CRC-HE-100K**, CC-BY, is
    another small patch set.)

## Run it, step by step

1. **Install the dependencies.**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the tests.** CPU-only and download nothing — a quick check that
   everything is wired up. You should see `8 passed`.
   ```bash
   python -m pytest tests/ -q
   ```

3. **Tile the slides and cache their features.** For each whole-slide image this
   finds the tissue tiles, embeds them with the frozen encoder, and writes one
   `<slide_id>.pt` feature file per slide. This is the one heavy pass; it runs
   once. Add `--tiny-encoder` to dry-run the whole pipeline with a random-init
   encoder and no downloads.
   ```bash
   python -m data.prepare --slides-dir data/slides --features-dir data/features
   ```

4. **Train the aggregator** on the cached features. It reads one slide bag at a
   time, never an image, so it trains in minutes. Uses AdamW with cosine
   annealing and mixed precision on GPU. The best validation checkpoint is saved
   to `mil_best.pt`.
   ```bash
   python -m src.train --config config.yaml
   ```

5. **Evaluate** on the held-out test slides. Prints slide-level AUROC, accuracy
   at the operating point, and a confusion matrix.
   ```bash
   python -m src.eval --config config.yaml --weights mil_best.pt
   ```

6. **Launch the demo.** Upload a cached feature bag or a small tissue image and
   see the slide probability plus the attention heatmap.
   ```bash
   python -m app.demo --config config.yaml --weights mil_best.pt
   ```

## What you'll see

A slide-level cancer probability and a heatmap that lights up the tiles the model
attended to — the "look here" for a pathologist.

One honest caveat: these numbers are measured on one cohort. A model tuned on one
set of scanners and staining protocols usually scores lower on slides from other
labs. That stain/scanner shift is expected, not a bug. The right way to report it
is to test on a second cohort and show the drop, rather than quote the in-cohort
number as if it will hold everywhere.

## If something doesn't work

- **`pytest` can't import `src`.** Run the commands from the repo root so the
  package is on the path.
- **`timm` or `openslide` not found.** Real tiling and encoding need them:
  `pip install timm openslide-python` (openslide also needs the system library,
  e.g. `apt-get install openslide-tools`). For a run with no downloads, pass
  `--tiny-encoder` to `data.prepare` and the demo.
- **The encoding pass is slow.** It is the one long job — a big backbone over
  thousands of tiles per slide. A GPU cuts it down a lot; the features are cached
  afterward, so you only pay it once.
- **The demo shows a flat heatmap.** It ran with an untrained aggregator because
  `mil_best.pt` was missing. Train first, then relaunch.
- **No slides folder at prepare time.** CAMELYON16 is a direct CC0 download; place
  the `.tif` slides under `data/slides` and its `reference.csv` next to
  `config.yaml`. PCam is a faster pre-tiled alternative for a first check.

## Safety

This is an assistive helper for a pathologist, not a diagnosis and not a medical
device. It highlights regions to review and gives a slide-level probability to
support a trained pathologist; it does not decide whether cancer is present or
grade it. Keep a pathologist in the loop, and treat low-confidence slides as cases
to review rather than answers.

## Learn more

- `ARCHITECTURE.md` — a file-by-file map of the code and the embed-once idea.
- `model_card.md` — datasets, encoders, licenses, metrics, and limitations.
- `config.yaml` — the encoder, aggregator, training, and data settings in one
  place.
