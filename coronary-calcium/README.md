# coronary-calcium — score artery calcium from a heart CT

Finds calcium in the coronary arteries on a heart CT, turns it into an Agatston
calcium score, and maps that score to a standard risk band. It is an assistive
pre-score for a clinician to confirm, not a diagnosis.

The design keeps the clinically meaningful number honest: only *where the
calcium is* is learned (a small U-Net predicts the mask). The score itself is the
classic Agatston calculation — a transparent, deterministic function of the mask
and the raw CT values — so the number stays reproducible and inspectable.

## What you need

- Python 3.11.
- A GPU for training. The tests and the demo run fine on CPU, with no GPU.
- The open coronary-calcium CT dataset, a free download (details below).

The datasets:

- **Open coronary-calcium CT set (Zenodo)** — 203 non-gated chest CT volumes
  with expert per-voxel labels, released under the **MIT license** (commercial
  use permitted). One-click download, no account or agreement. This is the
  primary dataset.
- **COCA (Stanford AIMI)** — 789 gated cardiac CT volumes with reference
  Agatston scores, released under the **Stanford Research Use Agreement**
  (non-commercial; sign-up required). Optional, for the calibrated gated-score
  path.

## Run it, step by step

1. **Install the dependencies.**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the tests.** CPU-only, no downloads — a quick check that the model, the
   Agatston scorer, and the metrics are wired up correctly.
   ```bash
   python -m pytest tests/ -q
   ```

3. **Get the data and build the splits.** Download the open coronary-calcium set
   from its Zenodo record, then point this script at it. It reduces the labels to
   a binary calcium mask, computes a reference Agatston score per scan, and writes
   a patient-level train/val/test split stratified on risk band.
   ```bash
   python -m data.prepare --url <zenodo-archive-url>
   # or, if you already extracted it into data/raw/ct and data/raw/masks:
   python -m data.prepare --skip-download
   ```

4. **Train the U-Net** on the calcium slices. Dice+BCE loss, AdamW with cosine
   annealing, mixed precision on GPU. The best validation checkpoint is saved to
   `unet_best.pt`.
   ```bash
   python -m src.train --config config.yaml
   ```

5. **Evaluate.** Scores the mask with Dice, then runs the predicted masks through
   the Agatston scorer and reports predicted-vs-true score and risk-band
   agreement on the held-out test volumes.
   ```bash
   python -m src.eval --config config.yaml --weights unet_best.pt
   ```

6. **Launch the demo.** Upload a heart CT and see the calcium overlay, the
   Agatston score, and the risk band.
   ```bash
   python -m app.demo --config config.yaml --weights unet_best.pt
   ```

## What you'll see

The evaluation prints two things:

- **Calcium mask Dice** — how well the predicted mask overlaps the expert mask.
  Dice is unforgiving for tiny lesions, so treat it as a secondary check.
- **Agatston agreement** — the headline. The exact risk-band agreement, a
  linearly weighted kappa on the ordinal band (a one-band miss is penalized less
  than a three-band miss), and the correlation of the log scores.

The score maps to four standard bands: **0 (none)**, **1-99 (mild)**,
**100-399 (moderate)**, and **400+ (severe)**. A higher coronary calcium score
generally reflects a greater burden of coronary artery disease and a higher
long-term cardiovascular risk. That meaning is a general, population-level
association — it is context for a clinician, not a diagnosis for an individual.

## If something doesn't work

- **`pytest` can't import `src`.** Run the commands from the repo root so the
  package is on the path.
- **`nibabel` / `pydicom` not found during data prep or the demo.** They read the
  CT files and are imported lazily. Install them with
  `pip install nibabel pydicom` (both are in `requirements.txt`).
- **Training is slow or runs out of memory.** Lower `train.batch_size` or
  `model.base_channels` in `config.yaml`, or reduce `image_size`.
- **The demo shows noise.** It ran with an untrained model because `unet_best.pt`
  was missing. Train first, then relaunch.
- **The Agatston score looks wrong.** Check the CT is in true Hounsfield units
  (DICOM rescale slope/intercept applied) and that the mask class ids in
  `data/prepare.py` (`CALCIUM_CLASSES`) match your copy of the labels. The score
  depends on the absolute HU scale, so never feed it a normalized volume.

## Safety

This is an assistive tool for a clinician, not a diagnosis and not a medical
device. It produces a calcium pre-score to support a trained reader; it does not
decide a patient's risk or care. Keep a clinician in the loop.

Two limits matter especially. The score assumes calibrated HU and the historical
3 mm slice convention — contrast enhancement, low-dose protocols, motion, and
off-protocol reconstruction all shift it, and those scans should be deferred to a
human. And on a non-gated chest CT, an automated score is a flag to consider
formal gated calcium scoring, not a replacement for it.

## Learn more

- `ARCHITECTURE.md` — a file-by-file map of the code.
- `model_card.md` — datasets, metrics, limitations, and intended use.
- `config.yaml` — all the training and evaluation settings in one place.
