# polyp — outline polyps in colonoscopy images

Trains a small U-Net to mark the polyp region in a colonoscopy frame, pixel by
pixel. It is an assistive aid for a clinician's eye, not a diagnosis.

The interesting part is the honesty test: the model trains on one hospital's
images (Kvasir-SEG, Norway) and is then scored on a different hospital's images
it has never seen (CVC-ClinicDB, Spain). The gap between those two scores is the
headline result.

## What you need

- Python 3.11.
- A GPU for training. The cross-dataset test and the demo run fine on CPU.
- The datasets are open downloads (research use):
  - **Kvasir-SEG** — 1,000 frames with masks, used for training and the
    in-domain test.
  - **CVC-ClinicDB** — 612 frames with masks, used only as the external test.

## Run it, step by step

1. **Install the dependencies.**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the tests.** These are CPU-only and download nothing — a quick check
   that everything is wired up.
   ```bash
   python -m pytest tests/ -q
   ```

3. **Get the data and build the splits.** This downloads Kvasir-SEG, splits it
   80/10/10 into train/val/test, and prints where to drop the CVC-ClinicDB
   frames and masks.
   ```bash
   python -m data.prepare
   ```

4. **Train the U-Net** on Kvasir-SEG. Uses a Dice+BCE loss and mixed precision
   on GPU. The best validation checkpoint is saved to `unet_best.pt`.
   ```bash
   python -m src.train --config config.yaml
   ```

5. **Run the cross-dataset test.** Scores the trained model on the held-out
   Kvasir-SEG split and on all of CVC-ClinicDB, and prints the drop.
   ```bash
   python -m src.eval --config config.yaml --weights unet_best.pt
   ```

6. **Launch the demo.** Upload a frame and see the predicted polyp region
   overlaid in red.
   ```bash
   python -m app.demo --config config.yaml --weights unet_best.pt
   ```

## What you'll see

The evaluation prints a small table: Dice and IoU on the in-domain Kvasir-SEG
test split, the same two metrics on the external CVC-ClinicDB set, and the drop
between them.

Expect the external numbers to be lower. That drop is normal and expected, not a
bug. Different scanner, different hospital, different patients — the model was
never tuned for any of that. Strong photometric augmentation during training
shrinks the gap, and reporting it honestly is the whole point of the project.

## If something doesn't work

- **`pytest` can't import `src`.** Run the commands from the repo root so the
  package is on the path.
- **Training is slow or runs out of memory.** Lower `train.batch_size` or
  `model.base_channels` in `config.yaml`, or reduce `image_size`.
- **`albumentations` not found during training.** The strong-augmentation path
  needs it: `pip install albumentations`. Or set `train.augment: false` in the
  config to train without it.
- **The demo shows noise.** It ran with an untrained model because
  `unet_best.pt` was missing. Train first, then relaunch.
- **CVC-ClinicDB paths are empty at eval time.** It ships as a `.rar` archive;
  extract it and place frames under `data/cvc-clinicdb/images` and masks under
  `data/cvc-clinicdb/masks`.

## Safety

This is an assistive tool for a clinician, not a diagnosis and not a medical
device. It highlights candidate polyp regions to support a trained
endoscopist's review; it does not decide whether a lesion is present or what it
is. Keep a clinician in the loop, and treat low-confidence frames as cases to
review rather than answers.

## Learn more

- `ARCHITECTURE.md` — a file-by-file map of the code.
- `model_card.md` — datasets, metrics, limitations, and intended use.
- `config.yaml` — all the training and evaluation settings in one place.
