# echo — measure the heart's pumping strength from an ultrasound

Estimates ejection fraction (how much blood the left ventricle pumps out with
each beat) and outlines the left ventricle in an echocardiogram frame. It is an
assistive aid for a clinician, not a diagnosis.

Two heads share one small network: a segmentation head that draws the LV cavity,
pixel by pixel, and a regression head that reads off an EF percentage from the
same frame. The evaluation is built to be honest about it — EF is the most
inter-observer-variable number in cardiology, so the report shows error bands and
threshold agreement, not a single figure, and it measures what happens when the
model meets a different vendor's echos.

## What you need

- Python 3.11.
- A GPU for training. The tests and the demo run fine on CPU.
- **CAMUS** — 500 patients, apical 2- and 4-chamber views, with expert LV masks
  and a per-patient EF. A free download once you register an academic account on
  the CAMUS portal (CREATIS/LITIS), non-commercial research use. This is the
  credential-free path for training and the in-domain test.
- **EchoNet-Dynamic** (optional) — 10,030 apical-4-chamber echo videos with EF
  and LV tracings from Stanford. Access is a self-serve Research Use Agreement,
  non-commercial. Used only as an external test set to measure domain shift.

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

3. **Index the data and build the splits.** Register for CAMUS, download and
   extract the patient archive, then point this at it. It writes a manifest and
   makes patient-grouped train/val/test splits (no patient in two splits).
   ```bash
   python -m data.prepare --camus /path/to/CAMUS
   ```

4. **Train the model** on CAMUS. Joint loss (Dice+BCE for the mask, MSE for EF),
   AdamW with cosine annealing, mixed precision on GPU. The best checkpoint is
   saved to `echonet_best.pt`.
   ```bash
   python -m src.train --config config.yaml
   ```

5. **Evaluate honestly.** Prints LV Dice, EF error, Bland-Altman bias and limits
   of agreement, and sensitivity/specificity at the reduced-EF thresholds. If you
   added EchoNet-Dynamic rows, it also reports the CAMUS to EchoNet domain-shift
   drop.
   ```bash
   python -m src.eval --config config.yaml --weights echonet_best.pt
   ```

6. **Launch the demo.** Upload an apical frame and see the LV outline and an EF
   estimate.
   ```bash
   python -m app.demo --config config.yaml --weights echonet_best.pt
   ```

## What you'll see

The evaluation prints a small table: LV Dice, EF mean-absolute-error and RMSE,
and a Bland-Altman bias with 95% limits of agreement, for the CAMUS held-out test
set. Below it, sensitivity and specificity for the reduced-EF flag at EF < 50%
and the HFrEF guideline cut of EF < 40%. If an EchoNet-Dynamic external set is
present, a second row and the domain-shift drop appear.

Read the limits of agreement, not just the average error: human test-retest EF
agreement is roughly +/- 11-13 EF points, which is the honest bar to compare
against. Expect the external numbers to be worse than the in-domain ones — a
different machine, country, and view mix is exactly the kind of shift a real
clinic exposes, and reporting the drop is the point.

## If something doesn't work

- **`pytest` can't import `src`.** Run the commands from the repo root so the
  package is on the path.
- **`data.prepare` finds no frames.** Check that `--camus` points at the folder
  containing `patient0001/`, `patient0002/`, ... and that each has its
  `Info_2CH.cfg` / `Info_4CH.cfg` and `*_gt.mhd` masks.
- **`SimpleITK` not found at prepare or train time.** CAMUS ships MetaImage
  volumes: `pip install SimpleITK`. The tests and plain image files do not need
  it.
- **Training is slow or runs out of memory.** Lower `train.batch_size` or
  `model.base_channels` in `config.yaml`, or reduce `image_size`.
- **The demo shows a noisy outline.** It ran with an untrained model because
  `echonet_best.pt` was missing. Train first, then relaunch.

## Safety

This is an assistive helper for a clinician, not a diagnosis and not a medical
device. It gives a segmentation-grounded EF pre-read to support a sonographer or
cardiologist's review; it does not decide a patient's EF or their diagnosis. EF
varies beat to beat and is sensitive to image quality and view, so treat
low-quality or off-axis studies as cases to review rather than answers, and keep
a clinician confirming every value.

## Learn more

- `ARCHITECTURE.md` — a file-by-file map of the code.
- `model_card.md` — datasets, metrics, limitations, and intended use.
- `config.yaml` — all the training and evaluation settings in one place.
