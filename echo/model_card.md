# Model card — echo EF + LV segmentation

## What it is

A small two-headed network that, from a single apical echocardiogram frame,
segments the left-ventricle (LV) cavity and estimates ejection fraction (EF). A
shared encoder feeds a U-Net-style segmentation decoder and a small EF-regression
head. The default model is trained from scratch (per-frame z-score normalization,
no pretrained encoder required).

## Intended use

An assistive pre-read for a sonographer or cardiologist — a segmentation-grounded
EF estimate with an LV outline that supports, but does not replace, the human
read. It is **not** a diagnosis and **not** a medical device. It does not decide a
patient's EF, whether they have heart failure, or any clinical conclusion. A
qualified clinician confirms every value. Comparable shipped tools in this space
are cleared as clinician-in-the-loop measurement aids, not autonomous diagnostics.

## Training data

- **CAMUS** (500 patients, apical 2- and 4-chamber views, expert LV/myocardium/
  atrium masks at end-diastole and end-systole, per-patient EF and image-quality
  grade). Free academic download (CREATIS/LITIS portal), non-commercial research
  use. Used for training and the in-domain test split.

## Evaluation data

- **CAMUS held-out split** — in-domain test (same source as training),
  patient-grouped so no patient appears in both training and test.
- **EchoNet-Dynamic** (10,030 apical-4-chamber videos with EF and LV tracings,
  Stanford). Access via the Stanford Research Use Agreement, non-commercial.
  Optional external test set; the model never sees it in training.

## Metrics

- **Segmentation:** LV Dice (report end-diastole and end-systole separately —
  the systolic cavity is smaller and harder).
- **EF regression:** mean absolute error, RMSE, and a Bland-Altman bias with 95%
  limits of agreement versus the reference EF. Limits of agreement are the honest
  view: human test-retest EF agreement is roughly +/- 11-13 EF points.
- **Clinical thresholds:** sensitivity and specificity for the reduced-EF flag at
  EF < 50% and the HFrEF guideline cut of EF < 40%. A screening flag is judged on
  these, not on average error.
- **Domain shift:** train on CAMUS, test on EchoNet-Dynamic. The drop is reported,
  not hidden.

## Known limitations

- **Domain shift.** Performance falls on echos from a source unlike the training
  set — a different ultrasound vendor, country, or view mix. The external number
  is the honest estimate of real-world behavior.
- **End-systole is the hard frame.** Most EF error comes from a poor LV mask at
  end-systole, where the cavity is small and fast-moving.
- **Single-frame, single-plane.** This model reads one frame; a full clinical EF
  uses a cardiac cycle and, where two views exist, a biplane Simpson estimate.
  Foreshortened or off-axis apical views bias single-plane volumes.
- **Image quality and rhythm.** EF varies beat to beat and with heart rate and
  arrhythmia, and low-quality clips segment poorly. Treat the CAMUS Poor-quality
  slice as a separate, harder regime.
- **Screening-prevalence trap.** As a low-prevalence flag for reduced EF, most
  positives can be false regardless of sensitivity/specificity. Prefer
  rank-and-review (surface the lowest-EF studies for a human) over an autonomous
  per-study threshold.

## Ethical and safety notes

Use as decision support only, with a clinician in the loop. A wrong EF or a poor
outline can mislead if the tool is trusted blindly. Low-quality or off-axis
studies should be deferred to the reviewing clinician rather than asserted as a
value.

## Licensing

CAMUS (non-commercial academic research) and EchoNet-Dynamic (Stanford Research
Use Agreement, non-commercial) are released for research use; check each
dataset's terms before any downstream or commercial use.
