# Model card — coronary calcium scoring

## What it is

A pipeline that segments coronary artery calcium on a heart CT and computes an
Agatston calcium score from it. The learned component is a small U-Net that
predicts a binary calcium mask on each axial slice. The score itself is the
classic Agatston calculation — a deterministic function of the mask and the raw
Hounsfield units — and is not learned. The score maps to four standard risk
bands: 0 (none), 1-99 (mild), 100-399 (moderate), 400+ (severe).

## Intended use

An assistive pre-score for a clinician reviewing a heart CT — a transparent,
auditable first pass at the calcium burden. It is **not** a diagnosis and **not**
a medical device. It does not decide a patient's cardiovascular risk or care. A
qualified reader confirms every score. On a non-gated chest CT, the output is a
flag to consider formal gated calcium scoring, not a substitute for it.

## Training data

- **Open coronary-calcium CT set (Zenodo)** — 203 non-gated chest CT volumes with
  expert per-voxel labels. Released under the **MIT license** (commercial use
  permitted). Used for training and the in-domain test split. The multi-class
  labels are reduced to a binary coronary-calcium mask for the primary task.

## Evaluation data

- **Held-out split of the open Zenodo set** — patient-level, stratified on risk
  band.
- **COCA (Stanford AIMI)** — 789 gated cardiac CT volumes with reference Agatston
  scores, released under the **Stanford Research Use Agreement** (non-commercial,
  registration required). Optional. Supports a calibrated gated-score path and a
  cross-protocol check (train on one protocol, test on the other); non-gated
  scans carry cardiac motion and no ECG gating, so calcium is blurrier and the
  gap between the two protocols is the honest real-world signal.

## Metrics

- **Calcium mask Dice.** Overlap of the predicted and expert masks. Dice is
  unforgiving for tiny lesions — a small offset can tank it while barely moving
  the score — so it is a secondary check.
- **Agatston agreement (the headline).** Exact risk-band agreement, a linearly
  weighted Cohen's kappa on the ordinal band (a one-band miss matters less than a
  three-band miss), the correlation of the log scores (the score is heavily
  right-skewed), and mean absolute score error.

No performance numbers are quoted here; they must come from your own run on your
own split.

## Known limitations

- **HU calibration and slice thickness.** The Agatston score assumes calibrated
  Hounsfield units and the historical 3 mm slice convention. Contrast
  enhancement raises HU and breaks the 130 HU assumption entirely; different
  reconstruction kernels, low-dose protocols, and slice thickness shift the
  score. Such scans should be deferred to a human.
- **Non-coronary calcium.** Aortic, valvular, mitral-annular, and sternal calcium
  are the classic over-scoring trap. Restricting scoring to a heart/coronary
  region of interest reduces these false positives.
- **Class imbalance.** Most scans have little or no calcium, so a model can look
  strong on aggregate agreement while failing the rare high-band scans that
  matter most. Report agreement per band, not only overall.
- **Protocol shift.** Performance falls on scans from an unlike protocol or
  scanner (gated vs non-gated especially). The cross-protocol number is the
  honest estimate of real-world behavior.
- **Threshold sensitivity.** A fixed mask threshold may not transfer cleanly
  across datasets.

## Ethical and safety notes

Use as decision support only, with a clinician in the loop. A missed or spurious
lesion can mislead if the tool is trusted blindly. Low-dose, motion-blurred,
contrast-enhanced, or off-protocol scans should be deferred to the reviewing
clinician rather than scored automatically.

## Licensing

The open Zenodo coronary-calcium set is released under the MIT license
(commercial use permitted). COCA is released under the Stanford Research Use
Agreement (non-commercial; registration required) — review its terms before any
downstream or commercial use. Confirm each dataset's current terms at the source
before use.
