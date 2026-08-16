# Model card — polyp segmentation

## What it is

A binary image segmentation model that outlines colorectal polyps in
colonoscopy frames. For each pixel it predicts polyp or background. The default
model is a small U-Net trained from scratch (ImageNet-style normalization, no
pretrained encoder required).

## Intended use

An assistive aid for a clinician reviewing endoscopy images — a second pair of
eyes that highlights candidate polyp regions. It is **not** a diagnosis and
**not** a medical device. It does not decide whether a lesion is present,
benign, or malignant. A qualified endoscopist makes every clinical judgement.

## Training data

- **Kvasir-SEG** (1,000 frames with expert masks, from Norway). Open dataset for
  research use. Used for training and the in-domain test split.

## Evaluation data

- **Kvasir-SEG held-out split** — in-domain test (same source as training).
- **CVC-ClinicDB** (612 frames with masks, from Spain). Open dataset for
  research use. Used only as an external test set; the model never sees it in
  training.

## Metrics

Dice coefficient and IoU (Jaccard), reported per test set. The primary result is
the **cross-dataset drop**: in-domain Dice minus external Dice. A drop is
expected — the scanner, hospital, and patient population all change between the
two datasets. Reporting it is the point, not a defect to hide.

## Known limitations

- **Domain shift.** Performance falls on data from a source unlike the training
  set. The external number is the honest estimate of real-world behavior.
- **Frame-sequence leakage.** Kvasir-SEG frames can come from the same
  colonoscopy video. The public release ships no sequence or patient IDs, so the
  split is frame-level and may place near-duplicate frames on both sides. This
  can slightly inflate the in-domain score.
- **Hard cases.** Flat and sessile polyps, bright mirror-like reflections,
  bubbles, stool, and motion blur are the common failure modes and the most
  clinically important to get right.
- **Threshold sensitivity.** A fixed 0.5 threshold may not transfer cleanly
  across datasets.

## Ethical and safety notes

Use as decision support only, with a clinician in the loop. A missed or spurious
region can mislead if the tool is trusted blindly. Low-confidence frames should
be deferred to the reviewing clinician rather than asserted as a mask.

## Licensing

Kvasir-SEG and CVC-ClinicDB are released for research use; check each dataset's
terms before any downstream or commercial use. The code in this repository is
covered by the license at the repository root.
