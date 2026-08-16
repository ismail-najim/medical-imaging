# skin — spot-check a skin lesion (with a fairness test)

This tool looks at a photo of a skin lesion and gives a *malignant-vs-benign*
risk score plus a **refer / routine / not sure** flag for a clinician to act on.
It is an assistive helper, **not a diagnosis** — and it comes with an honest test
of how evenly it works across different skin tones.

## What you need
- **Python 3.11**
- Quick test and demo: **any computer** (no GPU needed).
- Training: a **GPU** (a free Kaggle/Colab "T4" works).
- A **free Kaggle account** — the training images come from Kaggle. Put your
  Kaggle key at `~/.kaggle/kaggle.json`, and click "accept rules" on the dataset's
  Kaggle page first, or the download is blocked.

## Run it, step by step
1. Install the libraries:
   ```bash
   pip install -r requirements.txt
   ```
2. Confirm it works — downloads nothing, needs no internet, about half a minute:
   ```bash
   python -m pytest tests/ -q
   ```
   You should see **`6 passed`**. This builds a tiny stand-in model and checks the
   preprocessing, the metrics, the fairness report, and the leakage guard.
3. Download and prepare the images (HAM10000 from Kaggle, then a leak-free split):
   ```bash
   python -m data.prepare
   ```
   This also notes the three skin-tone / real-world test sets (DDI, Fitzpatrick17k,
   PAD-UFES-20) used only for the fair evaluation, never for training.
4. Train the model (this is the step that needs the GPU):
   ```bash
   python -m src.train
   ```
   Add `--no-wandb` if you don't want experiment tracking:
   `python -m src.train --no-wandb`.
5. Check how well it did — including the skin-tone fairness report:
   ```bash
   python -m src.eval
   ```
6. Try the demo — upload a photo and see the result:
   ```bash
   python -m app.demo
   ```

## What you'll see
- Training saves the best model to `out/best.pt`.
- `src.eval` prints three things: how well it grades lesions on held-out images;
  how much it drops on *different* cameras and populations (expected — that's the
  honest check, not a bug); and a **table broken down by Fitzpatrick skin tone**,
  with the gap between the best- and worst-served group spelled out.
- The demo shows the risk score, the lesion-type probabilities, and a
  **REFER / ROUTINE / DEFER** flag — it defers when it isn't sure and never tells
  you to ignore a lesion.

## If something doesn't work
- **Run `pytest` first.** It needs no data, no GPU, and no internet (it builds a
  tiny stand-in model). If it passes, any later problem is about Kaggle, the GPU,
  or the downloads — not the code.
- **Kaggle download fails / "403"** → your `~/.kaggle/kaggle.json` is missing, or
  you haven't clicked "accept rules" on the dataset's Kaggle page.
- **Training is slow or runs out of memory** → you're on CPU or a small GPU; lower
  the batch size in `config.yaml`, or switch `mode` to `linear_probe`.

## Safety
This is an **assistive helper for a clinician**, not a diagnosis and not a medical
device. It surfaces a risk score and a triage flag with a *defer* path for
uncertain cases; the clinician decides. It is trained on light-skin-heavy data, so
the evaluation **measures and reports how performance varies by skin tone** — a
missed malignancy on darker skin is exactly the failure this fairness check exists
to catch. The public datasets it uses (HAM10000, DDI, Fitzpatrick17k) are for
**research use, not commercial use**; see `model_card.md`.

## Learn more
- `ARCHITECTURE.md` — a plain, file-by-file explanation of the code.
- `model_card.md` — what it's for, its limits, and the data licenses.
