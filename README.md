# medical-imaging

Five small tools that look at a medical image and point out a possible problem for a clinician to review. They don't diagnose — they flag, and a person decides.

| Folder | What it looks at | What it does | Needs a GPU? |
|---|---|---|---|
| **[skin](skin/)** | A photo of a skin lesion | Flags the likely type, and checks it stays accurate across skin tones | Yes, for training |
| **[polyp](polyp/)** | A colonoscopy image | Outlines a polyp — marks exactly where it is | Yes, for training |
| **[echo](echo/)** | A heart ultrasound (echocardiogram) | Estimates the heart's pumping strength and outlines the left ventricle | Yes, for training |
| **[coronary-calcium](coronary-calcium/)** | A heart CT scan | Scores the calcium in the arteries and gives a risk band | Yes, for training |
| **[pathology](pathology/)** | A digitized biopsy slide | Detects cancer and highlights the suspicious regions | Yes, for training |

Each folder is its own self-contained project with its own README and steps. They don't share code — pick one, open its folder, and follow the steps there.

## First thing to do in any folder
Each tool has a quick self-test that runs on any computer, downloads nothing, and finishes fast. Run it before anything else to confirm your setup:

```bash
cd skin        # or polyp, echo, coronary-calcium, pathology
pip install -r requirements.txt
python -m pytest tests/ -q
```

If that passes, you're ready to follow that folder's README.

## Important
These are for learning and research. They are **assistive tools to help a clinician — not a diagnosis and not a medical device.** Anything real should be checked by a doctor. Each folder's `model_card.md` has the details and the data licenses. The code is MIT-licensed (see `LICENSE`).
