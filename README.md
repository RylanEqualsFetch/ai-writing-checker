# AI Writing Checker

Simple AI writing detector without Hugging Face.

## Files

- `train.py`:
  - Ensures `data/` and `models/` exist.
  - If `data/` is empty, tries to download open-source corpora and build `data/training_data.csv`.
  - Trains a lightweight Multinomial Naive Bayes text model.
  - Saves model at `models/ai_text_detector.json`.
- `detect.py`:
  - Loads the saved model.
  - Accepts text via `--text` or stdin paste.
  - Prints human/AI confidence.

## Install

No external dependencies are required.

## Train

```bash
python train.py
```

## Detect

```bash
python detect.py --text "This is a sample paragraph to classify."
```
