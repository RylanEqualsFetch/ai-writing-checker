#!/usr/bin/env python3
"""Run inference with a trained AI text detector."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "ai_text_detector.json"


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z']+", text.lower())


def predict_proba(text: str, model: Dict) -> Tuple[float, float]:
    tokens = tokenize(text)
    alpha = model["alpha"]
    v = model["vocab_size"]

    human_total = model["human_total"]
    ai_total = model["ai_total"]
    human_counts = model["human_counts"]
    ai_counts = model["ai_counts"]

    log_human = math.log(model["human_prior"] + 1e-12)
    log_ai = math.log(model["ai_prior"] + 1e-12)

    for tok in tokens:
        hc = human_counts.get(tok, 0)
        ac = ai_counts.get(tok, 0)
        log_human += math.log((hc + alpha) / (human_total + alpha * v))
        log_ai += math.log((ac + alpha) / (ai_total + alpha * v))

    m = max(log_human, log_ai)
    exp_h = math.exp(log_human - m)
    exp_a = math.exp(log_ai - m)
    denom = exp_h + exp_a
    return exp_h / denom, exp_a / denom


def get_text_from_stdin() -> str:
    print("Paste text, then press Ctrl+D (Linux/macOS) or Ctrl+Z then Enter (Windows):")
    lines = []
    try:
        while True:
            lines.append(input())
    except EOFError:
        pass
    return "\n".join(lines).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect if text is AI-generated")
    parser.add_argument("--text", type=str, default=None, help="Text to classify")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit("Model not found. Run `python train.py` first.")

    text = args.text.strip() if args.text else get_text_from_stdin()
    if not text:
        raise SystemExit("No input text provided.")

    with MODEL_PATH.open("r", encoding="utf-8") as f:
        model = json.load(f)

    human_prob, ai_prob = predict_proba(text, model)
    label = "AI-generated" if ai_prob >= 0.5 else "Human-written"

    print(f"Prediction: {label}")
    print(f"Confidence (AI): {ai_prob:.2%}")
    print(f"Confidence (Human): {human_prob:.2%}")


if __name__ == "__main__":
    main()
