#!/usr/bin/env python3
"""Train a lightweight AI-vs-human text detector without Hugging Face or external ML libs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DATASET_CSV = DATA_DIR / "training_data.csv"
MODEL_PATH = MODELS_DIR / "ai_text_detector.json"

HUMAN_TEXT_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
AI_TEXT_URL = "https://raw.githubusercontent.com/openai/gpt-2-output-dataset/master/data/webtext.valid.jsonl"


def clean_text(text: str) -> str:
    text = text.replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z']+", text.lower())


def chunk_text(text: str, min_words: int = 40, max_words: int = 120) -> List[str]:
    words = text.split()
    chunks: List[str] = []
    i = 0
    while i < len(words):
        size = random.randint(min_words, max_words)
        snippet = " ".join(words[i : i + size]).strip()
        i += size
        if len(snippet.split()) >= min_words:
            chunks.append(snippet)
    return chunks


def read_ai_jsonl(raw: str, limit: int = 3000) -> List[str]:
    rows: List[str] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        text = clean_text(obj.get("text", ""))
        if len(text.split()) >= 30:
            rows.append(text)
        if len(rows) >= limit:
            break
    return rows


def download_url(url: str) -> str:
    with urlopen(url, timeout=30) as response:  # nosec B310 - controlled URLs
        return response.read().decode("utf-8", errors="ignore")


def build_dataset_from_downloads() -> Tuple[List[str], List[int]]:
    print("No local dataset found. Downloading open-source corpora...")
    human_raw = download_url(HUMAN_TEXT_URL)
    ai_raw = download_url(AI_TEXT_URL)

    human_chunks = [clean_text(c) for c in chunk_text(human_raw)]
    ai_rows = read_ai_jsonl(ai_raw)

    sample_size = min(len(human_chunks), len(ai_rows), 2500)
    if sample_size < 100:
        raise RuntimeError("Downloaded data is too small to train.")

    random.shuffle(human_chunks)
    random.shuffle(ai_rows)
    human, ai = human_chunks[:sample_size], ai_rows[:sample_size]
    texts = human + ai
    labels = [0] * len(human) + [1] * len(ai)
    return texts, labels


def fallback_seed_dataset() -> Tuple[List[str], List[int]]:
    human = [
        "I walked to the store after work and realized I had forgotten my wallet in the car.",
        "The meeting ran late because we debated the timeline and agreed on a phased rollout.",
        "My sister sent photos from her trip, and the rainy street market felt most alive.",
        "We planted tomatoes in spring, and by midsummer the vines covered half the garden.",
        "I reread my notes twice before the exam and still mixed up one formula.",
    ]
    ai = [
        "In today's rapidly evolving landscape, organizations must leverage innovative strategies to maximize efficiency.",
        "Artificial intelligence is transforming industries through predictive analytics and scalable automation.",
        "The future of education may combine adaptive platforms with personalized learning pathways.",
        "By integrating cross-functional workflows, teams can unlock sustainable growth and resilience.",
        "This comprehensive overview highlights opportunities, risks, and actionable recommendations.",
    ]
    texts = human * 120 + ai * 120
    labels = [0] * (len(human) * 120) + [1] * (len(ai) * 120)
    return texts, labels


def save_dataset(texts: Iterable[str], labels: Iterable[int], out_file: Path) -> None:
    with out_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        for text, label in zip(texts, labels):
            writer.writerow([text, label])


def load_dataset(csv_file: Path) -> Tuple[List[str], List[int]]:
    texts: List[str] = []
    labels: List[int] = []
    with csv_file.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = clean_text(row.get("text", ""))
            if not t:
                continue
            try:
                y = int(row.get("label", ""))
            except ValueError:
                continue
            texts.append(t)
            labels.append(y)
    return texts, labels


def ensure_dataset(force_download: bool = False) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    has_any_files = any(p.is_file() for p in DATA_DIR.iterdir())
    if DATASET_CSV.exists() and has_any_files and not force_download:
        return DATASET_CSV

    try:
        texts, labels = build_dataset_from_downloads()
        print(f"Downloaded dataset rows: {len(texts)}")
    except (URLError, HTTPError, TimeoutError, RuntimeError) as e:
        print(f"Download failed ({e}). Using fallback dataset.", file=sys.stderr)
        texts, labels = fallback_seed_dataset()

    combined = list(zip(texts, labels))
    random.shuffle(combined)
    texts, labels = zip(*combined)
    save_dataset(texts, labels, DATASET_CSV)
    return DATASET_CSV


def split_data(texts: List[str], labels: List[int], test_ratio: float = 0.2) -> Tuple[List[str], List[str], List[int], List[int]]:
    pairs = list(zip(texts, labels))
    random.shuffle(pairs)
    split_idx = max(1, int(len(pairs) * (1 - test_ratio)))
    train_pairs, test_pairs = pairs[:split_idx], pairs[split_idx:]
    x_train, y_train = [p[0] for p in train_pairs], [p[1] for p in train_pairs]
    x_test, y_test = [p[0] for p in test_pairs], [p[1] for p in test_pairs]
    return x_train, x_test, y_train, y_test


def train_naive_bayes(x_train: List[str], y_train: List[int], alpha: float = 1.0) -> Dict:
    human_counter: Counter = Counter()
    ai_counter: Counter = Counter()
    human_docs = ai_docs = 0

    for text, label in zip(x_train, y_train):
        tokens = tokenize(text)
        if label == 0:
            human_counter.update(tokens)
            human_docs += 1
        else:
            ai_counter.update(tokens)
            ai_docs += 1

    vocab = set(human_counter) | set(ai_counter)
    model = {
        "alpha": alpha,
        "vocab_size": len(vocab),
        "human_counts": dict(human_counter),
        "ai_counts": dict(ai_counter),
        "human_total": sum(human_counter.values()),
        "ai_total": sum(ai_counter.values()),
        "human_prior": human_docs / (human_docs + ai_docs),
        "ai_prior": ai_docs / (human_docs + ai_docs),
    }
    return model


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


def evaluate(x_test: List[str], y_test: List[int], model: Dict) -> float:
    correct = 0
    for text, y in zip(x_test, y_test):
        _, ai_prob = predict_proba(text, model)
        pred = 1 if ai_prob >= 0.5 else 0
        if pred == y:
            correct += 1
    return correct / max(1, len(y_test))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AI writing detector")
    parser.add_argument("--force-download", action="store_true", help="Rebuild dataset from downloads.")
    args = parser.parse_args()

    random.seed(42)
    dataset = ensure_dataset(force_download=args.force_download)
    texts, labels = load_dataset(dataset)
    if len(texts) < 50:
        raise SystemExit("Need at least 50 rows in dataset.")

    x_train, x_test, y_train, y_test = split_data(texts, labels)
    model = train_naive_bayes(x_train, y_train)
    acc = evaluate(x_test, y_test, model)

    with MODEL_PATH.open("w", encoding="utf-8") as f:
        json.dump(model, f)

    print(f"Using dataset: {dataset}")
    print(f"Validation accuracy: {acc:.3f}")
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
