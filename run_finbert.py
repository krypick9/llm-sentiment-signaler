"""Label sentences with FinBERT (ProsusAI/finbert), for comparison with the agent.

One-time install:
    py -m pip install torch transformers

Run on the test set (first run downloads the model, about 440 MB):
    py run_finbert.py --input data/test_input.csv --out finbert_test_pred.csv

Output columns: id,label,confidence,reason  (same as run_agent.py, so score.py
works on it). reason is left empty: FinBERT gives no reasons.
FinBERT outputs a probability for positive, negative and neutral; the highest
one is the label and its probability is the confidence.
"""
import argparse
import csv
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "ProsusAI/finbert"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    with open(a.input, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"{len(rows)} sentences. Loading FinBERT (first time downloads it)...")

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL)
    model.eval()
    # Read label names from the model itself instead of assuming their order
    id2label = {int(i): l.lower() for i, l in model.config.id2label.items()}
    assert set(id2label.values()) == {"positive", "negative", "neutral"}, id2label
    print("Label order in model:", id2label)

    start = time.time()
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "label", "confidence", "reason"])
        w.writeheader()
        for s in range(0, len(rows), a.batch):
            chunk = rows[s : s + a.batch]
            enc = tok([r["sentence"] for r in chunk], padding=True, truncation=True,
                      max_length=512, return_tensors="pt")
            with torch.no_grad():
                probs = torch.softmax(model(**enc).logits, dim=-1)
            conf, idx = probs.max(dim=-1)
            for r, c, i in zip(chunk, conf.tolist(), idx.tolist()):
                w.writerow({"id": r["id"], "label": id2label[i],
                            "confidence": round(c, 4), "reason": ""})
            done = min(s + a.batch, len(rows))
            print(f"[{done}/{len(rows)}]  {time.time() - start:.0f}s")
    print(f"Done. Saved to {a.out}")


if __name__ == "__main__":
    main()
