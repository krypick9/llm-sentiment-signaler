"""Rebuild an answer-key CSV (id,label) from the original Financial PhraseBank file.

The keys are not stored in this repository, so the labelling agent never sees them.
Each `id` in the input CSVs is the line number (counting from 1) in the PhraseBank file:
  - data/dev_input.csv, data/test_input.csv  ->  Sentences_75Agree.txt
  - examples/new_case/input.csv              ->  Sentences_50Agree.txt

Download Financial PhraseBank v1.0 (Malo et al., CC BY-NC-SA 3.0), then e.g.:
    python scripts/make_keys.py --phrasebank FinancialPhraseBank-v1.0/Sentences_75Agree.txt \
        --input data/test_input.csv --out ../keys/test_key.csv
Save keys OUTSIDE the project folder. The script stops if any sentence text does not match.
"""
import argparse
import csv
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phrasebank", required=True, help="e.g. Sentences_75Agree.txt")
    ap.add_argument("--input", required=True, help="CSV with id,sentence")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    with open(a.phrasebank, encoding="latin-1") as f:
        lines = f.read().splitlines()
    with open(a.input, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    out = []
    for r in rows:
        i = int(r["id"])
        sentence, label = lines[i - 1].rsplit("@", 1)
        if " ".join(sentence.split()) != " ".join(r["sentence"].split()):
            raise SystemExit(f"Sentence mismatch at id {i}: wrong PhraseBank file for this input?")
        out.append({"id": i, "label": label.strip()})

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "label"])
        w.writeheader()
        w.writerows(out)
    print(f"Wrote {len(out)} labels to {a.out}")


if __name__ == "__main__":
    main()
