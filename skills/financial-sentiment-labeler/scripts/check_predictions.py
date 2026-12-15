"""Check that a predictions CSV is complete and well-formed before scoring.

Usage:
    python check_predictions.py --input INPUT.csv --pred predictions.csv

Checks: every input id appears exactly once; no extra ids; label is exactly
positive/neutral/negative; confidence is a number in [0, 1]; reason is not empty.
Prints PASS or FAIL with the rows to fix. Standard library only.
"""
import argparse
import csv
import sys

LABELS = {"positive", "neutral", "negative"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--pred", required=True)
    a = ap.parse_args(argv)

    with open(a.input, newline="", encoding="utf-8") as f:
        in_ids = [r["id"].strip() for r in csv.DictReader(f)]
    with open(a.pred, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing_cols = {"id", "label", "confidence", "reason"} - set(reader.fieldnames or [])
        if missing_cols:
            print(f"FAIL: predictions file is missing columns {sorted(missing_cols)}")
            return 1
        rows = list(reader)

    problems = []
    seen = {}
    for n, r in enumerate(rows, start=2):  # line 1 is the header
        rid = (r["id"] or "").strip()
        seen[rid] = seen.get(rid, 0) + 1
        if (r["label"] or "").strip() not in LABELS:
            problems.append(f"line {n} (id {rid}): label {r['label']!r} is not positive/neutral/negative")
        try:
            c = float(r["confidence"])
            if not 0 <= c <= 1:
                problems.append(f"line {n} (id {rid}): confidence {c} is outside 0-1")
        except (TypeError, ValueError):
            problems.append(f"line {n} (id {rid}): confidence {r['confidence']!r} is not a number")
        if not (r["reason"] or "").strip():
            problems.append(f"line {n} (id {rid}): reason is empty")

    for rid in in_ids:
        if seen.get(rid, 0) == 0:
            problems.append(f"id {rid}: missing from predictions")
        elif seen[rid] > 1:
            problems.append(f"id {rid}: appears {seen[rid]} times")
    extra = set(seen) - set(in_ids)
    for rid in sorted(extra):
        problems.append(f"id {rid}: not in the input file")

    print(f"Input rows: {len(in_ids)}   Prediction rows: {len(rows)}")
    if problems:
        print(f"FAIL: {len(problems)} problem(s)")
        for p in problems:
            print("  - " + p)
        return 1
    print("PASS: every input id has exactly one valid prediction")
    return 0


if __name__ == "__main__":
    sys.exit(main())
