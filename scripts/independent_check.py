"""Independent check of the headline scores.

score.py uses scikit-learn. This script recomputes the same numbers a second,
separate way: it counts the confusion matrix by hand with the standard csv
module and applies the textbook formulas. It then compares with scikit-learn.
If both agree (difference < 0.0005), the reported scores are confirmed.

Usage:
    python scripts/independent_check.py --pred test_pred.csv --key ../keys/test_key.csv
    python scripts/independent_check.py --pred dev_pred_v2.csv --key ../keys/dev_key.csv --exclude data/dev_example_ids.csv
"""
import argparse
import csv

LABELS = ["positive", "neutral", "negative"]


def read(path, col):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["id"].strip(): (r.get(col) or "").strip().lower() for r in csv.DictReader(f)}


def by_hand(y_true, y_pred):
    # counts[t][p] = how many sentences with human label t got label p ("BAD" = missing/invalid)
    counts = {t: {p: 0 for p in LABELS + ["BAD"]} for t in LABELS}
    for t, p in zip(y_true, y_pred):
        counts[t][p if p in LABELS else "BAD"] += 1
    n = len(y_true)
    correct = sum(counts[l][l] for l in LABELS)
    accuracy = correct / n

    f1 = {}
    for l in LABELS:
        tp = counts[l][l]
        predicted_l = sum(counts[t][l] for t in LABELS)   # column total
        actual_l = sum(counts[l].values())               # row total
        precision = tp / predicted_l if predicted_l else 0.0
        recall = tp / actual_l if actual_l else 0.0
        f1[l] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    macro_f1 = sum(f1.values()) / 3

    # Cohen's kappa = (observed agreement - chance agreement) / (1 - chance agreement)
    cats = LABELS + ["BAD"]
    row = {c: sum(counts[c].values()) if c in LABELS else 0 for c in cats}
    col = {c: sum(counts[t][c] for t in LABELS) for c in cats}
    chance = sum(row[c] * col[c] for c in cats) / (n * n)
    kappa = (accuracy - chance) / (1 - chance)
    return counts, {"macro_f1": macro_f1, "accuracy": accuracy, "kappa": kappa,
                    **{f"f1_{l}": f1[l] for l in LABELS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--exclude")
    a = ap.parse_args()

    key = read(a.key, "label")
    pred = read(a.pred, "label")
    if a.exclude:
        with open(a.exclude, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key.pop(r["id"].strip(), None)
    ids = sorted(key, key=int)
    y_true = [key[i] for i in ids]
    y_pred = [pred.get(i, "") for i in ids]

    counts, mine = by_hand(y_true, y_pred)
    print(f"Sentences: {len(ids)}")
    print("Confusion counts (rows = human, columns = labeler):")
    print("            " + "".join(f"{c:>10}" for c in LABELS + ["BAD"]))
    for t in LABELS:
        print(f"{t:>10}  " + "".join(f"{counts[t][c]:>10}" for c in LABELS + ["BAD"]))

    try:
        from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
        yp = [p if p in LABELS else "BAD" for p in y_pred]
        skl = {"macro_f1": f1_score(y_true, yp, labels=LABELS, average="macro", zero_division=0),
               "accuracy": accuracy_score(y_true, yp),
               "kappa": cohen_kappa_score(y_true, yp)}
        for l, v in zip(LABELS, f1_score(y_true, yp, labels=LABELS, average=None, zero_division=0)):
            skl[f"f1_{l}"] = v
    except ImportError:
        skl = None

    print(f"\n{'metric':<14}{'by hand':>10}{'sklearn':>10}{'diff':>10}")
    ok = True
    for k, v in mine.items():
        if skl:
            d = abs(v - skl[k]); ok &= d < 0.0005
            print(f"{k:<14}{v:>10.4f}{skl[k]:>10.4f}{d:>10.5f}")
        else:
            print(f"{k:<14}{v:>10.4f}")
    if skl:
        print("\nRESULT:", "MATCH - scores confirmed by two separate calculations" if ok else "MISMATCH - investigate")


if __name__ == "__main__":
    main()
