"""Score a labeler's predictions against the human answer key.

Usage (dev set, leaving out the 4 prompt examples):
    python score.py --pred dev_pred.csv --key data/dev_key.csv \
        --exclude data/dev_example_ids.csv --input data/dev_input.csv

Usage (test set, e.g. the agent or FinBERT):
    python score.py --pred test_pred.csv --key data/test_key.csv \
        --input data/test_input.csv --mistakes test_mistakes.csv

The predictions CSV needs columns id,label. confidence and reason are optional
(FinBERT has no reason column, and that's fine).

Bad rows (an id missing from the predictions, or a label that isn't
positive/neutral/negative) are counted as WRONG, and the script reports
how many there were.
"""
import argparse
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

LABELS = ["positive", "neutral", "negative"]
BAD = "BAD"  # stands in for any missing or invalid prediction


def load_and_match(pred_path, key_path, exclude_path=None):
    key = pd.read_csv(key_path)
    pred = pd.read_csv(pred_path)
    notes = []

    missing_cols = {"id", "label"} - set(pred.columns)
    if missing_cols:
        sys.exit(f"Predictions file is missing columns: {sorted(missing_cols)}")

    # Clean ids (drop rows whose id isn't a number)
    pred["id"] = pd.to_numeric(pred["id"], errors="coerce")
    no_id = pred["id"].isna().sum()
    if no_id:
        notes.append(f"{no_id} prediction row(s) had no usable id and were ignored")
    pred = pred.dropna(subset=["id"]).copy()
    pred["id"] = pred["id"].astype(int)

    dup = pred["id"].duplicated().sum()
    if dup:
        notes.append(f"{dup} duplicate id row(s) in predictions; kept the first of each")
        pred = pred.drop_duplicates("id", keep="first")

    if exclude_path:
        ex = set(pd.read_csv(exclude_path)["id"].astype(int))
        before = len(key)
        key = key[~key["id"].isin(ex)]
        pred = pred[~pred["id"].isin(ex)]
        notes.append(f"Left out {before - len(key)} few-shot example sentence(s) from scoring")

    extra = (~pred["id"].isin(key["id"])).sum()
    if extra:
        notes.append(f"WARNING: {extra} prediction row(s) have ids not in the key and were ignored")

    df = key.merge(pred, on="id", how="left", suffixes=("_true", "_pred"))
    df = df.rename(columns={"label_true": "true", "label_pred": "pred_raw"})

    # Normalise labels: trim spaces, lower-case. Anything else is BAD.
    df["pred"] = df["pred_raw"].astype("string").str.strip().str.lower()
    n_missing = df["pred_raw"].isna().sum()
    n_invalid = (~df["pred"].isin(LABELS) & df["pred_raw"].notna()).sum()
    df.loc[~df["pred"].isin(LABELS), "pred"] = BAD
    df["pred"] = df["pred"].astype(str)
    return df, notes, int(n_missing), int(n_invalid)


def score(df):
    y_true, y_pred = df["true"], df["pred"]
    out = {
        "n": len(df),
        # labels=LABELS: average over the 3 real classes only; a BAD
        # prediction counts as a miss for the true class.
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "per_class_f1": dict(zip(LABELS, f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0))),
        "accuracy": accuracy_score(y_true, y_pred),
        "kappa": cohen_kappa_score(y_true, y_pred),
    }
    cols = LABELS + ([BAD] if (y_pred == BAD).any() else [])
    cm = confusion_matrix(y_true, y_pred, labels=LABELS + [BAD])[: len(LABELS)]
    cm = pd.DataFrame(cm, index=LABELS, columns=LABELS + [BAD])[cols]
    out["cm_counts"] = cm
    out["cm_rows"] = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    return out


def report(res, notes, n_missing, n_invalid):
    print("\n=== Scoring report ===")
    for n in notes:
        print(f"- {n}")
    print(f"- Sentences scored: {res['n']}")
    print(f"- Bad rows counted as wrong: {n_missing} missing or empty, {n_invalid} invalid label")
    print()
    print(f"Macro-F1  : {res['macro_f1']:.3f}   (main score; average of the 3 per-label F1s)")
    print(f"Accuracy  : {res['accuracy']:.3f}   (share of sentences labelled the same as the humans)")
    print(f"Cohen's k : {res['kappa']:.3f}   (agreement with humans beyond chance; 1 = perfect, 0 = chance)")
    print("Per-label F1: " + ", ".join(f"{k} {v:.3f}" for k, v in res["per_class_f1"].items()))
    print("\nConfusion matrix, row-normalised (rows = human label, columns = labeler's label):")
    print(res["cm_rows"].round(2).to_string())
    print("\nSame matrix as counts:")
    print(res["cm_counts"].to_string())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True, help="exported predictions CSV (id,label[,confidence,reason])")
    p.add_argument("--key", required=True, help="answer key CSV (id,label)")
    p.add_argument("--exclude", help="CSV of ids to leave out (the few-shot examples)")
    p.add_argument("--input", help="input CSV with sentences, used to fill in mistakes.csv")
    p.add_argument("--mistakes", default="mistakes.csv", help="where to save the wrong rows (default mistakes.csv)")
    a = p.parse_args(argv)

    df, notes, n_missing, n_invalid = load_and_match(a.pred, a.key, a.exclude)
    res = score(df)
    report(res, notes, n_missing, n_invalid)

    wrong = df[df["true"] != df["pred"]].copy()
    if a.input:
        wrong = wrong.merge(pd.read_csv(a.input), on="id", how="left")
    keep = [c for c in ["id", "sentence", "true", "pred_raw", "confidence", "reason"] if c in wrong.columns]
    wrong = wrong[keep].rename(columns={"true": "human_label", "pred_raw": "labeler_label"})
    wrong.to_csv(a.mistakes, index=False)
    print(f"\nSaved {len(wrong)} mistake(s) to {a.mistakes}")
    return res


if __name__ == "__main__":
    main()
