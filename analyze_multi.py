"""Compare the multi-agent signaler with the single agent on the same sentences.

    python analyze_multi.py --multi dev_pred_multi.csv --single dev_pred_v2.csv --key ../keys/dev_key.csv --exclude data/dev_example_ids.csv
    python analyze_multi.py --multi test_sample300_multi.csv --single test_pred.csv --key ../keys/test_sample300_key.csv

Only sentences in the key (minus --exclude) are used, so the single agent's
full test file can be compared on the 300-sentence sample directly.
Reports: macro-F1 / accuracy / kappa for the single agent, each labeler alone,
a simple majority vote, and the multi-agent result; how often the judge was
needed; accuracy when the three agreed vs when the judge decided; and where
single and multi disagree.
"""
import argparse

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

L = ["positive", "neutral", "negative"]


def scores(y, p):
    p = p.where(p.isin(L), "BAD")
    return {"macro_f1": f1_score(y, p, labels=L, average="macro", zero_division=0),
            "accuracy": accuracy_score(y, p), "kappa": cohen_kappa_score(y, p)}


def majority(row):
    v = [row["l_numbers"], row["l_events"], row["l_skeptic"]]
    for lab in L:
        if v.count(lab) >= 2:
            return lab
    return "neutral"  # three-way split: fall back to neutral


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--multi", required=True)
    ap.add_argument("--single", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--exclude")
    a = ap.parse_args()

    key = pd.read_csv(a.key)
    if a.exclude:
        key = key[~key["id"].isin(pd.read_csv(a.exclude)["id"])]
    m = pd.read_csv(a.multi, dtype={"label": str}).rename(columns={"label": "multi"})
    s = pd.read_csv(a.single, dtype={"label": str})[["id", "label"]].rename(columns={"label": "single"})
    df = key.merge(m, on="id", how="left").merge(s, on="id", how="left").fillna("")
    y = df["label"]
    print(f"Sentences compared: {len(df)}")
    missing = (df["multi"] == "").sum() + (df["single"] == "").sum()
    if missing:
        print(f"WARNING: {missing} missing labels (counted as wrong)")

    df["majority"] = df.apply(majority, axis=1)
    rows = [("Single agent (prompt v2)", df["single"]),
            ("Labeler: numbers", df["l_numbers"]),
            ("Labeler: events", df["l_events"]),
            ("Labeler: skeptic", df["l_skeptic"]),
            ("Majority vote (no judge)", df["majority"]),
            ("Multi-agent (3 + judge)", df["multi"])]
    print(f"\n{'labeler':<28}{'macro-F1':>10}{'accuracy':>10}{'kappa':>8}")
    for name, p in rows:
        sc = scores(y, p.astype(str))
        print(f"{name:<28}{sc['macro_f1']:>10.3f}{sc['accuracy']:>10.3f}{sc['kappa']:>8.3f}")

    agree = df["judge_used"] == "no"
    print(f"\nAll three agreed: {agree.sum()} of {len(df)} ({agree.mean():.0%})")
    if agree.any():
        print(f"  accuracy when they agreed:   {(df.loc[agree, 'multi'] == y[agree]).mean():.3f}")
    if (~agree).any():
        j = ~agree
        print(f"  accuracy when judge decided: {(df.loc[j, 'multi'] == y[j]).mean():.3f}  ({j.sum()} sentences)")
        overruled = (df.loc[j, "multi"] != df.loc[j, "majority"]).sum()
        print(f"  judge went against the 2-of-3 majority: {overruled} times")

    diff = df[df["single"] != df["multi"]]
    fixed = (diff["multi"] == diff["label"]).sum()
    broke = (diff["single"] == diff["label"]).sum()
    print(f"\nSingle and multi disagree on {len(diff)} sentences: multi right {fixed}, single right {broke}, "
          f"both wrong {len(diff) - fixed - broke}")

    print("\nConfusion counts, multi-agent (rows = human, columns = multi):")
    print(pd.crosstab(y, df["multi"]).reindex(index=L, columns=L, fill_value=0).to_string())


if __name__ == "__main__":
    main()
