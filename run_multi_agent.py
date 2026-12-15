"""Multi-agent sentiment signaler: three labeler agents + a judge agent, all in WorkSwarm.

For each sentence:
  1. three labelers (numbers analyst, events analyst, skeptical analyst) each label it
     in their own new WorkSwarm session (prompts/multi/labeler_*.md);
  2. if all three agree, that is the final label (confidence = their average);
  3. if not, a judge agent sees the sentence and all three answers and decides
     (prompts/multi/judge.md).

Output CSV: id,label,confidence,reason (what score.py reads) plus
l_numbers,l_events,l_skeptic,judge_used, so agreement can be analysed.
Raw replies go to <out>_raw.jsonl. Saves after every sentence; rerun to continue.

Needs WorkSwarm running and the jiuwenswarm command (same as run_agent.py).

    python run_multi_agent.py --input data/dev_input.csv --out dev_pred_multi.csv --limit 3
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_agent import ask_agent, parse_reply  # same WorkSwarm call and reply parsing  # noqa: E402

LABELERS = [("numbers", "labeler_numbers.md"), ("events", "labeler_events.md"),
            ("skeptic", "labeler_skeptic.md")]
FIELDS = ["id", "label", "confidence", "reason",
          "l_numbers", "l_events", "l_skeptic", "judge_used"]
VALID = {"positive", "neutral", "negative"}


def call(cmd, prompt, workdir, mode, timeout, retries, log, rid, role):
    """One WorkSwarm request; returns (label, conf, reason) or None."""
    for attempt in range(1 + retries):
        try:
            code, out, err = ask_agent(cmd, prompt, workdir, mode, timeout)
        except Exception as e:  # timeout etc.
            out, err, code = "", str(e), -1
        log.write(json.dumps({"id": rid, "role": role, "attempt": attempt, "exit": code,
                              "stdout": out, "stderr": err[-500:]}) + "\n")
        log.flush()
        if code == 3:
            sys.exit("WorkSwarm isn't reachable (exit code 3). Start it, then rerun.")
        try:
            return parse_reply(out)
        except (ValueError, json.JSONDecodeError):
            continue
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default=os.path.join("prompts", "multi"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--cmd", default="jiuwenswarm")
    ap.add_argument("--mode")
    ap.add_argument("--workdir", default="agent_sandbox")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--retries", type=int, default=1)
    a = ap.parse_args()

    cmd = shutil.which(a.cmd)
    if not cmd:
        sys.exit(f"Can't find the '{a.cmd}' command. Is WorkSwarm installed and on your PATH?")
    tmpl = {role: open(os.path.join(a.prompts, f), encoding="utf-8").read() for role, f in LABELERS}
    judge_tmpl = open(os.path.join(a.prompts, "judge.md"), encoding="utf-8").read()
    os.makedirs(a.workdir, exist_ok=True)
    workdir = os.path.abspath(a.workdir)

    with open(a.input, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    kept = []
    if os.path.exists(a.out):
        with open(a.out, newline="", encoding="utf-8") as f:
            kept = [r for r in csv.DictReader(f) if r.get("label") in VALID]
    done = {r["id"] for r in kept}
    todo = [r for r in rows if r["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(rows)} sentences, {len(done)} already done, doing {len(todo)} now.")

    out = open(a.out, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(out, fieldnames=FIELDS)
    w.writeheader()
    for r in kept:
        w.writerow({k: r.get(k, "") for k in FIELDS})
    out.flush()
    log = open(os.path.splitext(a.out)[0] + "_raw.jsonl", "a", encoding="utf-8")

    n_bad = n_judge = 0
    start = time.time()
    for i, r in enumerate(todo, 1):
        sent = r["sentence"]
        answers = {}
        for role, _ in LABELERS:
            answers[role] = call(cmd, tmpl[role].replace("{{sentence}}", sent), workdir,
                                 a.mode, a.timeout, a.retries, log, r["id"], role)
        got = {k: v for k, v in answers.items() if v}
        row = {"id": r["id"], **{f"l_{k}": (v[0] if v else "FAILED") for k, v in answers.items()}}
        labels = {v[0] for v in got.values()}

        if len(got) == 3 and len(labels) == 1:
            confs = [v[1] for v in got.values() if v[1] != ""]
            row.update(label=labels.pop(), judge_used="no",
                       confidence=round(sum(confs) / len(confs), 3) if confs else "",
                       reason="All three labelers agreed: " + answers["events"][2])
        elif got:
            n_judge += 1
            summary = "\n".join(f"- {k} analyst: {v[0]} (confidence {v[1]}): {v[2]}" for k, v in got.items())
            for k in answers:
                if not answers[k]:
                    summary += f"\n- {k} analyst: no valid answer"
            jp = judge_tmpl.replace("{{sentence}}", sent).replace("{{analysts}}", summary)
            j = call(cmd, jp, workdir, a.mode, a.timeout, a.retries, log, r["id"], "judge")
            if j:
                row.update(label=j[0], confidence=j[1], reason=j[2], judge_used="yes")
            else:
                n_bad += 1
                row.update(label="", confidence="", reason="FAILED: judge gave no valid answer", judge_used="yes")
        else:
            n_bad += 1
            row.update(label="", confidence="", reason="FAILED: no labeler gave a valid answer", judge_used="no")

        w.writerow(row)
        out.flush()
        mins = (time.time() - start) / i * (len(todo) - i) / 60
        tag = "judge" if row["judge_used"] == "yes" else "agree"
        print(f"[{i}/{len(todo)}] id {r['id']}: {row['label'] or 'FAILED'} ({tag})   (about {mins:.0f} min left)")

    out.close()
    log.close()
    print(f"\nDone. Saved to {a.out}. Judge used on {n_judge} of {len(todo)}. Broken: {n_bad} "
          f"(rerun the same command to retry them).")


if __name__ == "__main__":
    main()
