"""Send each sentence to the WorkSwarm agent, one at a time, and save its labels.

Before running: WorkSwarm must be running (jiuwenswarm-start), with the
DeepSeek model set in Configuration.

Try 3 sentences first:
    python run_agent.py --input data/dev_input.csv --out dev_pred.csv --limit 3

Then the whole dev set (it skips ids already done, so you can stop and rerun):
    python run_agent.py --input data/dev_input.csv --out dev_pred.csv

Output: a CSV with columns id,label,confidence,reason (what score.py reads).
Every raw reply is also saved to <out>_raw.jsonl, so you can see what went wrong.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time

LABELS = {"positive", "neutral", "negative"}
FIELDS = ["id", "label", "confidence", "reason"]


def ask_agent(cmd, prompt, workdir, mode, timeout):
    args = [cmd, "chat", "--json", "--cwd", workdir, "--timeout", str(timeout)]
    if mode:
        args += ["--mode", mode]
    args.append(prompt)
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                       timeout=timeout + 30)
    return p.returncode, p.stdout, p.stderr


def parse_reply(stdout):
    """Return (label, confidence, reason) or raise ValueError."""
    try:
        content = json.loads(stdout).get("content", "")
    except (json.JSONDecodeError, AttributeError):
        content = stdout  # fall back to the raw text
    # Find the JSON object in the reply, even if wrapped in ```json fences or extra words
    m = re.search(r"\{[^{}]*\"label\"[^{}]*\}", content, re.S)
    if not m:
        raise ValueError("no JSON with a label in the reply")
    obj = json.loads(m.group(0))
    label = str(obj.get("label", "")).strip().lower()
    if label not in LABELS:
        raise ValueError(f"label not allowed: {label!r}")
    conf = obj.get("confidence", "")
    try:
        conf = float(conf)
    except (TypeError, ValueError):
        conf = ""
    reason = " ".join(str(obj.get("reason", "")).split())
    return label, conf, reason


def already_done(out_path):
    done = set()
    if os.path.exists(out_path):
        with open(out_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("label") in LABELS:
                    done.add(row["id"])
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="dev_input.csv or test_input.csv (id,sentence)")
    ap.add_argument("--out", required=True, help="where to save predictions, e.g. dev_pred.csv")
    ap.add_argument("--prompt", default="prompt.md", help="prompt file with {{sentence}} in it")
    ap.add_argument("--limit", type=int, help="only do this many new sentences (for a quick try)")
    ap.add_argument("--cmd", default="jiuwenswarm", help="the WorkSwarm command (default jiuwenswarm)")
    ap.add_argument("--mode", help="optional WorkSwarm --mode, e.g. agent")
    ap.add_argument("--workdir", default="agent_sandbox",
                    help="empty folder the agent works in, so it can't see the answer keys")
    ap.add_argument("--timeout", type=int, default=120, help="seconds per sentence")
    ap.add_argument("--retries", type=int, default=1, help="extra tries if a reply is broken")
    a = ap.parse_args()

    cmd = shutil.which(a.cmd)
    if not cmd:
        sys.exit(f"Can't find the '{a.cmd}' command. Is WorkSwarm installed and on your PATH?")
    template = open(a.prompt, encoding="utf-8").read()
    if "{{sentence}}" not in template:
        sys.exit("The prompt file has no {{sentence}} placeholder.")
    os.makedirs(a.workdir, exist_ok=True)
    workdir = os.path.abspath(a.workdir)

    with open(a.input, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    done = already_done(a.out)
    todo = [r for r in rows if r["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(rows)} sentences, {len(done)} already done, doing {len(todo)} now.")

    # Rewrite the output keeping only good rows, then append new ones as we go
    kept = []
    if os.path.exists(a.out):
        with open(a.out, newline="", encoding="utf-8") as f:
            kept = [r for r in csv.DictReader(f) if r.get("label") in LABELS]
    out = open(a.out, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(out, fieldnames=FIELDS)
    w.writeheader()
    for r in kept:
        w.writerow({k: r.get(k, "") for k in FIELDS})
    out.flush()
    raw_log = open(os.path.splitext(a.out)[0] + "_raw.jsonl", "a", encoding="utf-8")

    n_bad = 0
    start = time.time()
    for i, r in enumerate(todo, 1):
        prompt = template.replace("{{sentence}}", r["sentence"])
        result, err = None, ""
        for attempt in range(1 + a.retries):
            try:
                code, stdout, stderr = ask_agent(cmd, prompt, workdir, a.mode, a.timeout)
                raw_log.write(json.dumps({"id": r["id"], "attempt": attempt, "exit": code,
                                          "stdout": stdout, "stderr": stderr[-500:]}) + "\n")
                raw_log.flush()
                if code == 3:
                    sys.exit("WorkSwarm isn't reachable (exit code 3). Start it with jiuwenswarm-start, then rerun.")
                result = parse_reply(stdout)
                break
            except (ValueError, json.JSONDecodeError, subprocess.TimeoutExpired) as e:
                err = str(e)
        if result:
            label, conf, reason = result
        else:
            n_bad += 1
            label, conf, reason = "", "", f"FAILED: {err}"
        w.writerow({"id": r["id"], "label": label, "confidence": conf, "reason": reason})
        out.flush()
        mins = (time.time() - start) / i * (len(todo) - i) / 60
        print(f"[{i}/{len(todo)}] id {r['id']}: {label or 'FAILED'}   (about {mins:.0f} min left)")

    out.close()
    raw_log.close()
    print(f"\nDone. Saved to {a.out}. Broken replies: {n_bad} "
          f"(rerun the same command to retry them; score.py counts any left as wrong).")


if __name__ == "__main__":
    main()
