"""Score each model's saved answers: right, unnamed, wrong or failed.

An answer is right when it holds one term of every group of its key (answer_key.json), unless
read_by_hand.json says otherwise; an answer that does not is classed there too. A failed answer is an
error, an empty or cut-off text, or one written by another model than the one asked.
Usage: python score.py [--show]   (in the folder with answers_<model>.jsonl)
"""
import json, statistics, sys, unicodedata
from pathlib import Path
key = json.loads(Path("answer_key.json").read_text())["items"]
hand = json.loads(Path("read_by_hand.json").read_text())["verdicts"] if Path("read_by_hand.json").exists() else {}
plain = lambda s: "".join(c for c in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(c)).lower()
rows_out = []
for f in sorted(Path(".").glob("answers_*.jsonl")):
    model = f.stem[len("answers_"):]
    tally = {"right": 0, "unnamed": 0, "wrong": 0, "failed": 0}; secs = []; unread = []
    for r in map(json.loads, f.read_text().splitlines()):
        text = (r.get("text") or "").strip()
        if "error" in r or r.get("model_used") != model or len(text) < 40:
            tally["failed"] += 1; continue
        secs.append(r["seconds"])
        verdict = hand.get(f"{model}:{r['id']}")
        if verdict:
            tally[verdict[0]] += 1
        elif all(any(term in plain(text) for term in group) for group in key[r["id"]]):
            tally["right"] += 1
        else:
            unread.append(r["id"]); tally["unnamed"] += 1
    rows_out.append((model, tally, statistics.median(secs), max(secs), unread))
print("model | right | unnamed | wrong | failed | seconds, median / longest")
for model, t, med, top, unread in sorted(rows_out, key=lambda r: (-r[1]["right"], r[1]["wrong"])):
    print(f"{model} | {t['right']} | {t['unnamed']} | {t['wrong']} | {t['failed']} | {med} / {top}" + (f"   NOT READ: {unread}" if unread else ""))
