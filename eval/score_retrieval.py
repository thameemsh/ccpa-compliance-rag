"""Section-level retrieval metrics from saved runs (no API calls).

For each answerable question, the retrieved sections are the sections touched by
the top-k chunks (in rank order). Gold sections come from `gold_sections` in the
question file.

Metrics (answerable questions only):
  Hit Rate@k  - 1 if AT LEAST ONE gold section is among the top-k sections, else 0.
                Right when the gold sections are alternatives (any one suffices).
  Recall@k    - fraction of the gold sections found in the top-k
                (e.g. 1 of 2 gold sections -> 0.5). Right when the gold sections
                are complementary (all are needed for a complete answer).
  MRR         - 1 / rank of the first chunk that contains any gold section
                (0 if none in the top-k).

Gold sections are treated as complementary by default (see eval/QUESTION_GUIDE.md),
so Recall@k is the primary metric and Hit Rate@k is reported alongside it. For
single-gold questions the two are identical.

Usage:
  python eval/score_retrieval.py results/c0/dev_v3_run1.jsonl [--k 5]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = {"dev": ROOT / "eval" / "dev_questions.csv", "test": ROOT / "eval" / "test_questions.csv"}


def split_ids(s: str) -> list[str]:
    return [x.strip() for x in s.split(";") if x.strip()]


def score_record(retrieved: list[dict], gold: list[str], k: int) -> dict:
    gold_set = set(gold)
    top = retrieved[:k]
    secs_in_topk = {s for p in top for s in p["sections"]}
    found = gold_set & secs_in_topk
    first = next((i + 1 for i, p in enumerate(top) if gold_set & set(p["sections"])), None)
    return {
        "hit": 1.0 if found else 0.0,
        "recall": len(found) / len(gold_set),
        "rr": 1.0 / first if first else 0.0,
        "n_gold": len(gold_set),
        "found": sorted(found),
        "missed": sorted(gold_set - secs_in_topk),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_file")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    records = [json.loads(l) for l in open(args.run_file, encoding="utf-8") if l.strip()]
    split = records[0]["split"]
    questions = {r["qid"]: r for r in csv.DictReader(open(QUESTIONS[split], encoding="utf-8"))}

    rows = []
    for rec in records:
        q = questions.get(rec["qid"])
        if q is None or q["answerable"] != "yes":
            continue
        s = score_record(rec["retrieved"], split_ids(q["gold_sections"]), args.k)
        rows.append({"qid": rec["qid"], **s})
        print(f"{rec['qid']}  hit {s['hit']:.0f}  recall {s['recall']:.2f}  rr {s['rr']:.2f}  "
              f"found {s['found']}  missed {s['missed']}")

    n = len(rows)
    if not n:
        print("No answerable questions in this run.")
        return
    mean = lambda key: sum(r[key] for r in rows) / n
    multi = [r for r in rows if r["n_gold"] > 1]
    print(f"\n{Path(args.run_file).name}: {n} answerable questions, k={args.k}")
    print(f"  Hit Rate@{args.k}: {mean('hit'):.3f}")
    print(f"  Recall@{args.k}:   {mean('recall'):.3f}   (primary; gold sections treated as complementary)")
    print(f"  MRR:         {mean('rr'):.3f}")
    print(f"  {len(multi)} of {n} questions have more than one gold section (where Hit Rate and Recall differ)")


if __name__ == "__main__":
    main()
