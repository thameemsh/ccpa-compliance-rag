"""Compare two conditions on the same split, question by question (no API calls).

Reports, for condition A vs condition B (B is usually the next step on the ladder):
  - retrieval: Recall@5, Hit Rate@5, MRR on answerable questions, with the paired
    difference and a 95% paired-bootstrap confidence interval (10,000 resamples)
  - which questions got better or worse on Recall@5, and which still miss all gold
  - declines (exact decline sentence; see the roadmap note on partial declines):
    unanswerable declined, answerable wrongly declined, per run
  - citation precision proxy: share of cited sections that are gold or check_also
  - mean input tokens per question

Usage:
  python eval/compare_conditions.py c1 c2            # dev split, prompt v3
  python eval/compare_conditions.py c0 c2 --split dev --prompt v3
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_retrieval import QUESTIONS, score_record, split_ids  # noqa: E402

CITE = re.compile(r"\[§ ?([0-9]+(?:\.[0-9]+)*)")


def load_runs(cond: str, split: str, prompt: str) -> dict[int, dict]:
    runs = {}
    for f in sorted((ROOT / "results" / cond).glob(f"{split}_{prompt}_run*.jsonl")):
        n = int(f.stem.rsplit("run", 1)[1])
        runs[n] = {json.loads(l)["qid"]: json.loads(l) for l in open(f, encoding="utf-8") if l.strip()}
    if not runs:
        sys.exit(f"No results for {cond} ({split}, {prompt}) in results/{cond}/")
    return runs


def bootstrap_ci(diffs: list[float], n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--split", default="dev"); ap.add_argument("--prompt", default="v3")
    args = ap.parse_args()

    Q = {r["qid"]: r for r in csv.DictReader(open(QUESTIONS[args.split], encoding="utf-8"))}
    ans = [q for q in Q if Q[q]["answerable"] == "yes"]
    una = [q for q in Q if Q[q]["expected_behavior"] == "decline"]
    R = {c: load_runs(c, args.split, args.prompt) for c in (args.a, args.b)}
    # Retrieval doesn't involve the LLM, so run 1 is enough for retrieval metrics.
    ret = {c: {q: score_record(R[c][1][q]["retrieved"], split_ids(Q[q]["gold_sections"]), 5) for q in ans}
           for c in (args.a, args.b)}

    A, B = args.a.upper(), args.b.upper()
    print(f"\n{A} vs {B} — {args.split}, prompt {args.prompt}, {len(ans)} answerable / {len(una)} unanswerable\n")
    print(f"{'metric':12s} {A:>6s} {B:>6s}   diff   95% CI (paired bootstrap)")
    for key, name in (("recall", "Recall@5"), ("hit", "Hit Rate@5"), ("rr", "MRR")):
        a = [ret[args.a][q][key] for q in ans]; b = [ret[args.b][q][key] for q in ans]
        d = [y - x for x, y in zip(a, b)]; lo, hi = bootstrap_ci(d)
        flag = "  *" if lo > 0 or hi < 0 else ""
        print(f"{name:12s} {sum(a)/len(a):6.3f} {sum(b)/len(b):6.3f} {sum(d)/len(d):+7.3f}  [{lo:+.3f}, {hi:+.3f}]{flag}")
    print("  (* = interval excludes 0)")

    better = [q for q in ans if ret[args.b][q]["recall"] > ret[args.a][q]["recall"]]
    worse = [q for q in ans if ret[args.b][q]["recall"] < ret[args.a][q]["recall"]]
    print(f"\nRecall@5 better in {B}: {len(better)}  {better}")
    print(f"Recall@5 worse in {B}:  {len(worse)}")
    for q in worse:
        print(f"   {q} [{Q[q]['type']}] {A} found {ret[args.a][q]['found']} -> {B} found {ret[args.b][q]['found']}")
    print(f"{B} misses every gold section: {[q for q in ans if ret[args.b][q]['hit'] == 0]}")

    print("\nDeclines (exact decline sentence only):")
    for c in (args.a, args.b):
        for n, run in sorted(R[c].items()):
            tp = sum(run[q]["declined"] for q in una)
            wrong = [q for q in ans if run[q]["declined"]]
            tokens = sum(r["usage"]["input_tokens"] for r in run.values()) / len(run)
            print(f"   {c.upper()} run{n}: unanswerable declined {tp}/{len(una)}, "
                  f"answerable wrongly declined {len(wrong)}/{len(ans)} {wrong}, input tokens/q {tokens:,.0f}")

    print("\nCitations on answerable questions (run 1) pointing to gold or check_also sections:")
    for c in (args.a, args.b):
        total = good = 0
        for q in ans:
            cited = CITE.findall(R[c][1][q]["answer"] or "")
            ok = set(split_ids(Q[q]["gold_sections"])) | {x.split("(")[0] for x in split_ids(Q[q]["check_also"])}
            total += len(cited); good += sum(x in ok for x in cited)
        print(f"   {c.upper()}: {good}/{total} = {good / total:.0%}" if total else f"   {c.upper()}: no citations")

    # Proxy for answer completeness until the LLM judge exists: what share of a question's
    # gold subsections does the answer cite? A citation counts if it is the gold provision
    # or a more specific part of it (e.g. 7022(f)(1) counts for gold 7022(f)).
    print("\nGold-subsection citation recall (answerable, mean over runs; completeness proxy):")
    full = re.compile(r"\[§ ?([0-9.]+(?:\([^\]\s]*?\))*)\]")
    per_q = {}
    for c in (args.a, args.b):
        per_q[c] = {}
        for q in ans:
            gold = split_ids(Q[q]["gold_provisions"])
            vals = []
            for run in R[c].values():
                cited = [x.rstrip(".") for x in full.findall(run[q]["answer"] or "")]
                vals.append(sum(any(x == g or x.startswith(g + "(") for x in cited) for g in gold) / len(gold))
            per_q[c][q] = sum(vals) / len(vals)
    d = [per_q[args.b][q] - per_q[args.a][q] for q in ans]; lo, hi = bootstrap_ci(d)
    ma = sum(per_q[args.a].values()) / len(ans); mb = sum(per_q[args.b].values()) / len(ans)
    print(f"   {A} {ma:.3f}  {B} {mb:.3f}  diff {mb - ma:+.3f}  [{lo:+.3f}, {hi:+.3f}]{'  *' if lo > 0 or hi < 0 else ''}")


if __name__ == "__main__":
    main()
