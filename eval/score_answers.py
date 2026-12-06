"""Answer-level metrics from the judge's saved judgments (no API calls).

Per condition (dev or test, one run):
  Answerable questions
    correctness score  correct = 1, partial = 0.5, incorrect = 0 (mean)
    % correct          share judged fully correct
    caveat rate        share of answer_with_caveat questions whose answer gives the caveat
  Unanswerable questions
    correct decline    share judged correct (declined or partially declined, asserted nothing)
  Declining (decline or partial decline counts as declining)
    precision / recall / F1 for detecting unanswerable questions; wrong-decline rate on answerable
  Faithfulness (all answers)
    unsupported claims per answer, share of claims supported, RAGTruth type counts

Consecutive conditions are compared with a paired bootstrap (10,000 resamples, 95% CI).

  python eval/score_answers.py                 # dev, run 1, all conditions with judgments
  python eval/score_answers.py --calibrate-nli # how well C5's NLI scores match the judge's labels
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
J = ROOT / "results" / "judgments"
ORDER = ["c0", "c1", "c2", "c3", "c4", "c5", "c6"]
CORR = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def load(cond: str, split: str, prompt: str, run: int) -> dict:
    f = J / f"{cond}_{split}_{prompt}_run{run}.jsonl"
    return {json.loads(l)["qid"]: json.loads(l) for l in open(f, encoding="utf-8")} if f.exists() else {}


def per_question(j: dict) -> dict:
    """Per-question values used for means and paired bootstraps."""
    declined = j["response_type"] in ("decline", "partial_decline")
    unsup = sum(c["label"] == "unsupported" for c in j["claims"])
    return {"answerable": j["answerable"] == "yes", "score": CORR[j["correctness"]],
            "correct": j["correctness"] == "correct", "declined": declined, "unsupported": unsup,
            "n_claims": len(j["claims"]), "caveat_q": j["expected_behavior"] == "answer_with_caveat",
            "caveat": j["caveat_present"]}


def summarise(d: dict) -> dict:
    P = [per_question(j) for j in d.values()]
    A = [p for p in P if p["answerable"]]; U = [p for p in P if not p["answerable"]]
    tp = sum(p["declined"] for p in U); fp = sum(p["declined"] for p in A)
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / len(U) if U else 0.0
    claims = sum(p["n_claims"] for p in P)
    cav = [p for p in A if p["caveat_q"]]
    return {
        "n": len(P), "correctness": sum(p["score"] for p in A) / len(A), "pct_correct": sum(p["correct"] for p in A) / len(A),
        "caveat_rate": (sum(p["caveat"] for p in cav) / len(cav)) if cav else None,
        "unans_correct": sum(p["score"] for p in U) / len(U) if U else None,
        "decline_p": prec, "decline_r": rec, "decline_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "wrong_decline": fp / len(A), "unsup_per_answer": sum(p["unsupported"] for p in P) / len(P),
        "claims_supported": 1 - sum(p["unsupported"] for p in P) / claims if claims else None,
        "types": collections.Counter(c["type"] for j in d.values() for c in j["claims"] if c["label"] == "unsupported"),
    }


def bootstrap(diffs: list[float], n: int = 10_000) -> tuple[float, float]:
    rng = random.Random(0)
    m = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n)]


def compare(a: dict, b: dict, key: str, subset) -> tuple[float, float, float]:
    qs = [q for q in a if q in b and subset(per_question(a[q]))]
    d = [per_question(b[q])[key] - per_question(a[q])[key] for q in qs]
    lo, hi = bootstrap(d)
    return sum(d) / len(d), lo, hi


def calibrate_nli(split: str, prompt: str, run: int, prefix: str = "nli_scores"):
    """Join C4's judged claims with C5's NLI scores and show, per threshold, how many
    removed claims the judge called unsupported (precision) and how many unsupported
    claims get removed (recall)."""
    sys.path.insert(0, str(ROOT / "src"))
    import verify_nli as v
    judged = load("c4", split, prompt, run)
    scores = {json.loads(l)["qid"]: json.loads(l)["units"]
              for l in open(ROOT / "results" / "c5" / f"{prefix}_{split}_{prompt}_run{run}.jsonl", encoding="utf-8")}
    pairs = []
    for qid, j in judged.items():
        ent = {u["text"]: u["entail"] for u in scores.get(qid, []) if u["checked"] and v.is_claim(u["text"])}
        pairs += [(ent[c["text"]], c["label"] == "unsupported") for c in j["claims"] if c["text"] in ent]
    n_un = sum(u for _, u in pairs)
    print(f"\n{prefix.split('_')[0]} calibration on C4 answers ({split}, run {run}): {len(pairs)} claims, "
          f"{n_un} judged unsupported ({n_un / len(pairs):.0%})")
    print(f"{'threshold':>9} {'removed':>8} {'of which unsupported (precision)':>33} {'unsupported removed (recall)':>29}")
    for t in (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        rem = [u for e, u in pairs if e < t]
        p = sum(rem) / len(rem) if rem else float("nan"); r = sum(rem) / n_un if n_un else float("nan")
        print(f"{t:9.2f} {len(rem):8d} {p:33.0%} {r:29.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev"); ap.add_argument("--prompt", default="v3")
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--calibrate-nli", action="store_true")
    ap.add_argument("--checker", default="nli", help="nli or minicheck (which saved scores to calibrate)")
    args = ap.parse_args()
    if args.calibrate_nli:
        calibrate_nli(args.split, args.prompt, args.run, "nli_scores" if args.checker == "nli" else f"{args.checker}_scores"); return

    data = {c: load(c, args.split, args.prompt, args.run) for c in ORDER}
    data = {c: d for c, d in data.items() if d}
    S = {c: summarise(d) for c, d in data.items()}
    fmt = lambda x, pct=False: "—" if x is None else (f"{x:.0%}" if pct else f"{x:.2f}")
    rows = [("Correctness score (answerable)", "correctness", False), ("% fully correct (answerable)", "pct_correct", True),
            ("Caveat given (amount questions)", "caveat_rate", True), ("Unanswerable handled correctly", "unans_correct", True),
            ("Decline precision", "decline_p", True), ("Decline recall", "decline_r", True), ("Decline F1", "decline_f1", False),
            ("Answerable wrongly declined", "wrong_decline", True), ("Unsupported claims per answer", "unsup_per_answer", False),
            ("Claims supported by passages", "claims_supported", True)]
    print(f"\nJudge results — {args.split}, run {args.run} ({next(iter(S.values()))['n']} questions)\n")
    print(f"{'metric':34s}" + "".join(f"{c.upper():>7s}" for c in S))
    for name, key, pct in rows:
        print(f"{name:34s}" + "".join(f"{fmt(S[c][key], pct):>7s}" for c in S))
    print("\nUnsupported claim types:", {c.upper(): dict(S[c]["types"]) for c in S})

    print("\nPaired differences vs the previous condition (95% bootstrap CI; * = excludes 0)")
    conds = list(S)
    pairs = list(zip(conds, conds[1:])) + ([("c0", conds[-1])] if len(conds) > 2 else [])
    for a, b in pairs:
        for name, key, sub in (("correctness (answerable)", "score", lambda p: p["answerable"]),
                               ("unsupported claims / answer", "unsupported", lambda p: True)):
            m, lo, hi = compare(data[a], data[b], key, sub)
            print(f"  {a.upper()}→{b.upper()} {name:28s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''}")


if __name__ == "__main__":
    main()
