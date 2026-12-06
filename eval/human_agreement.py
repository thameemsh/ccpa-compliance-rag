"""Agreement between the human grades and the LLM judge (Step 7.2). No API calls.

Reads the filled-in sheets in eval/human_check/ and key.json, and reports:
  - correctness (correct / partial / incorrect): % agreement, Cohen's kappa, and
    linearly weighted kappa (a partial-vs-correct disagreement counts half)
  - response type (full_answer / partial_decline / decline): % agreement, Cohen's kappa
  - claim support (supported / unsupported): % agreement, Cohen's kappa, and how many of
    the judge's "unsupported" claims the human agrees with
  - a list of every disagreement, to read through

  python eval/human_agreement.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

H = Path(__file__).resolve().parent / "human_check"


def norm(x: str) -> str:
    return x.strip().lower().replace(" ", "_").replace("-", "_")


def main():
    key = json.load(open(H / "key.json", encoding="utf-8"))
    A = {r["item"]: r for r in csv.DictReader(open(H / "answers_to_grade.csv", encoding="utf-8"))}
    S = {r["item"]: r for r in csv.DictReader(open(H / "claims_to_label.csv", encoding="utf-8"))}

    rows = [(k, norm(A[k["item"]]["your_correctness"]), norm(A[k["item"]]["your_response_type"])) for k in key["answers"]]
    rows = [r for r in rows if r[1]]
    if rows:
        h = [r[1] for r in rows]; j = [r[0]["judge_correctness"] for r in rows]
        order = {"incorrect": 0, "partial": 1, "correct": 2}
        print(f"Correctness ({len(rows)} answers): agreement {sum(a == b for a, b in zip(h, j)) / len(h):.0%}, "
              f"kappa {cohen_kappa_score(h, j):.2f}, weighted kappa "
              f"{cohen_kappa_score([order[x] for x in h], [order[x] for x in j], weights='linear'):.2f}")
        rt = [(r[2], r[0]["judge_response_type"]) for r in rows if r[2]]
        if rt:
            print(f"Response type ({len(rt)} answers): agreement {sum(a == b for a, b in rt) / len(rt):.0%}, "
                  f"kappa {cohen_kappa_score([a for a, _ in rt], [b for _, b in rt]):.2f}")
        for k, hc, hr in rows:
            if hc != k["judge_correctness"]:
                print(f"   {k['item']} {k['condition']} {k['qid']}: you {hc}, judge {k['judge_correctness']}")

    cl = [(k, norm(S[k["item"]]["your_label"])) for k in key["claims"]]
    cl = [c for c in cl if c[1]]
    if cl:
        h = [c[1] for c in cl]; j = [c[0]["judge_label"] for c in cl]
        both_un = sum(a == b == "unsupported" for a, b in zip(h, j))
        print(f"\nClaim support ({len(cl)} claims): agreement {sum(a == b for a, b in zip(h, j)) / len(h):.0%}, "
              f"kappa {cohen_kappa_score(h, j):.2f}; you agree with {both_un} of the judge's "
              f"{j.count('unsupported')} 'unsupported' claims; you marked {h.count('unsupported')} unsupported in total")
        for k, hl in cl:
            if hl != k["judge_label"]:
                print(f"   {k['item']} {k['qid']}: you {hl}, judge {k['judge_label']} ({k['judge_type']})")
    if not rows and not cl:
        print("No grades filled in yet.")


if __name__ == "__main__":
    main()
