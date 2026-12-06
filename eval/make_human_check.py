"""Make the blind sheets for checking the LLM judge against a human (Step 7.2).

Writes to eval/human_check/:
  answers_to_grade.csv  30 answers (random, spread over C0-C5; 24 answerable, 6 unanswerable).
                        Fill in: your_correctness (correct / partial / incorrect) and
                        your_response_type (full_answer / partial_decline / decline).
  claims_to_label.csv   30 claims from C4's answers: every claim the judge marked unsupported
                        plus random supported ones, shuffled. Each comes with the law text it
                        cites. Fill in: your_label (supported / unsupported).
  key.json              the judge's verdicts and where each item came from. Don't open it until
                        you've finished both sheets.

The judge's verdicts are not in the sheets. Run once; it won't overwrite filled-in sheets.
  python eval/make_human_check.py
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import verify_nli as v  # noqa: E402

OUT = ROOT / "eval" / "human_check"
J = ROOT / "results" / "judgments"
CONDS = ["c0", "c1", "c2", "c3", "c4", "c5"]  # C6's run-1 answers equal C5's
SEED = 453


def main():
    if (OUT / "answers_to_grade.csv").exists():
        sys.exit("eval/human_check/ already has sheets; not overwriting.")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    Q = {r["qid"]: r for r in csv.DictReader(open(ROOT / "eval" / "dev_questions.csv", encoding="utf-8"))}
    ans = {c: {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "results" / c / "dev_v3_run1.jsonl", encoding="utf-8")} for c in CONDS}
    jud = {c: {json.loads(l)["qid"]: json.loads(l) for l in open(J / f"{c}_dev_v3_run1.jsonl", encoding="utf-8")} for c in CONDS}

    # --- 30 answers: 4 answerable + 1 unanswerable per condition, no question repeated
    answerable = [q for q in Q if Q[q]["answerable"] == "yes"]; unanswerable = [q for q in Q if q not in answerable]
    rng.shuffle(answerable); rng.shuffle(unanswerable)
    picks = []
    for i, c in enumerate(CONDS):
        picks += [(c, q) for q in answerable[i * 4:(i + 1) * 4]] + [(c, unanswerable[i])]
    rng.shuffle(picks)
    key = {"answers": [], "claims": []}
    with open(OUT / "answers_to_grade.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "question", "expected_behavior", "reference_answer", "system_answer",
                    "your_correctness", "your_response_type", "notes"])
        for n, (c, q) in enumerate(picks, 1):
            w.writerow([f"A{n:02d}", Q[q]["question"], Q[q]["expected_behavior"], Q[q]["reference_answer"],
                        ans[c][q]["answer"], "", "", ""])
            key["answers"].append({"item": f"A{n:02d}", "condition": c, "qid": q,
                                   "judge_correctness": jud[c][q]["correctness"], "judge_response_type": jud[c][q]["response_type"]})

    # --- 30 claims from C4: all judge-unsupported + random judge-supported
    claims = [(q, cl) for q, j in jud["c4"].items() for cl in j["claims"]]
    unsup = [x for x in claims if x[1]["label"] == "unsupported"]
    sup = [x for x in claims if x[1]["label"] == "supported"]
    chosen = unsup + rng.sample(sup, 30 - len(unsup))
    rng.shuffle(chosen)
    with open(OUT / "claims_to_label.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "question", "claim", "cited_law_text", "your_label", "notes"])
        for n, (q, cl) in enumerate(chosen, 1):
            cited = [x.rstrip(".") for x in v.CITE_FULL.findall(cl["text"])]
            law = "\n\n".join(f"[§ {x}] {t}" for x in dict.fromkeys(cited) if (t := v.provision_premise(x)))
            if not law:  # section-level or uncited claim: show the cited sections' text from C4's passages
                law = "(no subsection cited; check against the cited section in the PDF: " + (", ".join(cited) or "none") + ")"
            w.writerow([f"S{n:02d}", Q[q]["question"], cl["text"], law, "", ""])
            key["claims"].append({"item": f"S{n:02d}", "qid": q, "judge_label": cl["label"], "judge_type": cl["type"]})
    (OUT / "key.json").write_text(json.dumps(key, indent=2))
    print(f"wrote {OUT.relative_to(ROOT)}/answers_to_grade.csv (30), claims_to_label.csv (30), key.json")


if __name__ == "__main__":
    main()
