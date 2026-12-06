"""C6: decide when to decline, using retrieval and verification signals (no LLM calls).

C6 = C5's answer, except that the answer becomes the decline sentence when the classifier
predicts the documents don't answer the question. (C6 only adds declines; it never turns
a C5 decline back into an answer.)

Features per question (design log Section 11):
  rerank_top1, rerank_gap (top1 - top2), rerank_mean5   cross-encoder scores (C3)
  bm25_top1, dense_top1                                 first-stage search scores (C1 chunks)
  nli_pass_frac, nli_mean                               share of claims passing NLI, mean entailment (C5)
  llm_not_addressed                                     C4 answer is the decline sentence or opens by
                                                        saying the text doesn't cover it
  term_overlap                                          share of the question's key terms found in the
                                                        C4 passages

Model: L2 logistic regression on standardised features. Label = unanswerable (1) / answerable (0).
On dev, every prediction is made by a model that never saw that question (leave-one-out);
the regularisation strength C is chosen inside each training fold (5-fold CV). The final model,
trained on all dev questions, is saved for the test run.

Usage:
  python src/decline_classifier.py            # dev: out-of-fold predictions -> results/c6/, model -> results/c6/classifier.json
  python src/decline_classifier.py --split test  # test: apply the saved classifier.json unchanged (no refitting)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate as g  # noqa: E402
import indexing  # noqa: E402
import verify_nli as v  # noqa: E402

FEATURES = ["rerank_top1", "rerank_gap", "rerank_mean5", "bm25_top1", "dense_top1",
            "nli_pass_frac", "nli_mean", "llm_not_addressed", "term_overlap"]
C_GRID = [0.01, 0.1, 1.0, 10.0]
DECISION_THRESHOLD = 0.5  # P(unanswerable) above this -> decline
OPENS_WITH_NOT_COVERED = re.compile(
    r"^(the )?(provided )?(ccpa )?(text|passages?) (does|do) not|^not addressed", re.I)


def retrieval_features(question: str) -> dict:
    rer = g.reranked_candidates(question)
    s = [c["rerank_score"] for c in rer]
    idx = g._index("c1")
    dense = indexing.search_dense(idx, g._embedder(), question, 1)
    bm25 = indexing.search_bm25(idx, question, 1)
    passages = g.retrieve_c4(question)
    q_terms = set(indexing.bm25_tokenize(question))
    p_terms = set(indexing.bm25_tokenize(" ".join(p["text"] for p in passages)))
    return {
        "rerank_top1": s[0], "rerank_gap": s[0] - s[1], "rerank_mean5": float(np.mean(s[:5])),
        "bm25_top1": bm25[0][1] if bm25 else 0.0, "dense_top1": dense[0][1],
        "term_overlap": len(q_terms & p_terms) / len(q_terms) if q_terms else 0.0,
    }


def answer_features(c4: dict, nli_units: list[dict], threshold: float) -> dict:
    claims = [u for u in nli_units if u["checked"] and v.is_claim(u["text"])]
    ans = (c4["answer"] or "").strip()
    return {
        "nli_pass_frac": float(np.mean([u["entail"] >= threshold for u in claims])) if claims else 0.0,
        "nli_mean": float(np.mean([u["entail"] for u in claims])) if claims else 0.0,
        "llm_not_addressed": float(c4["declined"] or bool(OPENS_WITH_NOT_COVERED.search(ans))),
    }


def fit(X: np.ndarray, y: np.ndarray, C: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(X, y)


def choose_C(X: np.ndarray, y: np.ndarray) -> float:
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    k = min(5, int(min(np.bincount(y))))
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    scores = {C: cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)),
                                 X, y, cv=cv, scoring="f1").mean() for C in C_GRID}
    return max(scores, key=lambda c: (scores[c], -c))  # ties -> stronger regularisation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev"); ap.add_argument("--prompt", default=g.PROMPT_VERSION)
    args = ap.parse_args()
    Q = list(csv.DictReader(open(g.QUESTION_FILES[args.split], encoding="utf-8")))
    out_dir = ROOT / "results" / "c6"; out_dir.mkdir(parents=True, exist_ok=True)
    retr = {q["qid"]: retrieval_features(q["question"]) for q in Q}
    if args.split != "dev":
        apply_saved(args, Q, retr, out_dir); return
    y = np.array([int(q["answerable"] == "no") for q in Q])

    summary = {}
    for c5_file in sorted((ROOT / "results" / "c5").glob(f"{args.split}_{args.prompt}_run*.jsonl")):
        run = c5_file.stem.rsplit("_", 1)[1]
        c5 = {json.loads(l)["qid"]: json.loads(l) for l in open(c5_file, encoding="utf-8")}
        c4 = {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "results" / "c4" / c5_file.name, encoding="utf-8")}
        nli = {json.loads(l)["qid"]: json.loads(l)["units"]
               for l in open(ROOT / "results" / "c5" / f"nli_scores_{c5_file.name}", encoding="utf-8")}
        thr = next(iter(c5.values()))["nli"]["threshold"]
        feats = [{**retr[q["qid"]], **answer_features(c4[q["qid"]], nli[q["qid"]], thr)} for q in Q]
        X = np.array([[f[k] for k in FEATURES] for f in feats])

        # Leave-one-out: each question is predicted by a model trained on the other 40.
        p_oof = np.zeros(len(Q)); chosen = []
        for i in range(len(Q)):
            tr = np.arange(len(Q)) != i
            C = choose_C(X[tr], y[tr]); chosen.append(C)
            p_oof[i] = fit(X[tr], y[tr], C).predict_proba(X[i:i + 1])[0, 1]
        # Sanity baseline from the design log: one threshold on the top reranker score (also LOO).
        base_pred = np.zeros(len(Q), dtype=bool)
        r1 = X[:, FEATURES.index("rerank_top1")]
        for i in range(len(Q)):
            tr = np.arange(len(Q)) != i
            cands = np.unique(r1[tr])
            f1 = [(_f1(y[tr], r1[tr] < t), t) for t in cands]
            best_t = max(f1)[1]
            base_pred[i] = r1[i] < best_t

        with open(out_dir / c5_file.name, "w", encoding="utf-8") as of:
            for q, f, p in zip(Q, feats, p_oof):
                rec = c5[q["qid"]]
                decline = bool(p > DECISION_THRESHOLD) or rec["declined"]
                of.write(json.dumps({**rec, "condition": "c6", "source_condition": "c5",
                                     "answer": g.DECLINE_TEXT if decline else rec["answer"], "declined": decline,
                                     "c5_answer": rec["answer"], "c5_declined": rec["declined"],
                                     "classifier": {"p_unanswerable": round(float(p), 4), "features": {k: round(f[k], 4) for k in FEATURES},
                                                    "out_of_fold": True}}, ensure_ascii=False) + "\n")
        pred = p_oof > DECISION_THRESHOLD
        summary[run] = {"classifier": _report(y, pred), "rerank_threshold_baseline": _report(y, base_pred),
                        "C_chosen": {str(c): chosen.count(c) for c in sorted(set(chosen))}}
        print(f"{run}: classifier {summary[run]['classifier']} | rerank-threshold baseline {summary[run]['rerank_threshold_baseline']}")

        if run == "run1":  # final model on all dev questions (features from run 1), saved for the test run
            C = choose_C(X, y); model = fit(X, y, C)
            coefs = model.named_steps["logisticregression"].coef_[0]
            (out_dir / "classifier.json").write_text(json.dumps({
                "features": FEATURES, "C": C, "decision_threshold": DECISION_THRESHOLD, "nli_threshold": thr,
                "scaler_mean": model.named_steps["standardscaler"].mean_.tolist(),
                "scaler_scale": model.named_steps["standardscaler"].scale_.tolist(),
                "coef": coefs.tolist(), "intercept": float(model.named_steps["logisticregression"].intercept_[0]),
                "trained_on": f"{args.split} ({len(Q)} questions, {int(y.sum())} unanswerable), features from {c5_file.name}",
            }, indent=2))
            print("standardised coefficients (positive = pushes towards declining):")
            for k, c in sorted(zip(FEATURES, coefs), key=lambda t: -abs(t[1])):
                print(f"   {k:18s} {c:+.2f}")
    (out_dir / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2))


def apply_saved(args, Q, retr, out_dir):
    """Held-out split: use the frozen dev model (classifier.json) as is."""
    m = json.loads((out_dir / "classifier.json").read_text())
    assert m["features"] == FEATURES
    mean, scale, coef = (np.array(m[k]) for k in ("scaler_mean", "scaler_scale", "coef"))
    y = np.array([int(q["answerable"] == "no") for q in Q])
    summary = {}
    for c5_file in sorted((ROOT / "results" / "c5").glob(f"{args.split}_{args.prompt}_run*.jsonl")):
        run = c5_file.stem.rsplit("_", 1)[1]
        c5 = {json.loads(l)["qid"]: json.loads(l) for l in open(c5_file, encoding="utf-8")}
        c4 = {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "results" / "c4" / c5_file.name, encoding="utf-8")}
        nli = {json.loads(l)["qid"]: json.loads(l)["units"]
               for l in open(ROOT / "results" / "c5" / f"nli_scores_{c5_file.name}", encoding="utf-8")}
        feats = [{**retr[q["qid"]], **answer_features(c4[q["qid"]], nli[q["qid"]], m["nli_threshold"])} for q in Q]
        X = np.array([[f[k] for k in FEATURES] for f in feats])
        p = 1 / (1 + np.exp(-(((X - mean) / scale) @ coef + m["intercept"])))
        with open(out_dir / c5_file.name, "w", encoding="utf-8") as of:
            for q, f, pi in zip(Q, feats, p):
                rec = c5[q["qid"]]
                decline = bool(pi > m["decision_threshold"]) or rec["declined"]
                of.write(json.dumps({**rec, "condition": "c6", "source_condition": "c5",
                                     "answer": g.DECLINE_TEXT if decline else rec["answer"], "declined": decline,
                                     "c5_answer": rec["answer"], "c5_declined": rec["declined"],
                                     "classifier": {"p_unanswerable": round(float(pi), 4), "features": {k: round(f[k], 4) for k in FEATURES},
                                                    "out_of_fold": False, "model": "classifier.json (trained on dev)"}}, ensure_ascii=False) + "\n")
        summary[run] = {"classifier": _report(y, p > m["decision_threshold"]),
                        "changed_answers": int(sum((pi > m["decision_threshold"]) and not c5[q["qid"]]["declined"] for q, pi in zip(Q, p)))}
        print(f"{run}: {summary[run]}")
    (out_dir / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2))


def _f1(y, pred) -> float:
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def _report(y, pred) -> dict:
    pred = np.asarray(pred, dtype=bool)
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    return {"declined_unanswerable": f"{tp}/{int(y.sum())}", "wrongly_declined_answerable": f"{fp}/{int((y == 0).sum())}",
            "precision": round(tp / (tp + fp), 2) if tp + fp else 0.0, "recall": round(tp / (tp + fn), 2), "f1": round(_f1(y, pred), 2)}


if __name__ == "__main__":
    main()
