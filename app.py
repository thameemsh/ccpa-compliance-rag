"""Streamlit demo: ask a CCPA question, run the RAG pipeline live, see the answer and its evidence.

  streamlit run app.py

Pipeline per question (same code and settings as the evaluation):
  retrieval  C1 chunks -> dense + BM25 -> RRF -> cross-encoder rerank -> parent sections (C4)
  answer     Claude Haiku 5.5 with the frozen v3 prompt          (~$0.001 per question)
  checks     NLI support score per sentence (C5), decline classifier (C6)

"Best (C4)" shows the answer from the best-scoring condition in the evaluation, with the C5/C6
checks shown as warnings. "Full pipeline (C6)" applies them: unsupported sentences are removed
and the classifier can replace the answer with a decline. Research prototype, not legal advice.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import decline_classifier as dc  # noqa: E402
import generate as g  # noqa: E402
import verify_nli as v  # noqa: E402

MAX_QUESTIONS_PER_SESSION = 25   # cost guard for a shared demo
MAX_QUESTION_CHARS = 500
PRICE_IN, PRICE_OUT = 0.10, 0.50  # $ per 1M tokens, Claude Haiku 5.5 (design log, Section 9)
EXAMPLES = [
    "Can a business refuse my request to delete my personal information?",
    "When does a business have to complete its first cybersecurity audit?",
    "What counts as sensitive personal information?",
    "Does the CCPA require companies to appoint a Data Protection Officer?",
    "How long does a business have to respond to a request to know?",
]

st.set_page_config(page_title="CCPA RAG Assistant", page_icon="⚖️", layout="wide")


@st.cache_resource(show_spinner="Loading the search, reranking and NLI models (first run only)…")
def load_pipeline():
    g.retrieve_c4("warm up the indexes")          # embedder, FAISS, BM25, reranker
    v.entailment("A business must respond.", "A business must respond.")  # NLI model
    clf = json.loads((ROOT / "results" / "c6" / "classifier.json").read_text())
    return g.get_client(), clf


def decline_probability(clf: dict, question: str, answer: dict, units: list[dict]) -> float:
    f = {**dc.retrieval_features(question), **dc.answer_features(answer, units, clf["nli_threshold"])}
    x = (np.array([f[k] for k in clf["features"]]) - np.array(clf["scaler_mean"])) / np.array(clf["scaler_scale"])
    return float(1 / (1 + np.exp(-(x @ np.array(clf["coef"]) + clf["intercept"]))))


@st.cache_data(show_spinner=False, max_entries=200)
def run_pipeline(question: str) -> dict:
    client, clf = load_pipeline()
    t0 = time.time()
    passages = g.retrieve_c4(question)
    t_ret = time.time() - t0
    gen = g.generate(client, question, passages)
    if gen.get("answer") is None:
        return {"error": gen.get("error") or "no answer"}
    units = [] if gen["declined"] else v.score_answer(gen["answer"], passages)
    c5_answer, c5_declined = (gen["answer"], gen["declined"]) if not units else \
        v.apply_threshold(gen["answer"], units, clf["nli_threshold"])
    p_unans = decline_probability(clf, question, {"answer": gen["answer"], "declined": gen["declined"]}, units)
    c6_declined = c5_declined or p_unans > clf["decision_threshold"]
    return {
        "passages": passages, "c4_answer": gen["answer"], "c4_declined": gen["declined"],
        "units": units, "c5_answer": c5_answer,
        "c6_answer": g.DECLINE_TEXT if c6_declined else c5_answer, "c6_declined": c6_declined,
        "p_unanswerable": p_unans, "threshold": clf["nli_threshold"],
        "usage": gen["usage"], "t_retrieval": t_ret, "t_generate": gen["latency_s"],
    }


@st.cache_data(show_spinner=False, max_entries=200)
def run_baseline(question: str) -> dict:
    client, _ = load_pipeline()
    passages = g.retrieve_c0(question)
    return {"passages": passages, **g.generate(client, question, passages)}


def cost(usage: dict) -> float:
    return usage["input_tokens"] / 1e6 * PRICE_IN + usage["output_tokens"] / 1e6 * PRICE_OUT


def show_passages(passages: list[dict], label: str):
    with st.expander(f"{label}: {len(passages)} passages retrieved", expanded=False):
        for p in passages:
            secs = ", ".join(f"§ {s}" for s in p["sections"])
            extra = f" · {p['mode'].replace('_', ' ')} · {p['tokens']} tokens" if "mode" in p else ""
            st.markdown(f"**{p['rank']}. {secs}** ({g.DOC_NAMES.get(p['doc'], p['doc'])}{extra})")
            st.text(p["text"][:3000] + (" …" if len(p["text"]) > 3000 else ""))


# ----------------------------------------------------------------------------- page
st.title("CCPA Compliance Assistant")
st.caption("Answers come only from the CCPA statute and regulations effective January 1, 2026, "
           "with a citation on every sentence. MSDS 453 final project, Vishal Dhull and Mohamed Shahul Hameed.")
st.warning("Research prototype, not legal advice.", icon="⚠️")

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Pipeline", ["Best (C4)", "Full pipeline (C6)"],
                    help="C4 scored best in our evaluation (correctness 0.81 on the test set). C6 also removes "
                         "sentences the NLI check can't confirm and can decline, which lowered correctness slightly.")
    compare = st.checkbox("Compare with the baseline (C0)", help="Runs a second answer with fixed-size chunks and "
                                                                  "dense search only. Costs one more API call.")
    st.divider()
    used = st.session_state.get("asked", 0)
    st.caption(f"Questions this session: {used} / {MAX_QUESTIONS_PER_SESSION}")
    st.caption("Search, reranking and NLI run locally; only the answer uses the Claude API (~$0.001 per question).")

st.write("**Try an example:**")
cols = st.columns(len(EXAMPLES))
for c, ex in zip(cols, EXAMPLES):
    if c.button(ex, use_container_width=True):
        st.session_state["q"] = ex

question = st.text_area("Your question", key="q", height=90, max_chars=MAX_QUESTION_CHARS,
                        placeholder="e.g. Do I have the right to correct inaccurate personal information?")
ask = st.button("Ask", type="primary")

if ask and not question.strip():
    st.info("Type a question or pick an example first.")
elif ask:
    if st.session_state.get("asked", 0) >= MAX_QUESTIONS_PER_SESSION:
        st.error("This session has reached its question limit. Reload the page to start a new session.")
        st.stop()
    st.session_state["asked"] = st.session_state.get("asked", 0) + 1
    load_pipeline()
    with st.spinner("Searching the law, writing the answer and checking it…"):
        r = run_pipeline(question.strip())
        b = run_baseline(question.strip()) if compare else None
    if "error" in r:
        st.error(f"The answer could not be generated ({r['error']}). Check the API key and credit, then try again.")
        st.stop()

    main, side = (st.columns(2) if compare else (st.container(), None))
    with main:
        st.subheader("Answer (full pipeline, C6)" if mode.startswith("Full") else "Answer (best pipeline, C4)")
        answer = r["c6_answer"] if mode.startswith("Full") else r["c4_answer"]
        declined = r["c6_declined"] if mode.startswith("Full") else r["c4_declined"]
        (st.info if declined else st.markdown)(answer)

        checked = [u for u in r["units"] if u["checked"] and v.is_claim(u["text"])]
        low = [u for u in checked if u["entail"] < r["threshold"]]
        p = r["p_unanswerable"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Sentences checked", len(checked))
        m2.metric("Confirmed by NLI", f"{len(checked) - len(low)} / {len(checked)}" if checked else "—")
        m3.metric("Chance the text doesn't answer this", f"{p:.0%}")
        if not mode.startswith("Full"):
            if p > 0.5 and not r["c4_declined"]:
                st.warning("The decline classifier thinks the law text may not answer this question. Read the answer with care.")
            if low:
                st.warning(f"{len(low)} sentence(s) could not be confirmed by the NLI check. In our evaluation this check "
                           "mostly flagged correct sentences, so compare them with the passages below.")
        elif r["c5_answer"] != r["c4_answer"] or (r["c6_declined"] and not r["c4_declined"]):
            with st.expander("What the checks changed"):
                st.markdown("**Original answer (C4):**"); st.markdown(r["c4_answer"])

        if checked:
            with st.expander("Sentence-by-sentence NLI check"):
                for u in checked:
                    ok = u["entail"] >= r["threshold"]
                    st.markdown(f"{'✅' if ok else '⚠️'} `{u['entail']:.2f}` {u['text']}")
        show_passages(r["passages"], "Evidence (C4 parent sections)")
        st.caption(f"Retrieval {r['t_retrieval']:.1f} s · answer {r['t_generate']:.1f} s · "
                   f"{r['usage']['input_tokens']:,} input / {r['usage']['output_tokens']:,} output tokens · "
                   f"~${cost(r['usage']):.4f}")

    if side is not None:
        with side:
            st.subheader("Baseline answer (C0)")
            if b.get("answer") is None:
                st.error(f"Baseline failed ({b.get('error')}).")
            else:
                (st.info if b["declined"] else st.markdown)(b["answer"])
                show_passages(b["passages"], "Evidence (C0 fixed 400-token chunks)")
                st.caption(f"Answer {b['latency_s']:.1f} s · ~${cost(b['usage']):.4f}")
