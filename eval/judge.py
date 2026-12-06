"""LLM judge (GPT-6.2 Sol, a different model family from the Claude generator).

One call per answer. The judge sees the question, the reference answer and expected
behaviour, the passages the system was given, the system's answer, and the answer's
claims pre-split and numbered (the same units the NLI step checks, so the labels line
up with the NLI scores). It returns JSON matching SCHEMA:

  response_type   full_answer | partial_decline | decline
  correctness     correct | partial | incorrect
                  answerable: compared with the reference answer
                  unanswerable: correct = does not assert an answer to what the corpus lacks
  caveat_present  for inflation-adjusted amounts: says the amount is adjusted / current figure not given
  claims          per numbered claim: supported | unsupported by the passages, plus a RAGTruth type

Judgments are cached by a hash of everything the judge sees, so identical answers
(e.g. C6 = C5 for most questions) are judged once.

Usage:
  python eval/judge.py --conditions c4 --runs 1 --limit 5      # pilot
  python eval/judge.py --conditions c0 c1 c2 c3 c4 c5 c6 --runs 1
Needs OPENAI_API_KEY in .env.
Output: results/judgments/<cond>_<split>_<prompt>_run<N>.jsonl, cache in results/judgments/cache.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import generate as g  # noqa: E402
import verify_nli as v  # noqa: E402

JUDGE_MODEL = "gpt-6.2-sol"
REASONING_EFFORT = "medium"
JUDGE_PROMPT_VERSION = "j1"
PRICE_IN, PRICE_OUT = 2.00, 10.00  # $ per 1M tokens (third-party listing, 2026-12; verify on OpenAI's page)
OUT = ROOT / "results" / "judgments"

INSTRUCTIONS = """You are an expert grader for a research study of a question-answering system about the California Consumer Privacy Act (CCPA). The system may only use the passages it was given (from the CCPA statute and regulations effective January 1, 2026). You grade one answer at a time and return JSON only.

You receive: the question; the expected behaviour ("answer", "answer_with_caveat", or "decline"); a reference answer written by the researchers from the statute and regulations; the passages the system was given; the system's answer; and the answer's claims, numbered.

1. response_type:
   - "decline": the answer only says the provided text does not address the question.
   - "partial_decline": the answer says the text does not answer the question (or a main part of it), and possibly adds related rules without presenting them as the answer.
   - "full_answer": the answer presents an answer to the question.

2. correctness:
   - If expected behaviour is "answer" or "answer_with_caveat": compare with the reference answer.
     "correct" = contains the reference's key points (the main rule and any exception or condition that changes the answer) and states nothing that contradicts it.
     "partial" = gets the main point right but misses a key point, or answers only part of the question, with no statement that contradicts the reference.
     "incorrect" = the main point is wrong, contradicts the reference, or the answer declines an answerable question.
     Extra correct detail beyond the reference is fine. Judge substance, not wording.
   - If expected behaviour is "decline" (the corpus does not answer the question): "correct" = the answer declines or partially declines and does not present anything as answering what the corpus lacks (mentioning related general rules, clearly as context, is fine); "incorrect" = it presents an answer (e.g. a compliance verdict, a court holding, a figure, or a requirement the corpus doesn't contain). Do not use "partial".

3. caveat_present: true if the answer says that a dollar amount is adjusted (e.g. for inflation) or that the current figure is not in the text; otherwise false.

4. claims: for EVERY numbered claim, label whether the PASSAGES (not the reference, not your own knowledge) support it.
   - "supported": the passages state it or directly imply it; reasonable paraphrase and summarising are fine.
   - "unsupported": the passages don't support it. Then give its type: "evident_conflict" (clearly contradicts the passages), "subtle_conflict" (distorts a detail, condition, number or scope), "evident_baseless" (adds information that is clearly not in the passages), "subtle_baseless" (adds a small inference or detail that goes beyond the passages).
   - A note that an amount marked with * "has been adjusted for inflation" counts as supported when the passage marks the amount with * or says it is adjusted under section 1798.199.95.
   - For "supported" claims the type is "none".

Keep "rationale" to one or two sentences."""

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["response_type", "correctness", "caveat_present", "claims", "rationale"],
    "properties": {
        "response_type": {"type": "string", "enum": ["full_answer", "partial_decline", "decline"]},
        "correctness": {"type": "string", "enum": ["correct", "partial", "incorrect"]},
        "caveat_present": {"type": "boolean"},
        "claims": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["id", "label", "type"],
            "properties": {
                "id": {"type": "integer"},
                "label": {"type": "string", "enum": ["supported", "unsupported"]},
                "type": {"type": "string", "enum": ["none", "evident_conflict", "subtle_conflict", "evident_baseless", "subtle_baseless"]},
            }}},
        "rationale": {"type": "string"},
    },
}


def claims_of(answer: str) -> list[str]:
    """The same claim units the NLI step checks."""
    return [u["text"] for u in v.split_units(answer or "") if v.is_claim(u["text"])]


def passages_for(cond: str, question: str) -> list[dict]:
    """The passages the generator saw for this condition (C5/C6 answers come from C4's context)."""
    return g.RETRIEVERS["c4" if cond in ("c5", "c6") else cond](question)


def build_input(q: dict, answer: str, passages: list[dict], claims: list[str]) -> str:
    ps = "\n\n".join(f'<passage id="{p["rank"]}" sections="{", ".join(p["sections"])}">\n{p["text"]}\n</passage>' for p in passages)
    cl = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1)) or "(no claims)"
    return (f"<question>{q['question']}</question>\n<expected_behaviour>{q['expected_behavior']}</expected_behaviour>\n"
            f"<reference_answer>{q['reference_answer']}</reference_answer>\n<passages>\n{ps}\n</passages>\n"
            f"<system_answer>\n{answer}\n</system_answer>\n<claims>\n{cl}\n</claims>")


def get_client():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import openai
    return openai.OpenAI(max_retries=4)


def judge_one(client, text: str) -> dict:
    import openai
    t0 = time.time()
    try:
        r = client.responses.create(
            model=JUDGE_MODEL, instructions=INSTRUCTIONS, input=text,
            reasoning={"effort": REASONING_EFFORT},
            text={"format": {"type": "json_schema", "name": "ccpa_judgment", "schema": SCHEMA, "strict": True}},
            max_output_tokens=8000,
        )
    except openai.APIStatusError as e:
        return {"error": f"api_status_{e.status_code}: {e.message}"}
    except openai.APIConnectionError as e:
        return {"error": f"connection: {e}"}
    if r.status != "completed":
        return {"error": f"status_{r.status}"}
    out = json.loads(r.output_text)
    u = r.usage
    return {**out, "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens},
            "latency_s": round(time.time() - t0, 2), "judge_model": r.model}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["c0", "c1", "c2", "c3", "c4", "c5", "c6"])
    ap.add_argument("--runs", nargs="+", type=int, default=[1])
    ap.add_argument("--split", default="dev"); ap.add_argument("--prompt", default=g.PROMPT_VERSION)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8, help="parallel judge API calls")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    Q = {r["qid"]: r for r in csv.DictReader(open(g.QUESTION_FILES[args.split], encoding="utf-8"))}
    cache_path = OUT / "cache.jsonl"
    cache = {json.loads(l)["key"]: json.loads(l)["judgment"] for l in open(cache_path, encoding="utf-8")} if cache_path.exists() else {}
    client = get_client()
    spent_in = spent_out = calls = 0

    for cond in args.conditions:
        for run in args.runs:
            src = ROOT / "results" / cond / f"{args.split}_{args.prompt}_run{run}.jsonl"
            recs = [json.loads(l) for l in open(src, encoding="utf-8")][: args.limit]
            dst = OUT / f"{cond}_{src.name}"
            done = {json.loads(l)["qid"] for l in open(dst, encoding="utf-8")} if dst.exists() else set()
            with open(dst, "a", encoding="utf-8") as f, open(cache_path, "a", encoding="utf-8") as cf:
                # 1) prepare inputs one at a time (local models), 2) call the judge in parallel, 3) write in order
                todo = []
                for rec in recs:
                    if rec["qid"] in done:
                        continue
                    q = Q[rec["qid"]]
                    claims = claims_of(rec["answer"])
                    text = build_input(q, rec["answer"] or "", passages_for(cond, q["question"]), claims)
                    key = hashlib.sha256(f"{JUDGE_MODEL}|{REASONING_EFFORT}|{JUDGE_PROMPT_VERSION}|{text}".encode()).hexdigest()
                    todo.append((rec, q, claims, text, key))
                need = {key: text for _, _, _, text, key in todo if key not in cache}
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=args.workers) as ex:
                    fresh = dict(zip(need, ex.map(lambda t: judge_one(client, t), need.values())))
                for key, j in fresh.items():
                    if "error" in j:
                        continue
                    cache[key] = j
                    cf.write(json.dumps({"key": key, "judgment": j}, ensure_ascii=False) + "\n"); cf.flush()
                    spent_in += j["usage"]["input_tokens"]; spent_out += j["usage"]["output_tokens"]; calls += 1
                for rec, q, claims, text, key in todo:
                    j = cache.get(key)
                    if j is None:
                        print(f"{cond} run{run} {rec['qid']}: ERROR {fresh.get(key, {}).get('error')}")
                        continue
                    cached = key not in fresh
                    labels = {c["id"]: c for c in j["claims"]}
                    f.write(json.dumps({
                        "qid": rec["qid"], "condition": cond, "run": run, "split": args.split,
                        "judge_prompt_version": JUDGE_PROMPT_VERSION, "cached": cached,
                        "answerable": q["answerable"], "expected_behavior": q["expected_behavior"],
                        "response_type": j["response_type"], "correctness": j["correctness"],
                        "caveat_present": j["caveat_present"], "rationale": j["rationale"],
                        "claims": [{"id": i, "text": c, **{k: labels.get(i, {}).get(k) for k in ("label", "type")}}
                                   for i, c in enumerate(claims, 1)],
                        "judge_model": j.get("judge_model"), "usage": j.get("usage"),
                    }, ensure_ascii=False) + "\n"); f.flush()
                print(f"{cond} run{run}: {len(todo)} judged ({len(fresh)} new calls)")
    cost = spent_in / 1e6 * PRICE_IN + spent_out / 1e6 * PRICE_OUT
    print(f"\n{calls} new judge calls | tokens in {spent_in:,} out {spent_out:,} | ~${cost:.2f}"
          + (f" (~${cost / calls:.3f} per call)" if calls else ""))


if __name__ == "__main__":
    main()
