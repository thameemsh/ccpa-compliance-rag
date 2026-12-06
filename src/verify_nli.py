"""C5: check every sentence of C4's saved answers against the passages it cites (NLI).

No LLM calls. For each C4 answer:
  1. Split it into units (sentences; each list item is one unit).
  2. Decide which units are factual claims to check. Not checked: statements about what the
     text does not cover ("The provided text does not say..."), lead-ins ending in ":",
     and short verdicts ("Yes.", "Generally no.").
  3. Premise for a claim = the C4 passages for the sections it cites. If it has no citation
     of its own: the next citation in the same paragraph; if none, all C4 passages. If it
     cites a section that wasn't retrieved, all passages are used.
  4. The NLI model scores premise -> claim in windows of <= 400 premise tokens (overlap 100);
     the claim's score is its highest entailment probability over windows.
  5. Claims below THRESHOLD are removed. If every checked claim is removed, the answer
     becomes the decline sentence.

Scores are saved, so other thresholds can be applied without re-running the model.

Usage:
  python src/verify_nli.py                      # all C4 dev runs, provisional threshold
  python src/verify_nli.py --threshold 0.3
  python src/verify_nli.py --sweep              # threshold sensitivity table (from saved scores)

Output: results/c5/<split>_<prompt>_run<N>.jsonl (same fields as C4 plus "nli" details),
        results/c5/nli_scores_<split>_<prompt>_run<N>.jsonl (per-claim scores).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate as g  # noqa: E402

CHECKERS = {  # name -> (Hugging Face model, label that means "supported")
    "nli": ("MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", "entailment"),
    "minicheck": ("lytang/MiniCheck-DeBERTa-v3-Large", "1"),  # Tang et al. 2024, EMNLP
}
CHECKER = "nli"  # set from --checker
NLI_MODEL = CHECKERS[CHECKER][0]
THRESHOLD = 0.5   # PROVISIONAL: final value to be set from the judge's sentence labels (Step 7)
WINDOW, STRIDE = 400, 300

CITE_SEC = re.compile(r"\[§ ?([0-9]+(?:\.[0-9]+)*)")
CITE_ANY = re.compile(r"\s*\[§[^\]]*\]")
META = re.compile(
    r"provided (ccpa )?(text|passages?)|the passages?|not (addressed|stated|included|specified)"
    r"|does not (say|address|state|specify|define|include|list|describe|cover|set|contain|clearly|directly|explain|mention)"
    r"|do not (say|address|state|specify|define|include|list|describe|cover|set|contain|explain|mention)"
    r"|cut off|answers? only|only part|isn't (stated|addressed)", re.I)
VERDICT = re.compile(r"^\W*(yes|no|generally,? (yes|no)|possibly|partly|in some cases)\b[^.]{0,40}\.\W*$", re.I)


# --------------------------------------------------------------------------
# Splitting answers into units
# --------------------------------------------------------------------------

def split_units(answer: str) -> list[dict]:
    """Return units in order: {text, para} (para = paragraph/list-item index)."""
    units = []
    for p_i, block in enumerate(re.split(r"\n+", answer)):
        block = block.strip()
        if not block:
            continue
        if re.match(r"^([-*•]|\d+\.)\s", block):
            units.append({"text": block, "para": p_i})
            continue
        for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z*\"(])", block):
            if s.strip():
                units.append({"text": s.strip(), "para": p_i})
    return units


def is_claim(text: str) -> bool:
    t = text.strip()
    if t.endswith(":") or VERDICT.match(t):
        return False
    if META.search(t) and not CITE_SEC.search(t):
        return False
    return True


def hypothesis(text: str, lead_in: str | None = None) -> str:
    """Claim text without citations or markdown. A list item is prefixed with the lead-in
    sentence that introduces the list, so a fragment like "Genetic data." becomes a claim."""
    t = CITE_ANY.sub("", text)
    t = re.sub(r"^\s*([-*•]|\d+\.)\s+", "", t).replace("**", "").strip()
    # Drop attribution phrases the passages themselves don't contain ("Under the CCPA
    # regulations, ...", "The provided text says that ..."); NLI treats them as unsupported.
    t = ATTRIBUTION.sub("", t).strip()
    t = t[:1].upper() + t[1:]
    if lead_in:
        lead = hypothesis(lead_in).rstrip(" :")
        t = f"{lead} {t[:1].lower() + t[1:]}"  # "X includes: Item" -> "X includes item"
    return t


ATTRIBUTION = re.compile(
    r"^(under|according to|per) (the )?(ccpa )?(statute|regulations|law|ccpa)( and (the )?(regulations|statute))?,?\s+"
    r"|^(the )?(provided )?(text|passages?|statute|regulations?) (says|states|provides|specifies)( that)?,?\s+", re.I)


CITE_FULL = re.compile(r"\[§ ?([0-9]+(?:\.[0-9]+)*(?:\([^\]\s]*?\))*)\]")
_prov: dict = {}


def provision_premise(pid: str) -> str | None:
    """Text of a cited subsection plus the lead-in sentences of its parents, e.g. for
    7001(bbb)(1)(F): '"Sensitive personal information" means: / Personal information that
    reveals: / (F) A consumer's genetic data.' Returns None for section-level citations."""
    if not _prov:
        with open(ROOT / "data" / "processed" / "provisions.jsonl", encoding="utf-8") as f:
            for line in f:
                p = json.loads(line)
                _prov[p["id"]] = p
    p = _prov.get(pid)
    if p is None:
        return None
    chain, parent = [], p.get("parent_id")
    while parent in _prov:
        chain.append(_prov[parent]["text"])
        parent = _prov[parent].get("parent_id")
    return "\n".join(list(reversed(chain)) + [p["full_text"]])


# --------------------------------------------------------------------------
# NLI scoring
# --------------------------------------------------------------------------

_nli: dict = {}


def nli_model():
    if _nli.get("name") != CHECKER:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        name, supported = CHECKERS[CHECKER]
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        ent = [i for i, l in model.config.id2label.items() if l.lower().startswith(supported)][0]
        _nli["name"] = CHECKER
        _nli.update(tok=tok, model=model, device=device, ent=ent, torch=torch)
    return _nli


def windows(premise: str) -> list[str]:
    tok = nli_model()["tok"]
    ids = tok(premise, add_special_tokens=False)["input_ids"]
    if len(ids) <= WINDOW:
        return [premise]
    return [tok.decode(ids[i:i + WINDOW]) for i in range(0, max(1, len(ids) - WINDOW + STRIDE), STRIDE)]


def entailment(premise: str, hyp: str) -> float:
    m = nli_model()
    wins = windows(premise)
    enc = m["tok"](wins, [hyp] * len(wins), truncation="only_first", max_length=512,
                   padding=True, return_tensors="pt").to(m["device"])
    with m["torch"].no_grad():
        probs = m["model"](**enc).logits.softmax(-1)[:, m["ent"]]
    return float(probs.max())


# --------------------------------------------------------------------------
# Per answer
# --------------------------------------------------------------------------

def score_answer(answer: str, passages: list[dict]) -> list[dict]:
    by_sec = {}
    for p in passages:
        for s in p["sections"]:
            by_sec.setdefault(s, []).append(p["text"])
    all_text = "\n\n".join(p["text"] for p in passages)
    units = split_units(answer)
    out = []
    for i, u in enumerate(units):
        rec = {"text": u["text"], "checked": is_claim(u["text"])}
        if rec["checked"]:
            secs = [s.rstrip(".") for s in CITE_SEC.findall(u["text"])]
            source = "own citation"
            if not secs:  # next citation in the same paragraph
                nxt = next((CITE_SEC.findall(v["text"]) for v in units[i + 1:]
                            if v["para"] == u["para"] and CITE_SEC.search(v["text"])), [])
                secs, source = [s.rstrip(".") for s in nxt], "next citation in paragraph"
            texts = [t for s in dict.fromkeys(secs) for t in by_sec.get(s, [])]
            if not texts:
                texts, source = [all_text], ("all passages (cited section not retrieved)" if secs else "all passages")
            premise = "\n\n".join(dict.fromkeys(texts))
            # List items get the lead-in sentence that introduces the list.
            lead = None
            if re.match(r"^\s*([-*•]|\d+\.)\s", u["text"]):
                lead = next((v["text"] for v in reversed(units[:i]) if v["text"].rstrip().endswith(":")), None)
            hyp = hypothesis(u["text"], lead)
            score = entailment(premise, hyp)
            # Also try the cited subsections' own text (with parent lead-ins) when the citation
            # is subsection-level and that section was retrieved; keep the highest score.
            pids = [x.rstrip(".") for x in CITE_FULL.findall(u["text"])] if source == "own citation" else []
            subs = [t for t in (provision_premise(x) for x in pids if x.split("(")[0] in by_sec) if t]
            if subs:
                score = max(score, entailment("\n\n".join(dict.fromkeys(subs)), hyp))
            rec.update(premise_sections=secs, premise_source=source, hypothesis=hyp,
                       used_subsection_premise=bool(subs), entail=round(score, 4))
        out.append(rec)
    return out


def apply_threshold(answer: str, scored: list[dict], threshold: float) -> tuple[str, bool]:
    """Remove checked claims below the threshold; decline if no checked claim survives."""
    checked = [u for u in scored if u["checked"] and is_claim(u["text"])]
    if not checked:
        return answer, answer.strip() == g.DECLINE_TEXT
    kept = [u for u in checked if u["entail"] >= threshold]
    if not kept:
        return g.DECLINE_TEXT, True
    text = answer
    for u in checked:
        if u["entail"] < threshold:
            text = text.replace(u["text"], "", 1)
    lines = [l.rstrip() for l in text.split("\n")]
    lines = [l for l in lines if not re.fullmatch(r"\s*([-*•]|\d+\.)?\s*", l)]  # empty bullets
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text, text == g.DECLINE_TEXT


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def run_files(split: str, prompt: str) -> list[Path]:
    return sorted((ROOT / "results" / "c4").glob(f"{split}_{prompt}_run*.jsonl"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev"); ap.add_argument("--prompt", default=g.PROMPT_VERSION)
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--sweep", action="store_true", help="threshold sensitivity table from saved scores")
    ap.add_argument("--checker", default="nli", choices=sorted(CHECKERS), help="which support model to use")
    args = ap.parse_args()
    global CHECKER, NLI_MODEL
    CHECKER, NLI_MODEL = args.checker, CHECKERS[args.checker][0]
    prefix = "nli_scores" if CHECKER == "nli" else f"{CHECKER}_scores"
    out_dir = ROOT / "results" / "c5"; out_dir.mkdir(parents=True, exist_ok=True)

    for f in run_files(args.split, args.prompt):
        score_path = out_dir / f"{prefix}_{f.name}"
        recs = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        if score_path.exists():
            scores = {json.loads(l)["qid"]: json.loads(l)["units"] for l in open(score_path, encoding="utf-8")}
        else:
            scores = {}
            with open(score_path, "w", encoding="utf-8") as sf:
                for r in recs:
                    passages = g.retrieve_c4(r["question"])  # deterministic: same passages C4 saw
                    units = [] if r["declined"] or not r["answer"] else score_answer(r["answer"], passages)
                    scores[r["qid"]] = units
                    sf.write(json.dumps({"qid": r["qid"], "units": units}, ensure_ascii=False) + "\n")
                    print(f"{f.stem} {r['qid']}: {sum(u['checked'] for u in units)} claims checked")
        if args.sweep:
            continue
        with open(out_dir / f.name, "w", encoding="utf-8") as of:
            for r in recs:
                units = scores[r["qid"]]
                answer, declined = (r["answer"], r["declined"]) if not units else apply_threshold(r["answer"], units, args.threshold)
                removed = [u["text"] for u in units if u["checked"] and is_claim(u["text"]) and u["entail"] < args.threshold]
                of.write(json.dumps({**r, "condition": "c5", "source_condition": "c4", "answer": answer,
                                     "declined": declined, "c4_answer": r["answer"], "c4_declined": r["declined"],
                                     "nli": {"model": NLI_MODEL, "threshold": args.threshold,
                                             "claims_checked": sum(u["checked"] and is_claim(u["text"]) for u in units),
                                             "claims_removed": removed}}, ensure_ascii=False) + "\n")
        print(f"wrote {(out_dir / f.name).relative_to(ROOT)} (threshold {args.threshold})")

    if args.sweep:
        sweep(args.split, args.prompt, prefix)


def sweep(split: str, prompt: str, prefix: str = "nli_scores"):
    Q = {r["qid"]: r for r in csv.DictReader(open(g.QUESTION_FILES[split], encoding="utf-8"))}
    files = [ROOT / "results" / "c5" / f"{prefix}_{f.name}" for f in run_files(split, prompt)]
    data = [{json.loads(l)["qid"]: json.loads(l)["units"] for l in open(p, encoding="utf-8")} for p in files]
    print(f"\nThreshold sensitivity ({split}, {len(data)} runs; claims = checked sentences)")
    print(f"{'thr':>5} {'claims removed':>15} {'answerable→decline':>19} {'unanswerable→decline (new)':>27}")
    for thr in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        rem = tot = ans_dec = un_dec = 0
        for d in data:
            for q, units in d.items():
                c = [u for u in units if u["checked"] and is_claim(u["text"])]
                tot += len(c); rem += sum(u["entail"] < thr for u in c)
                if c and all(u["entail"] < thr for u in c):
                    if Q[q]["answerable"] == "yes":
                        ans_dec += 1
                    else:
                        un_dec += 1
        n = len(data)
        print(f"{thr:5.2f} {rem / tot:15.0%} {ans_dec / n:19.1f} {un_dec / n:27.1f}")
    print("(answerable→decline and unanswerable→decline are average counts per run)")


if __name__ == "__main__":
    main()
