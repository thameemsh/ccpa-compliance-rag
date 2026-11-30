"""Build the two chunk sets used in the experiments.

C0 baseline  -> data/processed/chunks_c0_fixed.jsonl
    Fixed windows of 400 tokens with 50 tokens of overlap, cut blindly over each
    document's text. No knowledge of sections, so a chunk can start mid-sentence
    and span two sections.

C1 section-aware -> data/processed/chunks_c1_section.jsonl
    One chunk per subsection (e.g. 1798.105(d)), following the law's structure:
      * a top-level subsection that fits in MAX_TOKENS becomes one chunk,
        including everything nested under it;
      * one that is too big is split into its sub-items, and each sub-item
        carries its parent's lead-in sentence ("...shall not be required to
        comply ... if it is necessary to:") so it still makes sense alone;
      * tiny neighbouring pieces (< MIN_TOKENS) under the same parent are merged;
      * every chunk starts with a breadcrumb header naming the law, section,
        title and provision ids, e.g.
        "CCPA Statute § 1798.105 — Consumers' Right to Delete Personal Information"
        "[§ 1798.105(d)]".

Token counts use the embedding model's own tokenizer (bge-base-en-v1.5, max 512),
so every chunk is guaranteed to fit the model without truncation.

Also writes data/processed/chunk_stats.json with sizes and coverage checks.

Usage:  python src/chunk_corpus.py
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

TOKENIZER = "BAAI/bge-base-en-v1.5"

# C0 baseline (from the P.2/P.3 proposal + design log)
C0_WINDOW = 400
C0_OVERLAP = 50

# C1 section-aware
MAX_TOKENS = 350     # whole chunk incl. header; leaves headroom under the 512 limit
MIN_TOKENS = 40      # pieces smaller than this get merged with a neighbour
LEAD_MAX = 60        # max tokens kept from each ancestor's lead-in sentence

DOC_LABEL = {"statute": "CCPA Statute", "regulations": "CCPA Regulations"}

tok = AutoTokenizer.from_pretrained(TOKENIZER)


def ntok(text: str) -> int:
    return len(tok(text, add_special_tokens=False)["input_ids"])


def truncate(text: str, max_tokens: int) -> str:
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if len(enc["input_ids"]) <= max_tokens:
        return text
    end = enc["offset_mapping"][max_tokens - 1][1]
    return text[:end].rstrip() + " …"


def load():
    secs = [json.loads(l) for l in open(PROC / "sections.jsonl", encoding="utf-8")]
    provs = [json.loads(l) for l in open(PROC / "provisions.jsonl", encoding="utf-8")]
    return secs, provs


def section_heading(s: dict) -> str:
    title = f" — {s['title']}" if s["title"] else ""
    return f"{DOC_LABEL[s['doc']]} § {s['id']}{title}"


# --------------------------------------------------------------------------
# C0: fixed-size windows
# --------------------------------------------------------------------------

def build_c0(secs: list[dict]) -> list[dict]:
    chunks = []
    for doc in ("statute", "regulations"):
        # Plain document text, roughly as a naive pipeline would see it:
        # heading line + section text, sections one after another.
        parts, spans, pos = [], [], 0
        for s in (x for x in secs if x["doc"] == doc):
            block = f"{s['id']}. {s['title'] or ''}".strip() + "\n" + s["text"] + "\n\n"
            parts.append(block)
            spans.append((pos, pos + len(block), s["id"], s["page_start"], s["page_end"]))
            pos += len(block)
        text = "".join(parts)

        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets, ids = enc["offset_mapping"], enc["input_ids"]
        step = C0_WINDOW - C0_OVERLAP
        start, n = 0, 0
        while start < len(ids):
            end = min(start + C0_WINDOW, len(ids))
            # Don't cut inside a word: move the end back if the next token is a
            # word-piece continuation ("##ing").
            while end < len(ids) and end > start + 1 and tok.convert_ids_to_tokens(ids[end]).startswith("##"):
                end -= 1
            c_start, c_end = offsets[start][0], offsets[end - 1][1]
            covered = [sp for sp in spans if sp[0] < c_end and sp[1] > c_start]
            n += 1
            chunks.append({
                "chunk_id": f"c0-{doc}-{n:04d}",
                "strategy": "C0_fixed",
                "doc": doc,
                "sections": [sp[2] for sp in covered],          # all sections it touches
                "provision_ids": [],                             # baseline has no structure
                "page_start": min(sp[3] for sp in covered),
                "page_end": max(sp[4] for sp in covered),
                "char_span": [c_start, c_end],
                "text": text[c_start:c_end],
                "n_tokens": end - start,
            })
            if end == len(ids):
                break
            start = end - C0_OVERLAP
    return chunks


# --------------------------------------------------------------------------
# C1: section-aware chunks
# --------------------------------------------------------------------------

def build_c1(secs: list[dict], provs: list[dict]) -> list[dict]:
    by_section: dict[str, list[dict]] = {}
    for p in provs:
        by_section.setdefault(p["section"], []).append(p)
    children: dict[str, list[dict]] = {}
    for p in provs:
        children.setdefault(p["parent_id"], []).append(p)

    chunks = []
    for s in secs:
        heading = section_heading(s)
        units = []  # each: {"ids", "parent", "lead", "body", "pages"}

        # Text before the first subsection (or the whole section if it has none).
        if s["intro"]:
            units += split_long({"ids": [s["id"]], "parent": s["id"], "lead": [],
                                 "body": s["intro"], "pages": [s["page_start"]]}, heading)

        def body_of(p: dict) -> str:
            """The provision and everything nested under it, indented by depth
            relative to p (e.g. "(d) ...\\n  (1) ...\\n  (2) ...")."""
            lines = []

            def walk(q):
                pad = "  " * (q["depth"] - p["depth"])
                lines.append(f"{pad}{q['marker']} {q['text']}".rstrip())
                for k in children.get(q["id"], []):
                    walk(k)

            walk(p)
            return "\n".join(lines)

        def emit(p: dict, lead: list[str]):
            unit = {"ids": [p["id"]], "parent": p["parent_id"], "lead": lead,
                    "body": body_of(p), "pages": [p["page"]]}
            kids = children.get(p["id"], [])
            if unit_tokens(unit, heading) <= MAX_TOKENS or not kids:
                units.extend(split_long(unit, heading))
                return
            # Too big: descend into sub-items, carrying this item's lead-in.
            own = f"{p['marker']} {p['text']}".strip()
            short = truncate(own, LEAD_MAX)
            if short != own:
                # The lead-in had to be shortened for the children, so also index
                # the parent's full sentence on its own; no text is lost.
                units.extend(split_long({"ids": [p["id"]], "parent": p["parent_id"], "lead": lead,
                                         "body": own, "pages": [p["page"]]}, heading))
            new_lead = lead + [short]
            for k in kids:
                emit(k, new_lead)

        for p in (x for x in by_section.get(s["id"], []) if x["depth"] == 1):
            emit(p, [])

        for u in merge_small(units, heading):
            chunks.append(make_chunk(s, u, heading, len(chunks)))
    return chunks


def render(unit: dict, heading: str) -> str:
    ids = unit["ids"]
    label = ids[0] if len(ids) == 1 else f"{ids[0]} – {ids[-1]}"
    lines = [heading, f"[§ {label}]"] + unit["lead"] + [unit["body"]]
    return "\n".join(lines)


def unit_tokens(unit: dict, heading: str) -> int:
    return ntok(render(unit, heading))


SENTENCE_END = re.compile(r"(?<=[.;:])\s+(?=[A-Z(“\"])")


def sentences(text: str) -> list[str]:
    return [s for s in SENTENCE_END.split(text) if s.strip()]


def split_long(unit: dict, heading: str) -> list[dict]:
    """A piece that is still too long (a very long single item, or a section
    with no subsections) is split at sentence boundaries into parts that fit,
    repeating the last sentence of one part at the start of the next so the
    context carries over."""
    if unit_tokens(unit, heading) <= MAX_TOKENS:
        return [unit]
    budget = MAX_TOKENS - unit_tokens({**unit, "body": ""}, heading) - 2
    sents = sentences(unit["body"])
    parts, cur = [], []
    for s in sents:
        if cur and ntok(" ".join(cur + [s])) > budget:
            parts.append(cur)
            cur = [cur[-1]] if ntok(cur[-1] + " " + s) <= budget else []
        cur.append(s)
    if cur:
        parts.append(cur)
    out = []
    for p in parts:
        body = " ".join(p)
        if ntok(body) > budget:            # one sentence longer than the budget
            body = truncate(body, budget)  # (not hit in this corpus; checked below)
        out.append({**unit, "body": body})
    return out


def merge_small(units: list[dict], heading: str) -> list[dict]:
    """Merge neighbouring pieces with the same parent when one of them is tiny
    and the result still fits."""
    out: list[dict] = []
    for u in units:
        if out:
            prev = out[-1]
            same_parent = prev["parent"] == u["parent"] and prev["lead"] == u["lead"]
            tiny = unit_tokens(prev, heading) < MIN_TOKENS or unit_tokens(u, heading) < MIN_TOKENS
            if same_parent and tiny:
                merged = {**prev, "ids": prev["ids"] + u["ids"],
                          "body": prev["body"] + "\n" + u["body"],
                          "pages": prev["pages"] + u["pages"]}
                if unit_tokens(merged, heading) <= MAX_TOKENS:
                    out[-1] = merged
                    continue
        out.append(u)
    return out


def make_chunk(s: dict, u: dict, heading: str, n: int) -> dict:
    text = render(u, heading)
    return {
        "chunk_id": f"c1-{s['doc']}-{n + 1:04d}",
        "strategy": "C1_section",
        "doc": s["doc"],
        "sections": [s["id"]],
        "provision_ids": u["ids"],
        "parent_section": s["id"],
        "section_title": s["title"],
        "article": s.get("article"),
        "page_start": min(u["pages"]),
        "page_end": max(u["pages"]),
        "has_lead_in": bool(u["lead"]),   # carries a parent's lead-in sentence
        "text": text,
        "n_tokens": ntok(text),
    }


# --------------------------------------------------------------------------
# Checks + stats
# --------------------------------------------------------------------------

def describe(chunks: list[dict]) -> dict:
    t = [c["n_tokens"] for c in chunks]
    return {"chunks": len(chunks), "tokens_min": min(t), "tokens_median": statistics.median(t),
            "tokens_max": max(t), "tokens_total": sum(t)}


def checks(secs, provs, c0, c1) -> dict:
    # No text lost: every sentence of every provision (and of every section
    # intro) appears verbatim in at least one C1 chunk of its section.
    text_by_section: dict[str, str] = {}
    for c in c1:
        text_by_section[c["parent_section"]] = text_by_section.get(c["parent_section"], "") + "\n" + c["text"]
    pieces = [(p["id"], p["section"], p["text"]) for p in provs if p["text"]]
    pieces += [(s["id"] + " (intro)", s["id"], s["intro"]) for s in secs if s["intro"]]
    missing = sorted({pid for pid, sec, txt in pieces
                      for sent in sentences(txt) if sent not in text_by_section.get(sec, "")})

    return {
        "c1_provision_text_missing": missing,
        "c1_sections_without_chunk": sorted({s["id"] for s in secs} - {c["parent_section"] for c in c1}),
        "c1_over_max_tokens": [c["chunk_id"] for c in c1 if c["n_tokens"] > MAX_TOKENS],
        "c0_sections_without_chunk": sorted({s["id"] for s in secs} - {x for c in c0 for x in c["sections"]}),
        "c0_chunks_spanning_2plus_sections": sum(len(c["sections"]) > 1 for c in c0),
        "c1_chunks_with_lead_in": sum(c["has_lead_in"] for c in c1),
        "c1_merged_chunks": sum(len(c["provision_ids"]) > 1 for c in c1),
    }


def main():
    secs, provs = load()
    c0 = build_c0(secs)
    c1 = build_c1(secs, provs)
    for name, rows in (("chunks_c0_fixed.jsonl", c0), ("chunks_c1_section.jsonl", c1)):
        with open(PROC / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "tokenizer": TOKENIZER,
        "settings": {"C0_WINDOW": C0_WINDOW, "C0_OVERLAP": C0_OVERLAP, "MAX_TOKENS": MAX_TOKENS,
                     "MIN_TOKENS": MIN_TOKENS, "LEAD_MAX": LEAD_MAX},
        "C0_fixed": describe(c0),
        "C1_section": describe(c1),
        "checks": checks(secs, provs, c0, c1),
    }
    with open(PROC / "chunk_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
