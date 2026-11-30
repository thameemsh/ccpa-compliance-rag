"""Parse the CCPA statute and regulations PDFs into structured JSONL.

Outputs (in data/processed/):
  sections.jsonl    one record per section (e.g. 1798.105, 7001), full text
  provisions.jsonl  one record per subdivision at any depth (e.g. 1798.105(c)(1))
  parse_report.json counts and anything suspicious, for manual checking

How it works:
  1. Read each PDF's table of contents to get the expected list of sections,
     their titles and (for the regulations) their articles.
  2. Walk the body text line by line, dropping page headers ("Page 3 of 66",
     "CPPA"). Find each expected section heading *in order*, so cross-reference
     lines like "1798.121." that wrap onto a new line are not mistaken for headings.
  3. Inside each section, detect subdivision markers (a), (1), (A), (i), (I) at the
     start of a line. A stack of open levels checks each marker against the
     previous one (e.g. (c) must follow (b)). Ambiguous markers such as (i),
     which can be a letter after (h) or a roman numeral, are resolved by looking
     at the next marker.
  4. Regulations end each section with "Note: Authority cited ...". That goes into
     a separate `note` field, not the legal text.

Usage:  python src/parse_corpus.py
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

DOCS = {
    "statute": {
        "file": RAW / "ccpa_statute_2026.pdf",
        "source_url": "https://cppa.ca.gov/pdf/20260101_ccpa_statute.pdf",
        "effective": "2026-01-01",
        "cite_prefix": "Cal. Civ. Code §",
        "header_patterns": [r"^Page \d+ of \d+$"],
        # 3+ dots: one TOC entry ("...and to Whom... 7") has a short leader.
        "toc_entry": r"(1798\.\d+(?:\.\d+)?)\.\s*(.*?)\s*\.{3,}\s*(\d+)",
        "heading": r"^(1798\.\d+(?:\.\d+)?)\.(?:\s+(.*))?$",
    },
    "regulations": {
        "file": RAW / "ccpa_regulations_2026.pdf",
        "source_url": "https://cppa.ca.gov/regulations/pdf/ccpa_statute_eff_20260101.pdf",
        "effective": "2026-01-01",
        "cite_prefix": "Cal. Code Regs. tit. 11, §",
        "header_patterns": [r"^Page \d+ of \d+$", r"^CPPA$"],
        "toc_entry": r"§\s*(7\d{3})\.\s*(.*?)\s*\.{3,}\s*(\d+)",
        "heading": r"^§\s*(7\d{3})\.(?:\s+(.*))?$",
    },
}

DOT_LEADER = re.compile(r"\.{4,}\s*\d+\s*$")
# Statute page-bottom footnote attached to dollar amounts marked "*" (e.g. "$750)*").
# PDF text extraction can drop it into the middle of a sentence, so we remove it
# from the text and keep it in a separate `footnote` field instead.
FOOTNOTE = re.compile(r"^\* Pursuant to Civil Code § 1798\.199\.95\(d\).*$")
FOOTNOTE_TEXT = (
    "* Pursuant to Civil Code § 1798.199.95(d), this monetary amount has been updated. "
    "Please see updated amount."
)
ARTICLE_TOC = re.compile(r"ARTICLE\s+(\d+)\.\s+(.*?)\s*\.{4,}\s*(\d+)", re.S)
ARTICLE_LINE = re.compile(r"^ARTICLE\s+(\d+)\.")
# One or more markers at the start of a line: "(a)", "(ad) (1)", "(a)(1)".
MARKER_TOKEN = r"\((?:[A-Za-z]{1,3}|\d{1,2})\)"
MARKER_LINE = re.compile(rf"^((?:{MARKER_TOKEN}\s*)+?)(?:\s+(.*))?$")
TOKEN_RE = re.compile(r"\(([A-Za-z]{1,3}|\d{1,2})\)")
# A marker-looking line is really a wrapped cross-reference if the previous line
# ends with one of these words ("... subdivision" / "(a) of Section 1798.185").
REFERENCE_NOUNS = re.compile(
    r"\b(subdivisions?|paragraphs?|subparagraphs?|sections?|subsections?|clauses?|subclauses?)\s*$",
    re.I,
)
REFERENCE_FOLLOWERS = {"of", "and", "or", "through", "to"}

ROMAN = {
    "i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8,
    "ix": 9, "x": 10, "xi": 11, "xii": 12, "xiii": 13, "xiv": 14, "xv": 15,
}


def norm(s: str) -> str:
    """Collapse whitespace."""
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------
# Subdivision marker logic
# --------------------------------------------------------------------------

def marker_types(tok: str) -> list[str]:
    """All the outline levels a marker token could belong to."""
    if tok.isdigit():
        return ["digit"]
    types = []
    if tok.islower():
        types.append("lower")
        if tok in ROMAN:
            types.append("lroman")
    elif tok.isupper():
        types.append("upper")
        if tok.lower() in ROMAN:
            types.append("uroman")
    return types


FIRST = {"lower": "a", "digit": "1", "upper": "A", "lroman": "i", "uroman": "I"}


def letter_successors(prev: str) -> set[str]:
    """Next letter marker. Handles both styles found in the corpus:
    statute: ... z, aa, ab, ac ...      regulations: ... z, aa, bb, cc ... zz, aaa, bbb
    """
    lower = prev.islower()
    p = prev.lower()
    out = set()
    if len(set(p)) == 1:                      # a, z, aa, zz, aaa
        c = p[0]
        out.add(chr(ord(c) + 1) * len(p) if c != "z" else "a" * (len(p) + 1))
    if len(p) >= 2 and p[-1] != "z":          # aa -> ab, ah -> ai
        out.add(p[:-1] + chr(ord(p[-1]) + 1))
    return out if lower else {s.upper() for s in out}


def is_successor(prev: str, cur: str, typ: str) -> bool:
    if typ == "digit":
        return int(cur) == int(prev) + 1
    if typ in ("lroman", "uroman"):
        return ROMAN.get(cur.lower(), 0) == ROMAN.get(prev.lower(), -9) + 1
    return cur in letter_successors(prev)


@dataclass
class Level:
    typ: str
    tok: str


def marker_options(stack: list[Level], tok: str) -> list[tuple[int, str]]:
    """Ways `tok` can be placed: (stack depth after placement - 1, type).
    Either it continues an open level (sibling) or it opens a new, deeper level."""
    opts = []
    open_types = {lv.typ for lv in stack}
    for typ in marker_types(tok):
        for k in range(len(stack) - 1, -1, -1):
            if stack[k].typ == typ and is_successor(stack[k].tok, tok, typ):
                opts.append((k, typ))
                break
        if tok == FIRST[typ] and typ not in open_types:
            opts.append((len(stack), typ))
    return opts


def apply_option(stack: list[Level], opt: tuple[int, str], tok: str) -> list[Level]:
    k, typ = opt
    return stack[:k] + [Level(typ, tok)]


def choose_option(stack, tok, opts, next_tok):
    """Pick among ambiguous placements by checking which one lets the next
    marker continue naturally."""
    if len(opts) == 1:
        return opts[0]

    def score(opt):
        new = apply_option(stack, opt, tok)
        # Continuing an open level (e.g. letter (i) after (h)) beats opening a
        # new one (roman (i)) when the next marker can't tell them apart, or
        # when (i) is the last marker in the section (e.g. 7012(i)).
        continues = opt[0] < len(stack)
        if next_tok is None:
            return (0, 0, continues, opt[0])
        nxt = marker_options(new, next_tok)
        fits = bool(nxt)
        sibling_or_child = any(k >= len(new) - 1 for k, _ in nxt)
        return (fits, sibling_or_child, continues, opt[0])

    return max(opts, key=score)


# --------------------------------------------------------------------------
# PDF reading
# --------------------------------------------------------------------------

@dataclass
class Line:
    text: str
    page: int  # 1-based


def read_lines(path: Path, header_patterns: list[str]) -> list[Line]:
    headers = [re.compile(p) for p in header_patterns]
    lines = []
    with pymupdf.open(path) as doc:
        for pno, page in enumerate(doc, start=1):
            for raw in page.get_text().split("\n"):
                t = raw.strip()
                if not t or any(h.match(t) for h in headers) or FOOTNOTE.match(t):
                    continue
                lines.append(Line(t, pno))
    return lines


def split_toc(lines: list[Line]) -> tuple[list[Line], list[Line]]:
    """TOC = everything up to the last line with a dot leader ("...... 58")."""
    last = max(i for i, ln in enumerate(lines) if DOT_LEADER.search(ln.text))
    return lines[: last + 1], lines[last + 1:]


@dataclass
class Section:
    sid: str
    title: str
    toc_page: int
    article: str | None = None
    start: int | None = None       # index of first body line (after heading)
    heading_idx: int | None = None
    page_start: int | None = None
    page_end: int | None = None
    body: list[Line] = field(default_factory=list)


def parse_toc(toc_lines: list[Line], cfg) -> tuple[list[Section], dict[str, str]]:
    toc_text = norm(" ".join(ln.text for ln in toc_lines))
    sections = []
    for m in re.finditer(cfg["toc_entry"], toc_text):
        sections.append(Section(m.group(1), norm(m.group(2)), int(m.group(3))))
    articles = {}
    for m in ARTICLE_TOC.finditer(toc_text):
        articles[m.group(1)] = norm(m.group(2))
    # Assign each section to the article whose TOC entry precedes it.
    if articles:
        positions = sorted(
            [(m.start(), "A", m.group(1)) for m in ARTICLE_TOC.finditer(toc_text)]
            + [(m.start(), "S", m.group(1)) for m in re.finditer(cfg["toc_entry"], toc_text)]
        )
        current, by_sid = None, {}
        for _, kind, val in positions:
            if kind == "A":
                current = val
            else:
                by_sid[val] = current
        for s in sections:
            s.article = by_sid.get(s.sid)
    return sections, articles


def locate_sections(body: list[Line], sections: list[Section], cfg, report) -> None:
    """Find each section heading in order. A heading must (1) match the expected
    section number, (2) have text matching the TOC title (or be empty if the TOC
    title is empty), and (3) not follow a line ending in 'Section'/'and'/',' etc."""
    heading_re = re.compile(cfg["heading"])
    i = 0
    for s in sections:
        found = False
        search_from = i
        while i < len(body):
            m = heading_re.match(body[i].text)
            if m and m.group(1) == s.sid:
                rest = norm(m.group(2) or "")
                prev = body[i - 1].text if i > 0 else ""
                wrapped_ref = bool(re.search(r"(Section|Sections|and|or|,|through)\s*$", prev))
                title_ok = (rest == "" and s.title == "") or (
                    s.title and rest and norm(s.title).startswith(rest[: max(5, len(rest) - 2)])
                )
                if title_ok and not wrapped_ref:
                    # Consume heading continuation lines until the title is complete.
                    heading = rest
                    j = i + 1
                    while s.title and len(norm(heading)) < len(norm(s.title)) - 1 and j < len(body):
                        heading = norm(heading + " " + body[j].text)
                        j += 1
                    # Prefer the body heading's wording: the TOC regex can drop a
                    # final period that touches the dot leader (e.g. 7123).
                    if heading.startswith(s.title) and len(heading) <= len(s.title) + 2:
                        s.title = heading
                    s.heading_idx, s.start, s.page_start = i, j, body[i].page
                    i = j
                    found = True
                    break
            i += 1
        if not found:
            report["missing_sections"].append(s.sid)
            i = search_from  # don't let one missed heading swallow the rest

    located = [s for s in sections if s.start is not None]
    for a, b in zip(located, located[1:] + [None]):
        end = b.heading_idx if b else len(body)
        a.body = body[a.start:end]


def strip_articles_and_note(sec: Section, articles: dict[str, str]):
    """Remove ARTICLE heading lines (they sit between sections) and split off the
    'Note: Authority cited ...' block at the end of regulation sections."""
    lines, note_lines, in_note = [], [], False
    # Last page of the section's own content, including its Note (which can sit
    # alone on the final page, e.g. 7003) but excluding the next ARTICLE heading.
    sec.page_end = sec.page_start
    k = 0
    while k < len(sec.body):
        ln = sec.body[k]
        am = ARTICLE_LINE.match(ln.text)
        if am and am.group(1) in articles:
            title = articles[am.group(1)]
            acc = norm(ln.text)
            k += 1
            while k < len(sec.body) and len(acc) < len(f"ARTICLE {am.group(1)}. {title}") - 1:
                acc = norm(acc + " " + sec.body[k].text)
                k += 1
            continue
        if ln.text.startswith("Note:"):
            in_note = True
        (note_lines if in_note else lines).append(ln)
        sec.page_end = max(sec.page_end, ln.page)
        k += 1
    sec.body = lines
    return norm(" ".join(n.text for n in note_lines)) or None


def parse_provisions(sec: Section, report) -> tuple[str, list[dict]]:
    """Split a section body into intro text + nested provisions."""
    lines = sec.body
    # Candidate markers (syntactic filter only), flattened so a line like
    # "(ad) (1)" yields two candidates in order.
    cands = []  # (line index, token)
    rest_of = {}  # line index -> text after the markers
    for idx, ln in enumerate(lines):
        m = MARKER_LINE.match(ln.text)
        if not m:
            continue
        toks, rest = TOKEN_RE.findall(m.group(1)), (m.group(2) or "")
        first_word = rest.split(" ", 1)[0] if rest else ""
        prev = lines[idx - 1].text if idx > 0 else ""
        # Wrapped cross-reference: "...subdivision\n(a) of Section 1798.185".
        # Only lowercase followers count: "(1)  To perform ..." is a real item.
        if first_word in REFERENCE_FOLLOWERS or REFERENCE_NOUNS.search(prev):
            report["rejected_markers"].append(
                {"section": sec.sid, "page": ln.page, "line": ln.text[:80], "why": "cross-reference"}
            )
            continue
        if not all(marker_types(t) for t in toks):
            continue
        rest_of[idx] = rest
        cands += [(idx, t) for t in toks]

    stack: list[Level] = []
    intro, provisions, current = [], [], None
    accepted_at: dict[int, list[list[str]]] = {}
    for n, (idx, tok) in enumerate(cands):
        opts = marker_options(stack, tok)
        if not opts:
            report["rejected_markers"].append(
                {"section": sec.sid, "page": lines[idx].page, "line": lines[idx].text[:80],
                 "why": f"out of sequence after {''.join(f'({l.tok})' for l in stack) or 'start'}"}
            )
            continue
        next_tok = cands[n + 1][1] if n + 1 < len(cands) else None
        opt = choose_option(stack, tok, opts, next_tok)
        if len(opts) > 1:
            report["ambiguous_resolved"].append(
                {"section": sec.sid, "marker": f"({tok})", "chosen": opt[1], "page": lines[idx].page}
            )
        stack = apply_option(stack, opt, tok)
        accepted_at.setdefault(idx, []).append([lv.tok for lv in stack])

    for idx, ln in enumerate(lines):
        if idx in accepted_at:
            # A line can open several provisions ("(ad) (1) text"): the text
            # after the markers belongs to the last (deepest) one.
            for path in accepted_at[idx]:
                current = {"path": path, "marker": f"({path[-1]})", "page": ln.page, "lines": []}
                provisions.append(current)
            if rest_of[idx]:
                current["lines"].append(rest_of[idx])
        elif current is None:
            intro.append(ln.text)
        else:
            current["lines"].append(ln.text)

    return norm(" ".join(intro)), provisions


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def build(doc_key: str, cfg: dict, report: dict) -> tuple[list[dict], list[dict]]:
    rep = report[doc_key] = {
        "missing_sections": [], "rejected_markers": [], "ambiguous_resolved": [],
        "duplicate_ids": [], "empty_sections": [],
    }
    lines = read_lines(cfg["file"], cfg["header_patterns"])
    toc, body = split_toc(lines)
    sections, articles = parse_toc(toc, cfg)
    rep["toc_sections"] = len(sections)
    rep["toc_articles"] = len(articles)
    locate_sections(body, sections, cfg, rep)

    sec_records, prov_records, seen = [], [], set()
    for s in sections:
        if s.start is None:
            continue
        note = strip_articles_and_note(s, articles)
        intro, provs = parse_provisions(s, rep)
        cite = f"{cfg['cite_prefix']} {s.sid}"
        common = {
            "doc": doc_key,
            "section": s.sid,
            "section_title": s.title or None,
            "article": f"Article {s.article}. {articles[s.article]}" if s.article else None,
            "effective": cfg["effective"],
            "source_url": cfg["source_url"],
        }

        # Provision records with own text and full text (own + descendants).
        built = []
        for p in provs:
            pid = s.sid + "".join(f"({t})" for t in p["path"])
            if pid in seen:
                rep["duplicate_ids"].append(pid)
            seen.add(pid)
            built.append({
                "id": pid,
                "parent_id": s.sid + "".join(f"({t})" for t in p["path"][:-1]),
                "depth": len(p["path"]),
                "marker": p["marker"],
                "page": p["page"],
                "text": norm(" ".join(p["lines"])),
            })
        for i, b in enumerate(built):
            parts = [f"{b['marker']} {b['text']}".strip()]
            for c in built[i + 1:]:
                if c["depth"] <= b["depth"]:
                    break
                parts.append(f"{c['marker']} {c['text']}".strip())
            b["full_text"] = "\n".join(parts)
            prov_records.append({**b, "cite": f"{cfg['cite_prefix']} {b['id']}", **common})

        # Section record: structured text, one provision per line, indented by depth.
        body_lines = ([intro] if intro else []) + [
            "  " * (b["depth"] - 1) + f"{b['marker']} {b['text']}".strip() for b in built
        ]
        text = "\n".join(body_lines)
        if not text.strip():
            rep["empty_sections"].append(s.sid)
        sec_records.append({
            "id": s.sid,
            "cite": cite,
            "title": s.title or None,
            "page_start": s.page_start,
            "page_end": s.page_end,
            "intro": intro or None,
            "text": text,
            "note": note,
            # Statute amounts marked "*" were later updated (see the PDF footnote).
            "footnote": FOOTNOTE_TEXT if doc_key == "statute" and re.search(r"\d\)?\*", text) else None,
            "n_provisions": len(built),
            "n_words": len(text.split()),
            **{k: v for k, v in common.items() if k not in ("section", "section_title")},
        })
    rep["sections_parsed"] = len(sec_records)
    rep["provisions_parsed"] = sum(1 for p in prov_records if p["doc"] == doc_key)
    return sec_records, prov_records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report, all_secs, all_provs = {}, [], []
    for key, cfg in DOCS.items():
        secs, provs = build(key, cfg, report)
        all_secs += secs
        all_provs += provs

    with open(OUT / "sections.jsonl", "w", encoding="utf-8") as f:
        for r in all_secs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT / "provisions.jsonl", "w", encoding="utf-8") as f:
        for r in all_provs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT / "parse_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    for key, rep in report.items():
        print(f"[{key}] TOC sections: {rep['toc_sections']} | parsed: {rep['sections_parsed']} | "
              f"provisions: {rep['provisions_parsed']} | missing: {rep['missing_sections']} | "
              f"empty: {rep['empty_sections']} | duplicate ids: {len(rep['duplicate_ids'])} | "
              f"rejected marker lines: {len(rep['rejected_markers'])} | "
              f"ambiguous resolved: {len(rep['ambiguous_resolved'])}")


if __name__ == "__main__":
    main()
