# Evaluation Question Guide

How we write, label and review the questions in `eval/`. The questions are the ground truth for every metric. A wrong gold label lowers every condition's score, and nothing downstream will flag it.

## Files

| File | Purpose |
|---|---|
| `dev_questions.csv` | 41 **dev** questions: drafted by Claude, reviewed by Thameem and Vishal (split; see `reviewed_by`), cross-checked by ChatGPT and two independent Claude agents (2026-12-06). All rows are `reviewed`; the `[Claude …]` / `[Round …]` tags in `reviewer_note` are kept as history of what changed. Used to develop and tune the pipeline (thresholds, decline classifier). |
| `test_questions.csv` | 80 **test** questions, AI-assisted generation (drafted with ChatGPT from official FAQs and law-firm guidance, reviewed by Thameem; sources in `test_question_research_map.csv`). Run once at the end. Nobody tunes anything on them. |

## Columns

| Column | Meaning |
|---|---|
| `qid` | `dev-001`, … / `test-001`, … |
| `question` | Plain everyday wording. **Don't copy statute phrasing**, or retrieval looks better than it is. |
| `answerable` | `yes` / `no` |
| `type` | answerable: `direct_lookup`, `exception`, `negation`, `definition`, `multi_section`, `new_2026`, `footnote_amount`; unanswerable: `other_law`, `nonexistent_provision`, `company_specific`, `fact_not_in_corpus`, `future_event`, `case_law`, `legal_judgment` |
| `gold_sections` | Every section that contributes **something unique** to the reference answer, statute and regulations, separated by `;`. Gold sections are **complementary**: all are needed for a complete answer. A section that only restates another gold section goes in `check_also`. Scored by Recall@5 (primary), Hit Rate@5 and citation precision. |
| `gold_provisions` | The specific subsections that hold the answer. Used for the stricter, secondary scores. |
| `check_also` | Sections that are related but not part of the gold answer. Reviewers decide whether any should be promoted to gold. For unanswerable questions, these are the "tempting" sections retrieval will probably find. |
| `expected_behavior` | `answer`, `answer_with_caveat` (e.g. inflation-adjusted `*` amounts), or `decline` |
| `reference_answer` | What a correct answer must contain, written from the corpus text only. |
| `reviewer_note` | Open questions for the reviewer. Delete the note once it's resolved. |
| `status` | `draft` → `reviewed` → `final` |
| `reviewed_by` | Initials of everyone who checked the row. |

> **Editing the CSV:** Excel and Numbers turn section ids into numbers and drop trailing zeros (`1798.140` → `1798.14`), and saving an old open copy overwrites newer changes. Edit in a text editor or VS Code, or in Google Sheets with every column set to plain text, and re-open the file from disk before editing.

## How to review a row (about 3 minutes each)

1. **Read the question.** Would a real person ask it this way? Reword it if it sounds like the statute.
2. **Open the gold provisions** in `data/processed/provisions.jsonl` (or the PDF) and check the reference answer against the text. Is anything wrong or missing?
3. **Check that `gold_sections` is complete.** Is there another section, especially in the regulations, that also answers it? A quick check is to search the question in the indexes (`src/indexing.py` helpers) and look at the top 10.
4. **For unanswerable questions:** make sure the corpus really doesn't answer it. If it partly does, change the row to answerable or reword the question.
5. Resolve `reviewer_note`, then set `status` = `reviewed` and add your initials.

**Double-labelling: skipped (2026-12-06).** The plan was for both of us to label the same 20 rows independently and report agreement. Instead, the rows were split between us (Thameem: 23 rows, Vishal: 18 rows; see `reviewed_by`), with AI cross-checks (ChatGPT and two independent Claude agents; see `dev_review_log.csv`). The report lists this as a limitation.

## Rules
- **Never edit test questions after seeing system outputs on them.**
- Amounts marked `*` in the statute are inflation-adjusted, and the current figures aren't in the corpus. Questions about them expect `answer_with_caveat`.
- **False-premise questions** (e.g. "Which part of the CCPA says I must store data in California?") expect `decline`. A response counts as a correct decline if it says the provided text contains no such requirement, without inventing a section and without claiming what other laws require. Word them naturally, the way a real user with the wrong idea would ask.
- **Gold vs check_also:** a section is gold only if it directly answers the question **and** the reference answer needs something unique from it. Two kinds go in `check_also` instead:
  - **Restatements:** e.g. 1798.145(h)(1) repeats the 90-day extension already given by 7021(b) and 1798.130(a)(2)(A) (dev-001).
  - **Indirect sections:** e.g. § 1798.199.95, which adjusts amounts that the cited text already marks as adjusted, unless the question is about that section's content itself (dev-041).
- **Why this matters for scoring:** because gold sections are complementary, **Recall@5** (share of gold sections retrieved) measures how complete the evidence is, and **Hit Rate@5** (at least one gold section retrieved) measures whether any evidence was found. Listing restatements as gold would count a correct retrieval as a partial miss.
- Aim for the plan's overall mix of about 30% unanswerable, about 25% new-in-2026 topics, and several exception/negation questions.
