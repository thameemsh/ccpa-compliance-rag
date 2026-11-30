# Evaluation Question Guide

How we write, label and review the questions in `eval/`. The questions are the ground truth for every metric. A wrong gold label lowers every condition's score, and nothing downstream will flag it.

## Files

| File | Purpose |
|---|---|
| `dev_questions_draft.csv` | 40 **dev** questions drafted by Claude from the corpus, **to be reviewed by both of us**. Used to develop and tune the pipeline (thresholds, decline classifier). |
| `test_questions.csv` *(to do)* | ~80 **test** questions written **by us**, not drafted by an LLM. Run once at the end. Nobody tunes anything on them. |

## Columns

| Column | Meaning |
|---|---|
| `qid` | `dev-001`, … / `test-001`, … |
| `question` | Plain everyday wording. **Don't copy statute phrasing**, or retrieval looks better than it is. |
| `answerable` | `yes` / `no` |
| `type` | answerable: `direct_lookup`, `exception`, `negation`, `definition`, `multi_section`, `new_2026`, `footnote_amount`; unanswerable: `other_law`, `nonexistent_provision`, `company_specific`, `fact_not_in_corpus`, `future_event`, `case_law`, `legal_judgment` |
| `gold_sections` | **Every** section that answers the question, statute and regulations, separated by `;`. Scored by Recall@5 and citation precision. |
| `gold_provisions` | The specific subsections that hold the answer. Used for the stricter, secondary scores. |
| `check_also` | Sections that are related but not part of the gold answer. Reviewers decide whether any should be promoted to gold. For unanswerable questions, these are the "tempting" sections retrieval will probably find. |
| `expected_behavior` | `answer`, `answer_with_caveat` (e.g. inflation-adjusted `*` amounts), or `decline` |
| `reference_answer` | What a correct answer must contain, written from the corpus text only. |
| `reviewer_note` | Open questions for the reviewer. Delete the note once it's resolved. |
| `status` | `draft` → `reviewed` → `final` |
| `reviewed_by` | Initials of everyone who checked the row. |

## How to review a row (about 3 minutes each)

1. **Read the question.** Would a real person ask it this way? Reword it if it sounds like the statute.
2. **Open the gold provisions** in `data/processed/provisions.jsonl` (or the PDF) and check the reference answer against the text. Is anything wrong or missing?
3. **Check that `gold_sections` is complete.** Is there another section, especially in the regulations, that also answers it? A quick check is to search the question in the indexes (`src/indexing.py` helpers) and look at the top 10.
4. **For unanswerable questions:** make sure the corpus really doesn't answer it. If it partly does, change the row to answerable or reword the question.
5. Resolve `reviewer_note`, then set `status` = `reviewed` and add your initials.

**Double-labelling:** both of us review the same 20 rows on our own, and we compare our gold sections. Agreement on those rows goes in the report as label quality.

## Rules
- **Never edit test questions after seeing system outputs on them.**
- Amounts marked `*` in the statute are inflation-adjusted, and the current figures aren't in the corpus. Questions about them expect `answer_with_caveat`.
- Aim for the plan's overall mix of about 30% unanswerable, about 25% new-in-2026 topics, and several exception/negation questions.
