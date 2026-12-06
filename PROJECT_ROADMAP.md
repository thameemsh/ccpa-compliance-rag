# Project Roadmap: every step of the CCPA RAG project

This file lists every step of the project, in order. For each step it explains:
- **Concept:** what this step is in *any* RAG system, and why it exists.
- **Our version:** what we chose for this project. The full reasoning and the options we didn't use are in `Design_Decisions_Log.md`.
- **Try it:** a command or file to look at so you can see the step working yourself.

- **Files:** where the code and outputs for that step live. All paths are relative to the project folder (`Final Project/`). Paths marked *(planned)* don't exist yet.

Status: ✅ done · 🔶 in progress · ⬜ not started · 👤 needs a human (us), not code

---

## Where everything lives

```
Final Project/
├── PROJECT_ROADMAP.md            ← this file
├── Design_Decisions_Log.md       ← what we chose at each step and why, plus rejected options
├── README.md                     ← setup instructions
├── requirements.txt              ← exact package versions
├── .env.example                  ← template for API keys (committed)
├── .env                          ← your real API keys (git-ignored, never committed)
├── data/
│   ├── raw/                      ← Phase 1.1: the two source PDFs + SOURCES.md
│   ├── processed/                ← Phase 1.2–1.3: parsed sections, provisions, chunks (.jsonl)
│   └── index/                    ← Phase 2: FAISS + BM25 indexes (git-ignored; rebuild with src/indexing.py)
│       ├── c0/                   ←   indexes for the fixed-size chunks
│       └── c1/                   ←   indexes for the section-aware chunks
├── src/                          ← all pipeline code
│   ├── parse_corpus.py           ← Step 1.2
│   ├── chunk_corpus.py           ← Step 1.3
│   ├── indexing.py               ← Steps 2.1–2.2
│   └── generate.py               ← Steps 4.1–4.5 (retrieval + prompt + LLM call)
├── eval/                         ← Phase 3 and scoring scripts
│   ├── dev_questions.csv         ← Step 3.1 (the 41 dev questions)
│   └── QUESTION_GUIDE.md         ← how to review/write questions
└── results/                      ← saved outputs of every run
    └── c0/dev_v1_run1.jsonl …    ← Steps 4.3–4.4: pilot answers for prompts v1, v2, v3
```

---

## The big picture: what a RAG system is

A RAG (retrieval-augmented generation) system answers questions in two stages: first it **finds** the relevant text, then it asks an LLM to **answer using only that text**. That's how we get answers grounded in the real law, with citations, instead of whatever the LLM remembers.

Every RAG project has three parts:

```
OFFLINE (done once)              ONLINE (for every question)            EVALUATION
--------------------             ---------------------------            ----------
documents                        question                               question set with gold answers
  → parse into clean text          → retrieve the top passages            → run every condition (C0–C6)
  → split into chunks              → (rerank them)                        → score retrieval, answers,
  → embed + index chunks           → build the prompt with passages          citations, declines
                                   → LLM writes a cited answer            → compare conditions with
                                   → (verify the answer / decline)           confidence intervals
```

What makes our project a *study* rather than just an app is that we build the online part **one component at a time** (C0 → C6) and measure what each component adds. The next section summarises the seven conditions.

---

## The seven conditions (C0–C6) at a glance

A **condition** is one complete version of the system. Each condition is **the previous one plus exactly one new component**, so the difference between C*n* and C*n−1* measures that component alone. This design is called an **ablation ladder**.

**What stays the same in every condition:** the documents, the question set, the answering LLM (Claude Haiku 5.5), the prompt, and the number of passages given to the LLM (5).

```
C0 ──+ section chunks──▶ C1 ──+ BM25 + RRF──▶ C2 ──+ reranker──▶ C3 ──+ parent sections──▶ C4 ──+ NLI check──▶ C5 ──+ decline classifier──▶ C6
└──────────────────────── retrieval & context ────────────────────────────────┘   └──────── checks on C4's answers ────────┘
                 (each of C0–C4 makes its own LLM calls)                               (no new LLM calls)
```

| | Name | What it adds | Chunks searched | How the 5 passages are chosen | What the LLM sees | Problem it targets | Possible downside | Status |
|---|---|---|---|---|---|---|---|---|
| **C0** | Baseline | — | C0: fixed 400-token windows, 50 overlap (238 chunks) | Dense search, top 5 | 5 chunks, ~2,000 tokens | — (the typical tutorial setup we compare against) | Windows cut through rules and mix sections; misses exact terms | ✅ built, 🔶 piloted |
| **C1** | Section-aware chunks | Chunks follow the law's sections/subsections, with a header and parent sentence | C1: section-aware (883 chunks) | Dense search, top 5 | 5 chunks, ~600 tokens | Chunks that cut a rule in half; imprecise citations | Smaller chunks give the LLM less context | ⬜ index built, run not yet |
| **C2** | Hybrid search | Keyword search (BM25) merged with dense search by RRF | C1 | Dense top 30 + BM25 top 30 → RRF → top 5 | 5 chunks, ~600 tokens | Exact terms and section numbers that dense search blurs | A chunk found by only one search can drop out (see Step 6.2) | ⬜ |
| **C3** | Reranking | Cross-encoder `bge-reranker-base` re-scores candidates | C1 | C2's 30 fused candidates → reranker → top 5 | 5 chunks, ~600 tokens | Right chunk retrieved but ranked too low | Slower (runs locally, ~seconds per question) | ⬜ |
| **C4** | Parent-section expansion | Each top chunk is replaced by its full parent section (capped near 1,500 tokens) | C1 | Same as C3 | Up to 5 sections, up to ~7,500 tokens | Exceptions or conditions sitting in a sibling subsection | More text means more noise for the LLM | ⬜ |
| **C5** | NLI verification | Each answer sentence is checked against its cited passage; unsupported sentences are removed | — | Same as C4 (reuses C4's saved answers) | Same as C4 | Hallucinated or unsupported claims | May remove correct sentences that paraphrase the law | ⬜ |
| **C6** | Decline classifier | Logistic regression decides "answer" vs "decline" from retrieval and NLI signals | — | Same as C4 | Same as C4 | Answering questions the documents don't cover | May wrongly decline answerable questions | ⬜ |

**Which comparison answers which question:**

| Comparison | What it tells us |
|---|---|
| C1 vs C0 | Does chunking by legal structure beat fixed-size chunks? |
| C2 vs C1 | Does adding keyword search help? |
| C3 vs C2 | Does reranking put the right passages in the top 5? |
| C4 vs C3 | Does giving the LLM whole sections improve answers? |
| C5 vs C4 | Does the NLI check remove unsupported claims (and at what cost)? |
| C6 vs C5 | Does the classifier decline the right questions? |
| **C6 vs C0** | **The headline: how much better is the full pipeline than the baseline?** |

**Which metrics move where:** C0–C3 mainly change **retrieval** metrics (Recall@5, Hit Rate@5, MRR), and through them answer quality. C4 mainly changes **answer correctness and completeness**. C5 mainly changes **unsupported claims and citation precision**. C6 mainly changes **decline precision/recall**.

---

## Phase 0 — Setup

### ✅ Step 0.1 — Repository and environment
- **Concept:** version control and a pinned environment, so results can be reproduced by anyone, including the professor.
- **Our version:** public GitHub repo (https://github.com/thameemsh/ccpa-compliance-rag), Python `.venv`, exact versions in `requirements.txt`, API keys in `.env` (git-ignored, never committed).
- **Files:** `requirements.txt`, `README.md`, `.gitignore`, `.env.example`, `.venv/` (the installed packages; git-ignored).
- **Try it:** `cat requirements.txt` and `git log --oneline`.

### ✅ Step 0.2 — API keys
- **Concept:** the LLM runs on the provider's servers; our code sends requests with a secret key and pays per token.
- **Our version:** Anthropic key for the answering model (Claude Haiku 5.5) and OpenAI key for the judge (GPT-6.2 Sol). They come from different model families so the judge isn't grading its own family's answers.
- **Files:** `.env` (your keys; hidden in Finder, press ⌘⇧. to show it) and `.env.example` (the template). The code loads `.env` in `get_client()` in `src/generate.py`.

---

## Phase 1 — Data (offline)

### ✅ Step 1.1 — Collect the source documents
- **Concept:** a RAG system can only be as good as its documents. Decide exactly what the system is allowed to answer from, and record where it came from.
- **Our version:** the CCPA statute and the CCPA regulations, both effective 2026-01-01, downloaded from cppa.ca.gov, with SHA-256 hashes so we can prove the files didn't change.
- **Files:** `data/raw/ccpa_statute_2026.pdf`, `data/raw/ccpa_regulations_2026.pdf`, `data/raw/SOURCES.md` (URLs, dates, hashes).
- **Try it:** open `data/raw/SOURCES.md`.

### ✅ Step 1.2 — Parse the PDFs into clean, structured text
- **Concept:** PDFs contain page headers, footers, page numbers and line breaks in odd places. Parsing removes the noise and keeps the structure (sections, subsections), because good chunks and good citations both depend on it.
- **Our version:** `src/parse_corpus.py` → `sections.jsonl` (107 sections) and `provisions.jsonl` (1,458 subsections like `1798.105(d)(2)`). An independent agent rebuilt the parse and agreed on 1,450 of 1,458.
- **Files:** code `src/parse_corpus.py`; outputs `data/processed/sections.jsonl`, `data/processed/provisions.jsonl`, `data/processed/parse_report.json` (counts and checks).
- **Try it:** `python src/parse_corpus.py`, then open `data/processed/parse_report.json`.

### ✅ Step 1.3 — Chunking
- **Concept:** whole documents are too long to search precisely or to fit many into a prompt, so we split them into chunks. Chunk size is a trade-off: small chunks are precise but lose context; big chunks keep context but add noise.
- **Our version:**
  - **C0:** fixed 400-token windows with 50 tokens of overlap (238 chunks). This is the standard naïve baseline; it ignores the law's structure.
  - **C1:** section-aware chunks that follow subsections and carry the parent sentence (883 chunks, each starting with a header like `CCPA Statute § 1798.105 — …`).
- **Files:** code `src/chunk_corpus.py`; outputs `data/processed/chunks_c0_fixed.jsonl`, `data/processed/chunks_c1_section.jsonl`, `data/processed/chunk_stats.json`.
- **Try it:** `python src/chunk_corpus.py`, then open `data/processed/chunk_stats.json`. Compare one chunk from each file.

---

## Phase 2 — Indexing (offline)

### ✅ Step 2.1 — Dense index (embeddings + FAISS)
- **Concept:** an embedding model turns text into a vector (here 768 numbers) so that texts with similar *meaning* get similar vectors. To search, embed the question and find the closest chunk vectors. This is good at paraphrase ("fix wrong info" ≈ "correct inaccurate information").
- **Our version:** `BAAI/bge-base-en-v1.5`, exact search with FAISS `IndexFlatIP`. Questions get a special prefix; chunks don't.
- **Files:** code `src/indexing.py` (`build`, `search_dense`); outputs `data/index/c0/dense.faiss` and `data/index/c1/dense.faiss`, plus `chunk_ids.json` (row → chunk id) and `manifest.json` (settings) in the same folders. The embedding model itself is downloaded once to `~/.cache/huggingface/`.
- **Try it:** `python src/indexing.py --test`.

### ✅ Step 2.2 — Keyword index (BM25)
- **Concept:** BM25 is classic keyword search: it scores chunks by how many of the question's rare words they contain. It's good at exact terms like section numbers ("1798.120") that embeddings blur.
- **Our version:** `bm25s` with a tokenizer that keeps section numbers whole and keeps legal negation words ("not", "except", "unless").
- **Files:** code `src/indexing.py` (`bm25_tokenize`, `search_bm25`); outputs `data/index/c0/bm25/` and `data/index/c1/bm25/`.
- **Try it:** in the smoke test output, compare dense and BM25 on "What does section 1798.120 say?".

---

## Phase 3 — Evaluation questions (👤 mostly human work)

### ✅ Step 3.1 — Dev questions (41)
- **Concept:** you can't improve what you don't measure. A question set with **gold labels** (which sections contain the answer, plus a reference answer) is the ground truth for every metric. "Dev" questions are the ones we're allowed to look at while tuning.
- **Our version:** `eval/dev_questions.csv`: 41 questions (29 answerable, 12 unanswerable), drafted by Claude, reviewed by Thameem and Vishal (split; see `reviewed_by`), and cross-checked by ChatGPT and two independent Claude agents (2026-12-06). Every change is recorded in `eval/dev_review_log.csv`.
- **Status:** all 41 rows `reviewed` (2026-12-06); the AI-suggested changes were accepted together.
- **Human review:** Thameem reviewed dev-001–014, 027–034 and 041; Vishal reviewed dev-015–026 and 035–040 (recorded in `reviewed_by`).
- **Skipped:** independent double-labelling (both people labelling the same rows). Each row has one human reviewer plus AI cross-checks; reported as a limitation.
- **Files:** `eval/dev_questions.csv` (open in Excel or Google Sheets), `eval/QUESTION_GUIDE.md`. To check a gold label, look the id up in `data/processed/provisions.jsonl` or in the PDFs in `data/raw/`.

### ✅ Step 3.2 — Test questions (80)
- **Concept:** the **test set** is run once at the very end, with nothing tuned on it. That's what makes the final numbers honest.
- **Done (2026-12-06): AI-assisted generation.** Thameem drafted the questions with ChatGPT, using official FAQs (California AG, CPPA) and law-firm guidance as starting points, then reviewed all 80 rows. 56 answerable, 24 unanswerable, 20 on 2026 topics. The original plan (questions written without an LLM) was changed; see the design log, Section 12.
- **Never edit them after seeing system outputs.**
- **Files:** `eval/test_questions.csv` (same columns as the dev file); `eval/test_question_research_map.csv` (per question: topic, source URL, origin, targeted conditions, challenge, gold provisions).

---

## Phase 4 — Baseline C0 (online)

### ✅ Step 4.1 — Retrieval for C0
- **Concept:** for each question, return the top-k chunks. k = 5 is a common default: enough to cover the answer, few enough to keep the prompt focused.
- **Our version:** `retrieve_c0()` in `src/generate.py`: dense search over the C0 index, top 5.
- **Files:** code `src/generate.py` (`retrieve_c0`); reads `data/index/c0/`. The retrieved chunk ids and scores are saved inside each record in `results/c0/`.
- **Try it:** `python src/generate.py --dry-run --limit 3` (free; no API call).

### ✅ Step 4.2 — Prompt and generation
- **Concept:** the prompt tells the LLM to answer **only** from the passages, cite them, and decline when they don't contain the answer. Every condition uses the **same** prompt and model, so any difference comes from the component we changed.
- **Our version:** `SYSTEM_PROMPT` in `src/generate.py`; passages are wrapped in `<passage>` tags with their source and sections; Claude Haiku 5.5 at low effort.
- **Files:** `src/generate.py`: the rules are `SYSTEM_PROMPT` (near the top), the passage formatting is `build_user_message()`, the API call is `generate()`. Model name and settings are the constants `GENERATOR_MODEL`, `EFFORT`, `TOP_K`.

### ✅ Step 4.3 — Pilot (10 questions)
- **Concept:** a pilot is a small, cheap run that checks the model follows the instructions before you spend money on full runs.
- **Result:** the citation format was correct, nothing was invented, and the exact decline sentence was used. Retrieval found a gold section for only 4 of 10 questions, which is the baseline weakness C1–C3 should fix. Cost: $0.007.
- **Files:** `results/c0/dev_v1_run1.jsonl` (one line per question: question, retrieved chunks, answer, model, tokens, time). File names include the prompt version so answers from different prompts never mix.
- **Try it:** open `results/c0/dev_v1_run1.jsonl` and read a record.

### ✅ Step 4.4 — Fix and freeze the prompt
- **Concept:** prompt tuning is allowed on dev data only. Once full runs start, the prompt is frozen, or results across conditions can't be compared.
- **What we did (2026-12-06):** C5 checks each sentence against the passage it cites, so every factual sentence needs its own citation. v1 sometimes put one citation at the end of a paragraph.
  - `v2`: rule 2 now requires a citation on every factual sentence or list item.
  - `v3`: adds a short wrong/right example to rule 2.
  - Factual sentences without a citation on the 10-question pilot: about 4 (v1) → 3 (v2) → 2 (v3). With 10 questions these differences are within noise, so we stopped tuning rather than fit the prompt to the pilot.
- **Frozen: prompt `v3`.** It's used for every condition from now on. The few remaining uncited sentences are handled in C5 (Step 6.5).
- **Lesson:** stop prompt tuning when gains are within noise; more tuning on a small pilot is overfitting.
- **Files:** `SYSTEM_PROMPT` and `PROMPT_VERSION` in `src/generate.py`; pilot outputs `results/c0/dev_v1_run1.jsonl`, `dev_v2_run1.jsonl`, `dev_v3_run1.jsonl`.

### ✅ Step 4.5 — Full C0 dev runs (×2)
- **Concept:** LLM output varies between calls. Running twice shows how big that noise is, so we don't mistake noise for an improvement.
- **To do:** `python src/generate.py` and `python src/generate.py --run 2`.
- **Files:** `results/c0/dev_v3_run1.jsonl` and `results/c0/dev_v3_run2.jsonl` (41 questions each).
- **C0 baseline on dev (2026-12-06):**

  | Metric | Run 1 | Run 2 |
  |---|---|---|
  | Recall@5 (29 answerable) | 0.53 | 0.53 |
  | Hit Rate@5 | 0.72 | 0.72 |
  | MRR | 0.53 | 0.53 |
  | Unanswerable correctly declined | 10/12 | 12/12 |
  | Answerable wrongly declined | 3/29 | 4/29 |
  | Decline F1 | 0.80 | 0.86 |

  - Retrieval is identical across runs (no LLM involved). The LLM's decline decision flipped on 3 of 41 questions (dev-014, dev-035, dev-040), and answer wording differs a lot between runs (median similarity 0.36). **So differences of a few questions between conditions can be noise**, which is why we use paired bootstrap confidence intervals (Step 7.4).
  - Wrong declines (dev-009, dev-011, dev-017) happen when C0 retrieval misses the gold section; the model then honestly says the text doesn't cover it.
  - Cost of both full runs: about $0.05.

---

## Phase 5 — Retrieval scoring (offline, free)

### ✅ Step 5.1 — Retrieval metrics script
- **Concept:** score retrieval separately from the answers, so a bad answer can be traced to its cause: was the right text never found, or found but misused? All three metrics are computed on answerable questions only.
  - **Recall@5 (primary):** what share of the question's gold sections appeared in the top 5? Finding 1 of 2 gold sections → 0.5. Measures how *complete* the evidence is.
  - **Hit Rate@5:** did *at least one* gold section appear in the top 5 (1 or 0)? Measures whether *any* evidence was found. Many RAG papers call this "recall", so we always use the exact name.
  - **MRR (mean reciprocal rank):** how high was the first gold section? Rank 1 → 1.0, rank 2 → 0.5, …
  - Recall and Hit Rate are the same when a question has only one gold section. They only work as intended if gold sections are **complementary** (each adds something unique), which is our labelling rule in `eval/QUESTION_GUIDE.md`.
- **Example:** on the 10-question C0 pilot (scored against the reviewed gold labels), Hit Rate@5 = 0.60 but Recall@5 = 0.32. C0 usually found the regulation but missed the matching statute section.
- **Try it:** `python eval/score_retrieval.py results/c0/dev_v3_run1.jsonl`.
- **Files:** code `eval/score_retrieval.py`; reads `results/<condition>/*.jsonl` and `eval/dev_questions.csv`; prints per-question and average scores (saving to `results/metrics/` is *planned*).

---

## Phase 6 — The component ladder (C1 → C6)

Each step: build the component → run dev → score → compare with the previous condition → write it up in the design log.

**Files for every condition:** the retrieval function goes in `src/generate.py` (or `src/retrieval.py` *(planned)* once it grows); answers go to `results/<c1…c4>/dev_v3_run1.jsonl` *(planned)*. C5 and C6 write to `results/c5/` and `results/c6/` *(planned)* without new LLM calls.

### ✅ Step 6.1 — C1: section-aware chunks
- **Concept:** chunks that follow the document's structure keep a rule and its exceptions together and make citations exact.
- **Done (2026-12-06):** `retrieve_c1()` in `src/generate.py` (dense search over `data/index/c1/`, top 5); answers in `results/c1/dev_v3_run1.jsonl` and `dev_v3_run2.jsonl`. Cost ~$0.04.
- **Results on dev (C0 → C1):**

  | Metric | C0 | C1 | Change (95% CI, paired bootstrap) |
  |---|---|---|---|
  | Recall@5 | 0.53 | 0.62 | +0.09 [−0.03, +0.24] |
  | Hit Rate@5 | 0.72 | 0.76 | +0.03 [−0.10, +0.17] |
  | MRR | 0.53 | 0.69 | +0.16 [−0.00, +0.31] |
  | Answerable wrongly declined (run 1 / run 2) | 3 / 4 | 2 / 2 | |
  | Unanswerable declined with the exact sentence | 10 / 12 | 9 / 9 | |
  | Citations pointing to gold or related sections | 76% | 85% | |
  | Input tokens per question | ~3,900 | ~2,100 | −45% |

- **What it means:**
  - C1 ranks the right section higher (MRR +0.16) and finds more of the gold sections, while sending the LLM 45% less text. Citations got more precise.
  - **None of the intervals clearly excludes 0.** With 29 answerable dev questions the evidence is suggestive, not conclusive; the 80-question test set gives the real verdict.
  - C1 improved 6 questions (e.g. dev-009 now finds the sensitive-information definition) and hurt 4, mainly multi-section questions where it found the regulation but lost the statute section (dev-016, dev-028), and dev-003/dev-007.
  - 7 questions still miss every gold section (dev-003, 006, 007, 008, 010, 012, 017). These are the targets for C2 (keyword search) and C3 (reranking).
- **Measurement issue found:** C1 "declined" fewer unanswerable questions, but in every case the answer starts with "The provided text does not say…" and then adds related rules (dev-037, 039, 040). That is arguably a correct decline (the guide accepts it for dev-040), but our exact-sentence check counts it as answering. **To fix before Step 7:** have the judge classify each answer as full answer / partial decline / decline, instead of matching one sentence.

### ✅ Step 6.2 — C2: hybrid search (BM25 + dense, RRF)
- **Concept:** dense and keyword search fail on different questions. **Reciprocal Rank Fusion** merges the two ranked lists: each chunk scores Σ 1/(60 + rank) across lists, which needs no score calibration.
- **Done (2026-12-06):** `fused_candidates()` and `retrieve_c2()` in `src/generate.py`: dense top 30 + BM25 top 30 over the C1 chunks, fused with RRF (k = 60, not tuned), top 5 to the LLM. Answers in `results/c2/`. Cost ~$0.04. Compare any two conditions with `python eval/compare_conditions.py c1 c2`.
- **Results on dev (C1 → C2):**

  | Metric | C1 | C2 | Change (95% CI) |
  |---|---|---|---|
  | Recall@5 | 0.62 | 0.59 | −0.03 [−0.12, +0.03] |
  | Hit Rate@5 | 0.76 | 0.72 | −0.03 [−0.10, +0.00] |
  | MRR | 0.69 | 0.57 | **−0.12 [−0.24, −0.00]** |
  | Citations pointing to gold/related sections | 85% | 80% | |

- **Why C2 didn't help in the top 5:**
  - BM25 alone is much weaker on our questions (MRR 0.47 vs 0.69 for dense). Our questions are deliberately written in plain language, with no section numbers or legal wording for keywords to match, and RRF weights both searches equally, so the weaker list pulls good dense results down.
  - dev-009 ("sensitive personal information") dropped out exactly as in Worked example 2 above.
- **Why C2 still matters:** BM25 finds gold sections that dense search ranks low or misses (dev-007, dev-010 at BM25 rank 4). **In the top 30, at least one gold section is present for 28 of 29 questions with both searches, vs 24 of 29 with dense alone.** C3's reranker re-scores those 30 fused candidates, so C2's value should show up in C3.
- **Not done (on purpose):** re-weighting RRF toward dense, or changing k. That would be tuning on 29 questions after seeing the result; it's listed in the design log as a considered variant.
- **Files:** code `src/generate.py` (`retrieve_c2`, *planned*), using `search_dense` and `search_bm25` from `src/indexing.py` on `data/index/c1/`; answers to `results/c2/` *(planned)*.

**Why two searches?**

| | Dense search (embeddings) | Keyword search (BM25) |
|---|---|---|
| How it works | Compares the *meaning* of the question and each chunk as vectors | Scores chunks by how many of the question's words they contain, weighting rare words more |
| Good at | Paraphrases: "fix wrong info about me" ≈ "correct inaccurate personal information" | Exact terms: "1798.120", "ADMT", "cybersecurity audit" |
| Bad at | Exact numbers and codes | Synonyms: "delete" won't match "erase" |

BM25 sees a question as stemmed keywords. Our tokenizer turns *"Can a consumer stop a business from selling their data under section 1798.120?"* into `['consum', 'stop', 'busi', 'sell', 'data', 'section', '1798.120']`: filler words dropped, words stemmed, section number kept whole.

**How RRF merges them.** Raw scores can't be added: dense scores are about 0.6–0.8, BM25 scores about 5–30. RRF uses only ranks:

> **RRF score = 1/(60 + rank in dense list) + 1/(60 + rank in BM25 list)** (0 for a list the chunk isn't in)

Rank 1 is worth 1/61 ≈ 0.0164 and rank 10 is worth 1/70 ≈ 0.0143. The constant 60 stops a single first place from dominating. **Chunks ranked well by both searches win.**

**Worked example 1: fusion helps.** *"Can a consumer stop a business from selling their data under section 1798.120?"* (C1 index, computed 2026-12-05)

| Rank | Dense top 5 | BM25 top 5 | RRF top 5 |
|---|---|---|---|
| 1 | 1798.120(d) | 7001(yy) ✗ off-topic | **1798.120(d)** (dense 1, BM25 3) |
| 2 | 1798.120(b) | 1798.120(b) | **1798.120(b)** (dense 2, BM25 2) |
| 3 | 1798.140(ad)(2) | 1798.120(d) | **1798.120(a)** (dense 5, BM25 5) |
| 4 | 1798.135(c)(4) | 7001(rr) | 1798.115(d) (dense 6, BM25 6) |
| 5 | 1798.120(a) | 1798.120(a) | 1798.135(c)(3) (dense 9, BM25 9) |

BM25's off-topic #1 wasn't in dense's list, so fusion dropped it; the three parts of § 1798.120 took the top three places.

**Worked example 2: fusion backfires.** *"What counts as sensitive personal information under the CCPA?"* (gold: § 1798.140)

| Rank | Dense top 5 | BM25 top 5 | RRF top 5 |
|---|---|---|---|
| 1 | **1798.140(ae)** ✓ the definition | **1798.140(e)(1)** ✓ | 1798.100(a) (dense 8, BM25 2) |
| 2 | 1798.121(d) | 1798.100(a) | 1798.121(c) (dense 9, BM25 4) |
| 3 | 7027(i) | 7014(a) | 7027(i) (dense 3, BM25 14) |
| 4 | 7011(e)(2)(E) | 1798.121(c) | 1798.135(a)(2) (dense 15, BM25 5) |
| 5 | 7001(bbb) | 1798.135(a)(2) | 1798.121(b) (dense 22, BM25 7) |

Each list's #1 was missing from the other list's top 30, so each scored only 1/61 ≈ 0.016, while chunks both lists ranked as mediocre scored about 0.030. **Neither part of § 1798.140 made the fused top 5.** This is a known weakness of RRF: it rewards agreement, so a chunk found by only one method can lose even at #1.

**What we do about it:**
- **Don't redesign from one example.** We measure C1 vs C2 on all 40 dev questions and report what happens, including which question types gain (section numbers, exact terms) and which lose (definitions).
- **C3 should repair it.** The reranker re-scores all 30 fused candidates, and 1798.140(ae) is still among them.
- **If C2 is worse on dev,** variants such as weighting dense higher or taking more candidates per list go in the design log as "considered", and we adopt one only if dev data justifies it.
- **Try it:** re-run this comparison with your own questions. The code is `search_dense`, `search_bm25` and `load_index("c1")` in `src/indexing.py`.

### ✅ Step 6.3 — C3: cross-encoder reranking
- **Concept:** embeddings encode the question and chunk *separately* (fast but rough). A **cross-encoder** reads the question and chunk *together* and scores relevance much more accurately, but it's too slow to run on every chunk. So: retrieve 30 cheaply, then rerank those 30 and keep the top 5.
- **Done (2026-12-06):** `reranked_candidates()` / `retrieve_c3()` in `src/generate.py`: `BAAI/bge-reranker-base` re-scores C2's 30 fused candidates (on the laptop GPU, ~1 s per question), top 5 to the LLM. Answers in `results/c3/`. Cost ~$0.04. The model downloads once to `~/.cache/huggingface/`.
- **Results on dev:**

  | Metric | C0 | C1 | C2 | C3 | C3 vs C2 (95% CI) | C3 vs C0 (95% CI) |
  |---|---|---|---|---|---|---|
  | Recall@5 | 0.53 | 0.62 | 0.59 | **0.68** | +0.09 [−0.02, +0.21] | **+0.15 [+0.01, +0.31]** |
  | Hit Rate@5 | 0.72 | 0.76 | 0.72 | **0.79** | +0.07 [0.00, +0.17] | +0.07 [−0.10, +0.24] |
  | MRR | 0.53 | 0.69 | 0.57 | 0.68 | +0.10 [−0.01, +0.22] | +0.14 [−0.02, +0.30] |
  | Answerable wrongly declined (run 1 / 2) | 3 / 4 | 2 / 2 | 2 / 2 | **0 / 1** | | |

- **What it means:**
  - The reranker uses C2's wider candidate pool, as predicted: it recovered dev-009 (which C2 lost) and found gold for dev-001, 004 and 010. Only dev-023 got slightly worse.
  - **C3 vs C0 Recall@5 is the first improvement whose confidence interval excludes 0.** Against C2 alone the gain is borderline.
  - Wrong declines nearly disappeared (0–1 of 29), because the right passage is now usually in the top 5.
  - 6 questions still miss every gold section (dev-003, 006, 007, 008, 012, 017); C4 can't fix retrieval misses, since it expands the same top 5.

### ✅ Step 6.4 — C4: parent-section expansion
- **Concept:** search with small chunks (precise), but give the LLM the bigger surrounding section (complete context), e.g. so an exception in a sibling subsection comes along.
- **Done (2026-12-06):** `retrieve_c4()` in `src/generate.py`. C3's top 5 chunks are grouped by parent section (one passage per section). A section of at most 1,500 tokens is sent whole (92 of 147 passages on dev); a larger one is sent as the retrieved chunk(s) plus neighbouring subsections, added one at a time on alternating sides up to 1,500 tokens (55 passages). On average 3.6 passages and ~3,200 tokens of law per question (max ~7,100). Answers in `results/c4/`. Cost ~$0.07.
- **Results on dev:** retrieval is the same as C3 (same sections; C4 only enlarges them), so C4 is measured on the answers.

  | Metric | C0 | C1 | C2 | C3 | C4 |
  |---|---|---|---|---|---|
  | Gold-subsection citation recall (completeness proxy) | 0.31 | 0.52 | 0.40 | 0.51 | **0.62** |
  | Citations pointing to gold/related sections | 76% | 85% | 80% | 82% | **88%** |
  | Input tokens per question | ~3,900 | ~2,100 | ~2,100 | ~2,200 | ~5,600 |

  - **Gold-subsection citation recall** = share of a question's gold subsections that the answer cites (a free proxy for completeness until the judge exists; `eval/compare_conditions.py`). Every step's change on this proxy has a 95% CI excluding 0: C1 +0.21, C2 −0.11, C3 +0.11, **C4 +0.11**; C0 → C4 **+0.31 [+0.16, +0.47]**.
  - With whole sections, the model cites the specific subsections (exceptions, conditions) that a single chunk left out.
  - Cost: ~2.6× the input tokens of C3; still well under $0.04 per 41 answers.

### ✅ Step 6.5 — C5: NLI verification (frozen as designed)
- **Concept:** an NLI (natural language inference) model reads a premise and a claim and says whether the premise **entails** the claim. We check every answer sentence against the passage it cites and remove sentences that aren't supported. This targets hallucination.
- **Done (2026-12-06):** `src/verify_nli.py` checks every factual sentence of C4's saved answers with `DeBERTa-v3-base-mnli-fever-anli` (local, ~5 min for both runs; no LLM calls).
  - **Not checked:** sentences about what the text doesn't cover, lead-ins ending in ":", and short verdicts ("Yes.", "Generally, yes.").
  - **Premise:** the C4 passage for each cited section, and also the cited subsection's own text with its parent lead-ins; the highest entailment score counts.
  - **Claim clean-up before NLI:** citations and markdown removed, attribution phrases dropped ("Under the CCPA regulations, …"), and list items joined to their lead-in ("X includes: Item" → "X includes item").
  - Sentences below the threshold are removed; if none survive, the answer becomes the decline sentence.
  - **Threshold: 0.5, provisional.** We have no sentence-level "supported / unsupported" labels yet; the judge (Step 7) provides them, and the final threshold is set from those. Per-claim scores are saved, so changing the threshold needs no re-run: `python src/verify_nli.py --threshold X`, and `--sweep` prints a sensitivity table.
- **Files:** `src/verify_nli.py`; reads `results/c4/`; writes `results/c5/dev_v3_run*.jsonl` and the per-claim scores `results/c5/nli_scores_dev_v3_run*.jsonl`.
- **Results on dev (threshold 0.5):** 9% of checked claims removed (15 of ~160 per run); about half the answers lost at least one sentence; no answer was turned into a decline. Gold-subsection citation recall 0.62 → 0.61, citations to gold/related sections 88% → 89%.
- **What we learned (important for the report):**
  - **Most removed sentences look correct.** For dev-011 C5 removed the $100–$750 damages, the reasonable-security condition and the cure rule, all supported by § 1798.150. Common causes: (1) "…which has been adjusted for inflation" (prompt rule 5) — the passages say "as adjusted pursuant to § 1798.199.95", so NLI can't confirm "inflation"; (2) sentences that depend on the previous one ("It also includes…", "This applies to…"); (3) long multi-part sentences.
  - **The NLI model itself is not the problem.** In a controlled test of 8 cleanly-worded true and 6 false claims from the same provisions, the base model kept 8/8 true and removed 6/6 false; the larger `DeBERTa-v3-large` model did no better (removed 5/6 false). The difficulty is checking *answer-style* sentences one at a time.
  - Early fixes during development (subsection premises, list lead-ins, attribution clean-up) cut removals from 17% to 9%; these are general claim-normalisation steps, not threshold tuning.
- **Judge calibration (2026-12-06, `python eval/score_answers.py --calibrate-nli`):** of 169 claims in C4's run-1 answers, the judge marked 10 unsupported (6%). At every NLI threshold up to 0.5, **none** of the claims NLI would remove are ones the judge marked unsupported (0% precision); at 0.7–0.9 only 11–13% are. So on dev, NLI filtering removes supported content at every threshold, and C5 lowers correctness (0.60 → 0.57; 38% → 31% fully correct).
- **MiniCheck tried (2026-12-06):** `python src/verify_nli.py --checker minicheck` uses `lytang/MiniCheck-DeBERTa-v3-Large`, a checker trained on real LLM claims (scores in `results/c5/minicheck_scores_*`). On a controlled set of 8 true / 6 false clean claims it was perfect, but on the real answers:

  | Checker | AUC for flagging judge-unsupported claims (0.5 = chance) | At threshold 0.5 |
  |---|---|---|
  | NLI, DeBERTa-v3-base | 0.39 | removes 15 claims, 0 unsupported |
  | MiniCheck, DeBERTa-v3-large | 0.59 | removes 22 claims, 2 unsupported (9%; base rate 6%) |

  Neither checker reliably separates the few unsupported claims (10 of 169, all subtle conflicts) from supported ones. Caveats: only 10 unsupported claims, and the labels come from the judge. Step 7.2 confirmed the finding with human labels (NLI AUC 0.56, MiniCheck 0.68 on 30 hand-labelled claims).
- **Decision (2026-12-06): C5 is frozen as designed** (DeBERTa-v3-base NLI, threshold 0.5) and will run unchanged on the test set. The report presents its harm as a negative finding, with MiniCheck as a sensitivity check showing that even a dedicated grounding checker doesn't help on these answers. Changing or disabling C5 after seeing dev results would bend the pre-planned ladder.

### ✅ Step 6.6 — C6: decline classifier
- **Concept:** a RAG system should say "I don't know" when the documents don't contain the answer, rather than guessing. LLMs are unreliable at judging this themselves, so we train a small classifier on signals such as retrieval scores and NLI support.
- **Done (2026-12-06):** `src/decline_classifier.py`. Nine features per question (reranker top score, top-1/top-2 gap and top-5 mean; top BM25 and dense scores; share of claims passing NLI and mean entailment; whether the LLM said the text doesn't cover it; share of question key terms found in the passages). L2 logistic regression on standardised features; regularisation chosen inside each training fold. **Every dev prediction comes from a model that never saw that question (leave-one-out).** C6 = C5's answer, replaced by the decline sentence when P(unanswerable) > 0.5. No LLM calls.
- **Files:** `src/decline_classifier.py`; reads `results/c4/` and `results/c5/`; writes `results/c6/dev_v3_run*.jsonl`, `results/c6/summary_dev.json`, and the final model trained on all 41 dev questions, `results/c6/classifier.json` (used for the test run).
- **Results on dev (leave-one-out):**

  | | Classifier alone, run 1 / run 2 | Sanity baseline: one threshold on the top reranker score |
  |---|---|---|
  | Unanswerable declined | 9/12 / 10/12 | 8/12 |
  | Answerable wrongly declined | 1/29 / 0/29 | 13/29 |
  | Decline F1 | 0.82 / 0.91 | 0.48 |

  - **C6 vs C5:** one extra correct decline (dev-037, run 2) and no new wrong declines. Small, because the LLM already declines most unanswerable questions itself.
  - The remaining "answered" unanswerable questions (dev-037, 039, 040) are **partial declines** ("The provided text does not… It does describe…"), with P(unanswerable) just under 0.5 (0.40–0.50). Under the guide they are arguably correct; the judge will decide (Step 7).
  - Strongest signals: the LLM's own "not covered" statement (+) and NLI support (−). Retrieval scores are weak on their own: the reranker-threshold baseline wrongly declines 13 of 29 answerable questions.
  - The strongest regularisation was chosen almost every time, so the coefficients are small: with 41 questions (12 unanswerable) there is little to learn from.
- **Limitation:** the ~40 extra dev-only questions for classifier training (design log Section 11) were not created; with more unanswerable examples the classifier could rely less on the LLM's own statement.

---

## Phase 7 — Answer evaluation

### ✅ Step 7.1 — LLM judge for correctness (dev, run 1)
- **Concept:** grading hundreds of answers by hand is too slow, so an LLM grades each answer against the reference answer (correct / partial / incorrect). The judge must be checked against humans before we trust it.
- **Done (2026-12-06):** `eval/judge.py` with `gpt-6.2-sol` (reasoning effort medium, strict JSON schema). One call per answer; the judge sees the question, reference answer, expected behaviour, the passages that condition saw, the answer, and the answer's claims numbered exactly as the NLI step splits them. It returns response type (full answer / partial decline / decline), correctness (correct / partial / incorrect), whether the inflation caveat is given, and a supported/unsupported label with a RAGTruth type for every claim. Identical inputs are cached. Run 1 of all 7 conditions: 226 calls, **~$1.80**.
- **Files:** `eval/judge.py`; writes `results/judgments/<condition>_dev_v3_run1.jsonl` and `results/judgments/cache.jsonl`. Metrics: `python eval/score_answers.py`; NLI calibration: `python eval/score_answers.py --calibrate-nli`.
- **Results on dev (run 1, 29 answerable / 12 unanswerable):**

  | Metric | C0 | C1 | C2 | C3 | C4 | C5 | C6 |
  |---|---|---|---|---|---|---|---|
  | Correctness score (correct 1, partial 0.5) | 0.40 | 0.50 | 0.47 | 0.52 | **0.60** | 0.57 | 0.57 |
  | % fully correct | 24% | 28% | 28% | 28% | **38%** | 31% | 31% |
  | Unanswerable handled correctly | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
  | Answerable wrongly (partly) declined | 52% | 34% | 45% | 31% | **24%** | 28% | 28% |
  | Decline F1 | 0.62 | 0.71 | 0.65 | 0.73 | **0.77** | 0.75 | 0.75 |
  | Unsupported claims per answer | 0.29 | 0.22 | 0.27 | **0.15** | 0.24 | 0.24 | 0.24 |
  | Claims supported by passages | 90% | 93% | 90% | **96%** | 94% | 94% | 94% |

  - **C0 → C6 correctness +0.17, 95% CI [+0.02, +0.31]** (excludes 0). Single steps all have CIs including 0 on 29 questions; the biggest steps are C0→C1 (+0.10) and C3→C4 (+0.09).
  - **Hallucination is rare:** 90–96% of claims are supported in every condition, and every unsupported claim is a *subtle conflict* (a detail or condition distorted), none invented outright.
  - **The main failure is under-answering, not wrong answering.** All 12 unanswerable questions are handled correctly in every condition (partial declines count as correct, as the guide intends), but many answerable questions are partly declined because the right passages weren't retrieved (C0: 52%; C4: 24%).
  - C6 = C5 on run 1: the classifier changed no run-1 answer.
- **Checked against a human in Step 7.2:** correctness κ 0.95, so these numbers can be trusted.

### ✅ Step 7.2 — 👤 Human check of the judge
- **Concept:** **Cohen's κ** measures agreement between two graders beyond chance. If the judge agrees with us well (κ around 0.6 or higher), we can trust it on the rest.
- **Sheets ready (2026-12-06):** `eval/human_check/` (made by `eval/make_human_check.py`, seed 453):
  - `answers_to_grade.csv`: 30 answers (5 from each of C0–C5; 24 answerable, 6 unanswerable). Fill in `your_correctness` (correct / partial / incorrect) and `your_response_type` (full_answer / partial_decline / decline).
  - `claims_to_label.csv`: 30 claims from C4's answers (the judge's 10 'unsupported' plus 20 random 'supported', shuffled), each with the law text it cites. Fill in `your_label` (supported / unsupported). This checks the labels the C5 conclusion rests on.
  - `key.json`: the judge's verdicts. **Don't open it until both sheets are done.**
- **Done (2026-12-06):** Thameem filled in both sheets blind, using the judge's definitions. `python eval/human_agreement.py`:

  | What was compared | Items | Agreement | Cohen's κ |
  |---|---|---|---|
  | Correctness (correct / partial / incorrect) | 30 answers | 97% | **0.95** (linear weighted 0.96) |
  | Response type (full / partial decline / decline) | 30 answers | 90% | **0.84** |
  | Claim support (supported / unsupported) | 30 claims | 87% | **0.71** |

  - **Correctness:** one disagreement (A24, C4 dev-027: human partial, judge correct; the answer overgeneralises §7062(g)).
  - **Response type:** all 3 disagreements are the same pattern: answers that answer most of the question but explicitly decline one part. Human called them partial declines, judge full answers. Correctness agreed on all three, so it doesn't change scores; the judge's partial-decline counts are, if anything, slightly low.
  - **Claims:** the human agreed with 9 of the judge's 10 'unsupported' claims. Three of the four disagreements are uncited claims the human marked unsupported because no cited text backs them, though the corpus does (S08, S13) or partly does (S04); the judge checks against all passages, not just the cited one. So the human rubric is slightly stricter on citations, not in conflict with the judge.
  - **C5 conclusion holds with human labels:** on these 30 claims, AUC for flagging human-unsupported claims is NLI 0.56, MiniCheck 0.68 (judge labels: 0.34 / 0.54). NLI at 0.5 removes 3 of them, of which 1 is human-unsupported (the uncited S08). The subtle conflicts (S10, S12, S15, S17, S20, S21) all pass NLI with entailment ≥ 0.94.
  - Small sample (30 + 30, claims enriched for unsupported ones), so κ has wide uncertainty; report it as such.
- **Files:** `eval/make_human_check.py`, `eval/human_check/*`, `eval/human_agreement.py`.

### ⬜ Step 7.3 — Other metrics
- **Unsupported claims** per answer (RAGTruth categories), **citation precision** (do the cited sections actually support the sentence?), **decline precision/recall** (on unanswerable questions), and **wrong declines** (on answerable ones).
- **Files:** code `eval/score_answers.py` *(planned)*; writes `results/metrics/` *(planned)*.

### ⬜ Step 7.4 — Statistics
- **Concept:** with 80 test questions, a 3-point gain might be luck. The **paired bootstrap** resamples the questions 10,000 times to give a 95% confidence interval for each improvement. If the interval excludes 0, the gain is real.
- **Files:** code `eval/bootstrap.py` *(planned)*; writes the final table to `results/metrics/summary.csv` *(planned)*.

### ✅ Step 7.5 — Final test run (once)
- **Done (2026-12-06).** Everything frozen as on dev: prompt v3, C5 NLI at 0.5, C6 applying the saved `results/c6/classifier.json` (no refitting; `python src/decline_classifier.py --split test`). One run, 80 questions (56 answerable, 24 unanswerable). Cost: ~$0.21 generation, ~$3.25 judge.
- **Retrieval (56 answerable):**

  | | C0 | C1 | C2 | C3 |
  |---|---|---|---|---|
  | Recall@5 | 0.71 | 0.78 | 0.82 | **0.86** |
  | Hit Rate@5 | 0.84 | 0.91 | 0.95 | 0.95 |
  | MRR | 0.63 | 0.80 | 0.84 | 0.84 |

  C0→C3: Recall@5 +0.14 [+0.05, +0.25], MRR +0.21 [+0.11, +0.32] (both exclude 0). C4 retrieves the same sections as C3.
- **Answers (judge):**

  | | C0 | C1 | C2 | C3 | C4 | C5 | C6 |
  |---|---|---|---|---|---|---|---|
  | Correctness score (answerable) | 0.64 | 0.63 | 0.76 | 0.78 | **0.81** | 0.76 | 0.75 |
  | % fully correct | 55% | 46% | 62% | 66% | **71%** | 62% | 62% |
  | Unanswerable handled correctly | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
  | Answerable wrongly declined | 34% | 25% | 20% | 14% | **12%** | 14% | 16% |
  | Decline F1 | 0.72 | 0.77 | 0.81 | 0.86 | **0.87** | 0.86 | 0.84 |
  | Claims supported by passages | 89% | 92% | **95%** | 93% | 93% | 92% | 92% |

  - **Retrieval improvements carry through to answers:** C0→C4 correctness +0.17 [+0.06, +0.28]; C0→C3 +0.13 [+0.05, +0.22]. The full ladder C0→C6 is +0.11 [−0.02, +0.23] (includes 0), because C5 and C6 give back some of the gain.
  - **Hybrid search (C2) helped on test** (+0.13 [+0.03, +0.22] over C1), unlike dev, where BM25 hurt the top 5. The test questions use more statutory wording (drafted from official FAQs), which suits keyword search.
  - **C5 hurt again:** −0.05 [−0.12, 0.00] vs C4, confirming the dev negative finding.
  - **C6:** the frozen classifier declined 6 more answers: 3 unanswerable (already handled correctly by C5) and 3 answerable (2 already judged incorrect, 1 partial). Net −0.01.
  - **Hallucination stays rare:** 89–95% of claims supported; almost all unsupported claims are subtle conflicts.
  - **Test scores are higher than dev** (C4: 0.81 vs 0.60). Likely because the AI-assisted test questions are closer to the law's own wording; see the design log, Section 12.
- **Files:** `results/<condition>/test_v3_run1.jsonl`, `results/c5/nli_scores_test_v3_run1.jsonl`, `results/c6/summary_test.json`, `results/judgments/<condition>_test_v3_run1.jsonl`. Reproduce the tables with `python eval/score_answers.py --split test` and `python eval/compare_conditions.py c0 c3 --split test`.

---

## Phase 8 — Write-up and demo

### ⬜ Step 8.1 — 👤 Report
- Results table (C0–C6 × metrics with confidence intervals), error analysis (examples of what each component fixed or broke), limitations including the compute section in the design log.

### ✅ Step 8.2 — Demo (live Streamlit app)
- **Concept:** a demo lets people try the real pipeline on their own questions. It isn't part of the results.
- **Our version (2026-12-06):** `streamlit run app.py`. A question runs through retrieval, reranking and parent sections (C4), Claude Haiku 5.5 writes the answer (~$0.001), then the NLI check (C5) and decline classifier (C6) run locally.
  - Shows the **C4 answer by default** (best on test), with C5/C6 as warnings; the sidebar can switch to the full C6 output.
  - "Compare with the baseline (C0)" adds a side-by-side baseline answer (one more API call).
  - Expanders show the evidence passages and each sentence's NLI score; a footer shows time, tokens and cost.
  - Cost guards: 25 questions per session, 500-character limit, repeated questions answered from cache.
- **Try it:** `source .venv/bin/activate && streamlit run app.py`, then open http://localhost:8501. The first question takes ~20 s while the local models load.
- **Files:** `app.py` (project root); uses `src/generate.py`, `src/verify_nli.py`, `src/decline_classifier.py`, `results/c6/classifier.json`.

---

## Glossary

| Term | Meaning |
|---|---|
| **Chunk** | A piece of a document that is searched and shown to the LLM |
| **Embedding** | A list of numbers representing a text's meaning |
| **Dense retrieval** | Search by embedding similarity (meaning) |
| **Sparse retrieval / BM25** | Search by matching words (keywords) |
| **Top-k** | The k best-scoring chunks returned by retrieval |
| **RRF** | Reciprocal Rank Fusion: merges ranked lists from different searches |
| **Cross-encoder / reranker** | A model that scores a question and chunk together; slower but more accurate |
| **Grounded / faithful** | Every claim in the answer is supported by the retrieved text |
| **Hallucination** | A claim the sources don't support |
| **NLI / entailment** | Does text A logically support claim B? |
| **Abstention / decline** | Refusing to answer when the sources don't contain the answer |
| **Gold label** | The human-verified correct answer or sections for a question |
| **Dev / test split** | Dev is for building and tuning; test is run once at the end |
| **Ablation** | Adding or removing one component to measure its effect |
| **Token** | The unit LLMs read and bill by (roughly ¾ of an English word) |
