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
│   ├── dev_questions_draft.csv   ← Step 3.1
│   └── QUESTION_GUIDE.md         ← how to review/write questions
└── results/                      ← saved outputs of every run
    └── c0/dev_run1.jsonl         ← Step 4.3: the pilot answers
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

What makes our project a *study* rather than just an app is that we build the online part **one component at a time** (C0 → C6) and measure what each component adds.

| Condition | Adds | Part of the pipeline it improves |
|---|---|---|
| C0 | Baseline: fixed 400-token chunks, dense search, top 5 | — |
| C1 | Chunks that follow the law's sections and subsections | Chunking |
| C2 | Keyword search (BM25) combined with dense search | Retrieval |
| C3 | Cross-encoder reranker | Retrieval precision |
| C4 | Send the full parent section, not just the chunk | Context building |
| C5 | NLI check removes sentences the passages don't support | Answer faithfulness |
| C6 | Classifier decides when to decline | Knowing when not to answer |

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

### 🔶 Step 3.1 — Dev questions (40)
- **Concept:** you can't improve what you don't measure. A question set with **gold labels** (which sections contain the answer, plus a reference answer) is the ground truth for every metric. "Dev" questions are the ones we're allowed to look at while tuning.
- **Our version:** `eval/dev_questions_draft.csv`: 28 answerable and 12 unanswerable, drafted by Claude.
- **👤 To do:** both of us review every row using `eval/QUESTION_GUIDE.md`; 20 rows are labelled by both of us independently to measure agreement.
- **Files:** `eval/dev_questions_draft.csv` (open in Excel or Google Sheets), `eval/QUESTION_GUIDE.md`. To check a gold label, look the id up in `data/processed/provisions.jsonl` or in the PDFs in `data/raw/`.

### ⬜ Step 3.2 — Test questions (~80)
- **Concept:** the **test set** is run once at the very end, with nothing tuned on it. That's what makes the final numbers honest.
- **👤 To do:** we write these ourselves (not an LLM), about 30% unanswerable, about 25% on 2026 topics. Never edit them after seeing system outputs.
- **Files:** `eval/test_questions.csv` *(planned)*, same columns as the dev file.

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
- **Files:** `results/c0/dev_run1.jsonl` (one line per question: question, retrieved chunks, answer, model, tokens, time).
- **Try it:** open `results/c0/dev_run1.jsonl` and read a record.

### 🔶 Step 4.4 — Fix and freeze the prompt
- **Concept:** prompt tuning is allowed on dev data only. Once full runs start, the prompt is frozen, or results across conditions can't be compared.
- **To do:** prompt `v2` makes every factual sentence carry its own citation (C5 needs this). Re-run the pilot, then freeze.
- **Files:** `SYSTEM_PROMPT` and `PROMPT_VERSION` in `src/generate.py`; re-run output in `results/c0/` *(planned)*.

### ⬜ Step 4.5 — Full C0 dev runs (×2)
- **Concept:** LLM output varies between calls. Running twice shows how big that noise is, so we don't mistake noise for an improvement.
- **To do:** `python src/generate.py` and `python src/generate.py --run 2`.
- **Files:** `results/c0/dev_run1.jsonl` and `results/c0/dev_run2.jsonl`.

---

## Phase 5 — Retrieval scoring (offline, free)

### ⬜ Step 5.1 — Retrieval metrics script
- **Concept:** score retrieval separately from the answers, so a bad answer can be traced to its cause: was the right text never found, or found but misused?
  - **Recall@5:** did any gold section appear in the top 5?
  - **MRR (mean reciprocal rank):** how high was the first gold section? Rank 1 → 1.0, rank 2 → 0.5, …
- **To do:** `eval/score_retrieval.py`, which reads the saved retrieval results (no API calls).
- **Files:** code `eval/score_retrieval.py` *(planned)*; reads `results/<condition>/*.jsonl` and `eval/dev_questions_draft.csv`; writes `results/metrics/retrieval_dev.csv` *(planned)*.

---

## Phase 6 — The component ladder (C1 → C6)

Each step: build the component → run dev → score → compare with the previous condition → write it up in the design log.

**Files for every condition:** the retrieval function goes in `src/generate.py` (or `src/retrieval.py` *(planned)* once it grows); answers go to `results/<c1…c4>/dev_run1.jsonl` *(planned)*. C5 and C6 write to `results/c5/` and `results/c6/` *(planned)* without new LLM calls.

### ⬜ Step 6.1 — C1: section-aware chunks
- **Concept:** chunks that follow the document's structure keep a rule and its exceptions together and make citations exact.
- **To do:** `retrieve_c1()` using the C1 index (already built in `data/index/c1/`).

### ⬜ Step 6.2 — C2: hybrid search (BM25 + dense, RRF)
- **Concept:** dense and keyword search fail on different questions. **Reciprocal Rank Fusion** merges the two ranked lists: each chunk scores Σ 1/(60 + rank) across lists, which needs no score calibration.
- **To do:** `retrieve_c2()`: top 30 from each, fuse, keep the top 5.

### ⬜ Step 6.3 — C3: cross-encoder reranking
- **Concept:** embeddings encode the question and chunk *separately* (fast but rough). A **cross-encoder** reads the question and chunk *together* and scores relevance much more accurately, but it's too slow to run on every chunk. So: retrieve 30 cheaply, then rerank those 30 and keep the top 5.
- **To do:** `bge-reranker-base` on the C2 candidates (runs locally).

### ⬜ Step 6.4 — C4: parent-section expansion
- **Concept:** search with small chunks (precise), but give the LLM the bigger surrounding section (complete context), e.g. so an exception in a sibling subsection comes along.
- **To do:** replace each top chunk with its parent section, capped near 1,500 tokens.

### ⬜ Step 6.5 — C5: NLI verification
- **Concept:** an NLI (natural language inference) model reads a premise and a claim and says whether the premise **entails** the claim. We check every answer sentence against the passage it cites and remove sentences that aren't supported. This targets hallucination.
- **To do:** `DeBERTa-v3-base-mnli-fever-anli` on C4's saved answers; tune the threshold on dev. No new LLM calls.
- **Files:** code `src/verify_nli.py` *(planned)*; reads `results/c4/`; writes `results/c5/`.

### ⬜ Step 6.6 — C6: decline classifier
- **Concept:** a RAG system should say "I don't know" when the documents don't contain the answer, rather than guessing. LLMs are unreliable at judging this themselves, so we train a small classifier on signals such as retrieval scores and NLI support.
- **To do:** logistic regression on dev features, with cross-validation.
- **Files:** code `src/decline_classifier.py` *(planned)*; reads `results/c5/`; writes `results/c6/` and the trained model to `results/c6/classifier.json` *(planned)*.

---

## Phase 7 — Answer evaluation

### ⬜ Step 7.1 — LLM judge for correctness
- **Concept:** grading hundreds of answers by hand is too slow, so an LLM grades each answer against the reference answer (correct / partial / incorrect). The judge must be checked against humans before we trust it.
- **To do:** judge script with GPT-6.2 Sol; save every judgment.
- **Files:** code `eval/judge.py` *(planned)*; uses `OPENAI_API_KEY` from `.env`; writes `results/judgments/<condition>_<split>.jsonl` *(planned)*.

### ⬜ Step 7.2 — 👤 Human check of the judge
- **Concept:** **Cohen's κ** measures agreement between two graders beyond chance. If the judge agrees with us well (κ around 0.6 or higher), we can trust it on the rest.
- **👤 To do:** we both hand-score about 30 answers.
- **Files:** `eval/human_scores.csv` *(planned)*: one row per answer with each person's grade.

### ⬜ Step 7.3 — Other metrics
- **Unsupported claims** per answer (RAGTruth categories), **citation precision** (do the cited sections actually support the sentence?), **decline precision/recall** (on unanswerable questions), and **wrong declines** (on answerable ones).
- **Files:** code `eval/score_answers.py` *(planned)*; writes `results/metrics/` *(planned)*.

### ⬜ Step 7.4 — Statistics
- **Concept:** with 80 test questions, a 3-point gain might be luck. The **paired bootstrap** resamples the questions 10,000 times to give a 95% confidence interval for each improvement. If the interval excludes 0, the gain is real.
- **Files:** code `eval/bootstrap.py` *(planned)*; writes the final table to `results/metrics/summary.csv` *(planned)*.

### ⬜ Step 7.5 — Final test run (once)
- **To do:** freeze everything, run C0–C6 on the test set once, and score it.
- **Files:** `results/<condition>/test_run1.jsonl` *(planned)*.

---

## Phase 8 — Write-up and demo

### ⬜ Step 8.1 — 👤 Report
- Results table (C0–C6 × metrics with confidence intervals), error analysis (examples of what each component fixed or broke), limitations including the compute section in the design log.

### ⬜ Step 8.2 — Demo (only after Thameem confirms)
- Streamlit app, or a **replay** demo that shows saved answers if API credit is low. See `Design_Decisions_Log.md` Section 15.
- **Files:** `app.py` *(planned)* in the project root; reads from `results/`.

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
