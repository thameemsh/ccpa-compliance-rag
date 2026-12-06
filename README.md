# CCPA Privacy Compliance RAG Assistant

MSDS 453 (AI & Natural Language Processing) final project by Vishal Dhull and Mohamed Shahul Hameed.

This is a retrieval-augmented generation (RAG) assistant that answers questions about the California Consumer Privacy Act (CCPA). It uses only the statute and regulations effective January 1, 2026, and cites a section for every sentence. We evaluate it step by step, adding one component per experiment condition (C0–C6).

> For academic research only. Not legal advice.

## Results in one line

On 80 held-out test questions, section-aware chunking, hybrid search, reranking and parent-section context (C0 → C4) raised the correctness score from 0.64 to 0.81 (+0.17, 95% CI [+0.06, +0.28]); NLI verification (C5) and a decline classifier (C6) did not help further. Every condition declined every unanswerable question. Details: `PROJECT_ROADMAP.md` (Step 7.5) and the notebook.

## The conditions

| ID | Adds | Answer |
|----|------|--------|
| C0 | Fixed 400-token chunks + dense search (baseline) | new |
| C1 | Section-aware chunks with breadcrumb headers | new |
| C2 | Hybrid search: dense + BM25, reciprocal rank fusion | new |
| C3 | Cross-encoder reranking of the top 30 | new |
| C4 | Parent-section expansion (≤ 1,500 tokens) | new |
| C5 | NLI check removes unsupported sentences | post-processes C4 |
| C6 | Logistic-regression decline classifier | post-processes C5 |

## Repository layout

| Path | Contents |
|------|----------|
| `data/raw/` | Source PDFs (CCPA statute and regulations) and `SOURCES.md` |
| `data/processed/` | Parsed sections, provisions and chunks (`.jsonl`) |
| `data/index/` | Search indexes, **not in git**: build them with `python src/indexing.py` |
| `src/` | Pipeline: parsing, chunking, indexing, retrieval and generation (`generate.py`), NLI check (`verify_nli.py`), decline classifier (`decline_classifier.py`) |
| `eval/` | Dev and test questions, the LLM judge, metrics, human check, figure script |
| `results/` | Saved answers, NLI scores, classifier and judgments for every condition |
| `notebooks/CCPA_RAG_Walkthrough.ipynb` | Walkthrough of the pipeline and every result (no API calls) |
| `app.py` | Live Streamlit demo |
| `PROJECT_ROADMAP.md` | Every project step, with the files and commands for each |
| `Design_Decisions_Log.md` | What we chose at each step, and what we considered but didn't use |

## 1. Setup (once, about 10 minutes)

Tested with Python 3.14 on macOS. Needs about 3 GB of disk for packages and models; no GPU needed.

```bash
git clone https://github.com/thameemsh/ccpa-compliance-rag
cd ccpa-compliance-rag
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/indexing.py             # builds data/index/ (under a minute) and runs a short search check
```

The first run of `indexing.py` downloads the embedding model (about 0.4 GB). The reranker and NLI models download the first time they are used.

## 2. Explore the results (free, no API key)

```bash
pip install jupyter
jupyter notebook notebooks/CCPA_RAG_Walkthrough.ipynb
```

The notebook runs retrieval live on a sample question and recomputes every table and figure from the saved files in `results/`. The same numbers are available from the command line:

```bash
python eval/score_answers.py --split test                 # judge results for C0–C6
python eval/score_retrieval.py results/c3/test_v3_run1.jsonl
python eval/compare_conditions.py c0 c3 --split test     # paired bootstrap comparison
python eval/human_agreement.py                            # judge vs human (Cohen's kappa)
python eval/make_figures.py                               # report figures -> report/figures/
```

## 3. Ask your own questions (needs an Anthropic API key)

```bash
cp .env.example .env               # then paste your ANTHROPIC_API_KEY into .env (never commit it)
streamlit run app.py               # opens http://localhost:8501
```

Each question costs about $0.001 (Claude Haiku 5.5); search, reranking and the NLI check run locally. The app shows the C4 answer by default (the best condition), with the C5/C6 checks as warnings, and can show the C0 baseline side by side.

## 4. Reproduce the experiments (needs API keys)

Generation needs `ANTHROPIC_API_KEY`; the judge needs `OPENAI_API_KEY`. Saved outputs are skipped, so delete or move a results file to regenerate it.

```bash
python src/parse_corpus.py && python src/chunk_corpus.py && python src/indexing.py   # corpus (outputs already in git)
for c in c0 c1 c2 c3 c4; do python src/generate.py --condition $c --split test --run 1; done   # ~$0.21
python src/verify_nli.py --split test             # C5, local
python src/decline_classifier.py --split test     # C6, applies results/c6/classifier.json
python eval/judge.py --split test --conditions c0 c1 c2 c3 c4 c5 c6   # ~$3.25
python eval/score_answers.py --split test
```

Use `--split dev` for the development set (on dev, `decline_classifier.py` retrains the classifier with leave-one-out). `PROJECT_ROADMAP.md` explains each step.

## Notes

- Answers from the API vary slightly between calls (the API doesn't accept a temperature setting), so regenerated answers won't match the saved ones word for word.
- Edit the question CSVs in a text editor or Google Sheets with columns set to text. Excel and Numbers turn section ids such as `1798.140` into `1798.14`.
- API keys go only in `.env`, which is git-ignored.
