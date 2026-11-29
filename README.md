# CCPA Privacy Compliance RAG Assistant

MSDS 453 (AI & Natural Language Processing) final project by Vishal Dhull and Mohamed Shahul Hameed.

This is a retrieval-augmented generation (RAG) assistant that answers questions about the California Consumer Privacy Act (CCPA). It uses only the statute and regulations effective January 1, 2026. We evaluate it step by step, adding one component per experiment condition (C0–C6).

> For academic research only. Not legal advice.

## Repository layout

| Path | Contents |
|------|----------|
| `data/raw/` | Source PDFs (CCPA statute and regulations) |
| `data/processed/` | Parsed sections and chunks (`.jsonl`) |
| `src/` | Pipeline code: parsing, chunking, retrieval, generation, verification |
| `eval/` | Question set (dev/test) and evaluation scripts |
| `results/` | Outputs and metrics for each condition |
| `Design_Decisions_Log.md` | What we chose at each step, and what we considered but didn't use |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install pymupdf sentence-transformers faiss-cpu bm25s scikit-learn
cp .env.example .env   # then add your API keys to .env (never commit it)
```
