# Design Decisions Log — CCPA Privacy Compliance RAG Assistant

MSDS 453 Final Project · Vishal Dhull & Mohamed Shahul Hameed
Started: 2026-11-29

This log is our record of what we chose at each step and every method we considered but didn't use, with the reason. When we change a decision, we add a line to the changelog at the bottom instead of deleting the old reasoning.
The "Considered, not used" sections can go almost directly into the report's limitations and future-work sections.

---

## Final pipeline (the experiment ladder)

Each condition adds exactly one component on top of the previous one. All conditions use the same generator LLM and the same prompt.

| ID | Condition | What changes |
|----|-----------|--------------|
| C0 | Baseline | Fixed 400-token chunks (50-token overlap), dense retrieval, top-5 to the LLM |
| C1 | + Section-aware chunking | Subsection-level chunks, each with a section breadcrumb header |
| C2 | + Hybrid retrieval | BM25 + dense, fused with Reciprocal Rank Fusion |
| C3 | + Reranking | Top-30 fused candidates → cross-encoder → top-5 |
| C4 | + Parent-section expansion | The LLM sees the full parent section of each top child chunk |
| C5 | + NLI verification | Unsupported answer sentences are removed |
| C6 | + Decline classifier | Logistic regression decides answer vs. decline |

---

## 0. Compute constraint (applies to every step)

**Constraint:** Everything must run on our own laptops (no GPU server). Model choices and pipeline design below are made with this in mind.

**Chosen strategy:**
- **Small local models only** for embedding, reranking and NLI (each roughly 300M parameters or less), running on CPU or on Apple Silicon's GPU (`device="mps"`).
- **Generator and judge LLMs run through an API.** Our laptops only send requests, so they do no heavy computing for these.
- **Compute once, reuse everywhere:**
  - Chunk and embed the corpus once.
  - Run retrieval and reranking once per question; C3–C6 reuse those results.
  - Generate answers only for C0–C4. **C5 and C6 are post-processing on C4's answers**, so they need no new LLM calls.
- **Cache everything to disk** (JSONL/NumPy), so a crash or rerun never repeats finished work.
- **Develop on the 40 dev questions; run the 80 test questions once at the end.**

**Rough budget:**
- Embedding a few thousand chunks with bge-base takes a few minutes.
- Reranking 120 questions × 30 candidates takes about 5–15 minutes on CPU.
- NLI on ~600–1,000 sentence–premise pairs takes about 5–10 minutes.
- About 600 generator calls per full run (5 conditions × 120 questions), roughly 1,500 including dev re-runs, and about 840 judge calls. Estimated at 2026-12-02 prices: **~$1 for all generation** (Claude Haiku 5.5) and **~$10–20 for judging** (GPT-6.2 Sol). See Sections 9 and 13.

**Considered, not used:**
- **Running a local 7–8B LLM (Ollama / llama.cpp) as the generator or judge.** It's free per call, but on a laptop it takes several seconds or more per answer, uses most of the RAM, and follows citation instructions less reliably. We keep it only as an emergency fallback.
- **Colab / Kaggle GPU as the main environment.** Sessions time out and lose state. We keep it only as a backup if a laptop is too slow for a one-off batch.

---

## 0b. Methods we wanted to use but couldn't because of compute

These are what we would have used with a GPU server or a larger budget. Each one was dropped **because of compute or cost, not because it was a worse method for this task.** This section is the source for the "ideal setup / limitations" part of the report and for our discussion with the professor.

### Rejected purely because of compute or cost

| Step | Ideal method (with more compute) | What we used instead | Why we didn't use the ideal |
|------|----------------------------------|----------------------|------------------------------|
| Reranking | `BAAI/bge-reranker-v2-m3` (~570M), or an LLM-based listwise reranker | `bge-reranker-base` (~280M) | v2-m3 is about 2× slower on a laptop. An LLM reranker adds ~30 LLM calls per question. |
| NLI verification | `DeBERTa-v3-large` NLI (~435M) or Bespoke-MiniCheck-7B | `DeBERTa-v3-base` NLI (~184M) | Large is about 2–3× slower on CPU. A 7B checker doesn't run practically on a laptop. |
| Embeddings | `bge-large-en-v1.5` / e5-large / a 7B LLM-based embedder (e.g. gte-Qwen) | `bge-base-en-v1.5` (~110M) | Larger embedders are much slower to index and to query on CPU. |
| Generator | Large open-weight model (e.g. a 70B Llama/Qwen) run locally, fully reproducible, or a frontier API model | Small/mid-tier API model | 70B needs server GPUs. Frontier API calls cost much more across ~600 answers. |
| Self-RAG style generation | Fine-tune a generator with reflection tokens (Asai et al. 2024) | Prompted generation + separate NLI check | Fine-tuning needs GPU training time we don't have. |
| Verification by sampling | SelfCheckGPT (5–10 generations per question) | Single generation + NLI | 5–10× more LLM calls. |
| Statistical robustness | Several runs per condition (different seeds/temperatures) and a larger test set (~300 questions) | One run at temperature 0, 80 test questions | Each extra run multiplies API cost and hand-labelling time. |

### Partly because of compute (other reasons too)

Mention these honestly as *mixed* reasons, not as compute-only.

| Method | Compute reason | Other reason |
|--------|----------------|--------------|
| ColBERT / SPLADE learned retrieval | Heavier indexing and inference | BM25 is the more explainable standard for exact legal terms |
| Late chunking | Needs a long-context embedding model | Little expected gain on already-structured text |
| HyDE / multi-query rewriting | Extra LLM calls per question | Adds randomness before retrieval and muddies the step-by-step comparison |

### Not compute-related (don't claim these as compute limits)

- **Proposition chunking:** paraphrasing risks losing legal meaning.
- **Semantic chunking:** split points come out arbitrary on statute text.
- **Fine-tuning the embedder:** not enough labelled data.
- **LangChain / LlamaIndex:** too much is hidden for a controlled comparison.

### Summary for the professor (draft)

> Given laptop-only compute, we used small local models (≤ ~300M parameters) for retrieval, reranking and verification, and a small API model for generation. With more compute, our ideal pipeline would use a larger reranker (bge-reranker-v2-m3 or an LLM reranker), a stronger grounding checker (DeBERTa-v3-large or MiniCheck-7B), a larger embedding model, a locally hosted large open-weight generator for full reproducibility, and multiple runs over a larger test set. We expect these to raise absolute scores. The *relative* contribution of each pipeline step, which is the focus of our study, should still be measurable with the smaller models.

---

## 1. Corpus & source documents

**Chosen:** The CPPA-published PDFs of the CCPA statute and the CCPA Regulations, both effective 2026-01-01. Only these two documents go into the retrieval index. The CPPA updates page and the CA DOJ guidance are used only to help write questions.

**Considered, not used:**
- **Statute HTML from leginfo.legislature.ca.gov.** It's cleaner to parse, but it shows whatever version is current, which can change. The CPPA PDF is fixed to a known effective date. We may still use the HTML to check our parsing by hand.
- **Including the DOJ guidance and FAQs in the index.** They're easier to read, but they aren't the law, and indexing them would blur what "grounded in the official text" means.
- **Adding other privacy laws (GDPR, other US states).** Out of scope. We use them only to write unanswerable questions.
- **Older CCPA versions (before 2026).** Mixing versions would lead to wrong answers. The "effective date" in each chunk's metadata is there to keep versions apart.

## 2. PDF parsing & cleaning

**Chosen:** Extract the text with PyMuPDF. Remove repeated headers, footers and page numbers using regex. Detect section headings (`§ 1798.xxx`, `§ 7xxx`) and subsection markers (`(a)`, `(1)`, `(A)`) with regex. Keep cross-references, exceptions, negation words and capitalization. Spot-check the output against the PDF by hand.

**Considered, not used:**
- **pdfplumber / unstructured.io / Docling.** All workable. PyMuPDF is fast and good enough for text-only PDFs. If PyMuPDF garbles the layout, we'll try Docling.
- **LlamaParse or other LLM/cloud parsers.** They cost money and are a black box. The documents are plain text, so we don't need them.
- **OCR (Tesseract).** Not needed. The PDFs have a real text layer.

**Implemented (2026-11-30):** `src/parse_corpus.py` produces `data/processed/sections.jsonl` (107 sections) and `provisions.jsonl` (1,458 provisions at every depth), plus `parse_report.json`.
- It uses each PDF's table of contents as the checklist of sections to find, and finds headings in order.
- It works out subsection nesting with a stack, and decides whether an ambiguous `(i)`/`(I)` is a letter or a Roman numeral by looking at the next marker.
- An independent agent rebuilt the structure from the PDFs' fonts and indentation and checked our output against it: no lost or extra words in any section, 1,450 of 1,458 provisions matched exactly, and the remaining 8 were checked by eye.
- **The statute's footnote is handled separately.** It says the dollar amounts marked `*` (e.g. "$750)*") were later updated under §1798.199.95(d). It's removed from the text and stored in the `footnote` field of §1798.140, §1798.150, §1798.155 and §1798.199.25. **Follow-up:** the answering prompt must not present `*` amounts as current, and test questions should avoid asking for exact `*` amounts, or treat them as "updated, amount not in corpus".

**Considered, not used (parsing method):**
- **Parsing by font and indentation** (bold headings; marker x-position of 72/99/126/153/180 pt). Our checker used this as an independent check. We didn't use it as the main method because the PDF's indentation is irregular in a few places (e.g. 1798.140(v)(2)(B)). Sequence rules worked out the nesting more reliably.
- **Stop-word removal, lowercasing everything, stemming for the generator's input.** These would remove "not", "except", "unless" and similar words that carry legal meaning. Light normalization happens only inside the BM25 tokenizer.

## 3. Chunking

**Chosen (C1):** Hierarchical, structure-aware chunks.
- **Child chunks** are subsections (`(a)`, `(b)`, …). Tiny ones (under ~50 tokens) are merged with their neighbours. Large ones (over ~350 tokens) are split on paragraph markers with a small overlap.
- Each child chunk starts with a breadcrumb, e.g. `CCPA § 1798.105(d) — Consumers' Right to Delete Personal Information`.
- **Parent** = the full section. The LLM sees it in C4.
- Metadata for each chunk: source URL, statute or regulation, section, subsection, effective date, parent id.

**Baseline chunking (C0):** fixed 400 tokens with a 50-token overlap (a sliding window).

**Implemented (2026-11-30): `src/chunk_corpus.py`**
- **Token counts use the embedding model's own tokenizer** (bge-base-en-v1.5, 512 max), so no chunk is ever silently cut off by the model.
- **C0:** 238 chunks of 400 tokens with 50 overlap, cut blindly over each document. Windows never cut inside a word. 88 of them span two or more sections; for scoring, a C0 chunk counts as a hit for every section it touches, which is generous to the baseline.
- **C1:** 883 chunks, median 122 tokens, max 349.
  - **Starting unit:** a top-level subsection plus everything nested under it, if it fits in 350 tokens.
  - **Too big:** split into its sub-items. Each child chunk carries its ancestors' lead-in sentence, cut to 60 tokens. 402 chunks carry one.
  - **Long lead-ins:** when a lead-in had to be shortened, the parent's full sentence is also indexed on its own.
  - **Tiny pieces** (under 40 tokens) under the same parent are merged; this happened 11 times.
  - **Still too long:** split at sentence boundaries, with one sentence repeated across the cut.
  - **Breadcrumb header on every chunk:** e.g. `CCPA Statute § 1798.105 — Consumers' Right to Delete…` then `[§ 1798.105(d)(1)]`.
- **Checks** (in `chunk_stats.json`): every sentence of every provision appears in some C1 chunk, every section has chunks in both C0 and C1, and no chunk is over the limit.
- **Corpus sizes that matter for C4:** 16 sections are over 1,500 tokens (largest: §1798.140 at 6,231 and §1798.145 at 5,354). Parent expansion must therefore use the cap and neighbouring-subsections fallback.

**Considered, not used (chunk mechanics):**
- **Cutting over-long pieces into fixed token windows.** Our first version did this and cut mid-word ("and/or b"). Splitting at sentence boundaries keeps every piece readable.
- **Lead-ins kept in full (no 60-token cap).** Some lead-ins are long enough to crowd the child's own text out of a 350-token chunk. Capping them, and indexing the full parent sentence separately, keeps the context without losing text.
- **More aggressive merging** (packing siblings up to 350 tokens). It means fewer chunks, but mixes topics (e.g. several unrelated definitions in one chunk), which hurts precision and citation accuracy. We merge only tiny pieces.

**Considered, not used:**
- **Semantic chunking** (split where similarity between neighbouring sentences drops). Neighbouring statute subsections all sound alike, so the split points come out arbitrary, and the section structure already marks topic changes. Published comparisons (e.g. Qu et al. 2024, "Is Semantic Chunking Worth the Computational Cost?") show little or no gain over fixed-size chunks.
- **Proposition chunking** (Dense X Retrieval, Chen et al. 2023), where an LLM rewrites the text into short standalone facts. The paraphrasing can lose exceptions and negations and break cross-references. It also means retrieving LLM-written text instead of the statute, makes citations harder to trace, and adds cost. Listed as future work.
- **Anthropic-style "contextual retrieval"** (an LLM writes a context blurb for each chunk). Our breadcrumb header does the same job without an LLM, without cost and without extra variation in results.
- **Late chunking / sentence-level chunks.** Sentence-level chunks are too small to carry legal conditions. Late chunking needs a long-context embedding model and adds complexity without a clear benefit for structured text.
- **Larger fixed chunks (800–1000 tokens).** Fewer boundary cuts, but more noise per chunk and less precise citations. Parent expansion (C4) gives the LLM wider context without this cost.

## 4. Dense retrieval (embeddings & index)

**Chosen:** `BAAI/bge-base-en-v1.5` through sentence-transformers, using the recommended query instruction prefix. Exact cosine search with FAISS `IndexFlatIP`. The corpus is only a few thousand chunks, so no approximate search is needed.

**Considered, not used:**
- **bge-large / e5-large / gte-large.** Possibly slightly better, but slower. We can swap one in later if dense recall is clearly the bottleneck.
- **Paid embedding APIs (OpenAI, Voyage, Cohere).** Cost money, and versions can change silently. Local models are reproducible.
- **Legal-domain BERT (e.g. Legal-BERT).** Not trained for retrieval, so it usually does worse than general retrieval models out of the box.
- **Fine-tuning the embedder.** Not enough labelled data (40–60 dev questions), and it would leak the eval design into the model.
- **Vector databases (Pinecone, Chroma, Weaviate, Qdrant).** Overkill at this scale. A flat FAISS index is exact and simpler.

**Implemented (2026-11-30): `src/indexing.py`**
- Builds one FAISS `IndexFlatIP` per chunk set: C0 has 238 vectors and C1 has 883, each 768-dimensional and normalised.
- Embedding took about 3 seconds per set on Apple MPS.
- The bge query instruction prefix is added to queries only.
- Indexes are saved under `data/index/`, which is git-ignored and rebuilt with the script.
- Each index stores a hash of its chunk file and refuses to load if the chunks have changed since it was built.
- **No vector database.** About 1,100 vectors (~3.5 MB) fit in memory, and exact search is instant, so a database would add a server, settings and approximate-search noise for no benefit.

## 5. Sparse retrieval & fusion

**Implemented (2026-11-30):** `bm25s` with default k1 = 1.5 and b = 0.75, left untuned to avoid overfitting the 40 dev questions. It's built in the same script, and the index is also saved under `data/index/`.

The tokenizer:
- lowercases text
- keeps section numbers whole (`1798.199.100` stays one token)
- drops common function words but **keeps negation/exception words** (not, no, except, unless, without, only)
- applies Snowball stemming, so "deletion", "delete" and "deleting" all become `delet`

Search code must call the same `bm25_tokenize()` on queries.

**Smoke test (5 hand-picked questions; a sanity check, not an evaluation):**
- **Dense search misses exact section numbers.** For "What does section 1798.120 say?", C1 dense search missed §1798.120 while BM25 ranked it first. This supports the hybrid design (C2).
- **One question can have several correct sections.** For "Can a business refuse my request to delete my data?", both searches ranked **§7022 Requests to Delete** (regulations) first and **§1798.105** (statute) around rank 12–15. §7022 is a correct answer too. **Implication for the question set:** gold labels must include every section that adds something to the answer, statute and regulations (later refined to the "unique content" rule in Section 13).
- §1798.105 lands inside the top 30, so the reranker (C3) gets a chance to promote it.

**Considered, not used (sparse):**
- **bm25s's built-in tokenizer and English stopword list.** It drops "not" and splits "1798.105" into pieces.
- **Rank-BM25 (`rank_bm25`).** Pure Python and slower, with no saving to disk. bm25s gives the same scores and can save the index.
- **Tuning k1/b on dev.** Too few dev questions to tune reliably.

**Chosen (C2):** BM25 (`bm25s`) with the custom tokenizer above. Fusion: Reciprocal Rank Fusion with k = 60 over the **top 30** from each retriever (30 matches the candidate pool C3 reranks). **Implemented (2026-12-06):** `fused_candidates()` / `retrieve_c2()` in `src/generate.py`.

**Result on dev (2026-12-06):** C2's top 5 was slightly worse than C1's (MRR 0.69 → 0.57; CI excludes 0). BM25 alone is weak on our plain-language questions (MRR 0.47 vs 0.69 dense), and equal-weight RRF lets it push good dense results down (e.g. dev-009). But the fused top-30 pool contains a gold section for 28 of 29 answerable questions vs 24 of 29 for dense alone, so C2's benefit is expected to appear after reranking (C3). Real users also rarely quote section numbers, which is where BM25 shines.

**Considered, not used:**
- **Weighted score fusion (α·dense + (1−α)·BM25).** Needs score normalization and tuning α on 40 dev questions, which risks overfitting. RRF needs no tuning (Cormack et al. 2009).
- **SPLADE / learned sparse retrieval.** Better than BM25 in benchmarks, but heavier. BM25 is the standard, explainable choice for exact legal terms.
- **Weighted RRF (e.g. dense counted twice) or a different k.** Would likely recover C1's top-5 on dev, but choosing weights after seeing the dev result is tuning on 29 questions. Kept as a documented variant; standard RRF stays the C2 condition.
- **BM25F (field weights for headings).** A small gain for extra complexity. The breadcrumb text already gives headings extra weight.

## 6. Query processing

**Chosen:** No query rewriting. The user's question goes straight to retrieval.

**Considered, not used:**
- **HyDE (generate a hypothetical answer, then embed it).** Could help with plain-language vs. legal-language mismatch, but it adds an LLM call and randomness before retrieval, which muddies the ablation.
- **Multi-query / query expansion.** Same reason. Hybrid retrieval plus reranking already address the vocabulary mismatch.
- **Query decomposition for multi-part questions.** Useful but complex. Future work, and a likely source of errors to discuss in error analysis.

## 7. Reranking

**Chosen (C3):** Cross-encoder `BAAI/bge-reranker-base` (~280M parameters, runs on a laptop CPU or MPS). Rerank the top-30 fused candidates and keep the top-5. Scores are computed once per question and cached.

**Implemented (2026-12-06):** `reranked_candidates()` / `retrieve_c3()` in `src/generate.py` (sentence-transformers `CrossEncoder`, max 512 tokens, sigmoid scores 0–1; ~1 s per question on Apple-silicon GPU). **Dev result:** Recall@5 0.59 (C2) → 0.68, Hit Rate@5 0.72 → 0.79, MRR 0.57 → 0.68; vs C0, Recall@5 +0.15 with a 95% CI of [+0.01, +0.31]. Answerable questions wrongly declined fell to 0–1 of 29. The base reranker was enough, so v2-m3 was not tried.

**Considered, not used:**
- **`BAAI/bge-reranker-v2-m3` (~570M).** Somewhat stronger, but about twice as slow on a laptop. Swap it in only if reranking turns out to be the main bottleneck on dev.
- **`cross-encoder/ms-marco-MiniLM-L-6-v2` (~22M).** Very fast but weaker. Fallback if a teammate's laptop struggles.
- **Cohere Rerank API.** Paid and a black box.
- **LLM-as-reranker (listwise/pointwise prompting).** Expensive and slow, and it adds LLM randomness to retrieval.
- **ColBERT (late interaction).** Strong, but more setup. A cross-encoder over 30 candidates is cheap at our scale.

## 8. Context construction (parent-child expansion)

**Chosen (C4):** For each of the top-5 child chunks, add its parent section, removing duplicates when several children share a parent. If a parent is over ~1,500 tokens, include the child plus its neighbouring subsections instead of the whole section. Citations are scored at the **section** level, with subsection accuracy reported as a secondary number.

**Implemented (2026-12-06):** `retrieve_c4()` in `src/generate.py`, token counts with the bge tokenizer. Large sections: start from the span covering all retrieved chunks of that section (or the best one if the span is too big) and add neighbouring C1 chunks on alternating sides until 1,500 tokens; repeated chunk headers and repeated lead-in lines are removed. The statute footnote stays out (as in C0–C3); prompt rule 5 handles `*` amounts. **Dev result:** 3.6 passages and ~3,200 tokens of law per question; gold-subsection citation recall 0.51 (C3) → 0.62, 95% CI of the difference [+0.04, +0.19]; citations to gold/related sections 82% → 88%.

**Considered, not used:**
- **Following cross-references automatically** (e.g. "as defined in Section 1798.140" → also retrieve 1798.140). Directly relevant to legal text, but complex. Deferred: we'll count how many errors come from unfollowed cross-references and report it as future work.
- **Always sending whole sections (no child level).** Makes retrieval less precise. The child/parent split gives precise retrieval and complete context.
- **Sliding window only (no parent).** Doesn't guarantee that exceptions in a sibling subsection come along.

## 9. Generation

**Chosen generator (2026-12-02): Claude Haiku 5.5** (`claude-haiku-5-5`, Anthropic API), effort `low`, adaptive thinking left on (the model's recommended setting), with the same prompt in every condition.
- **Why Haiku 5.5:** about $0.10 / $0.50 per million input/output tokens, so a full pass over all questions costs about $1 and we can re-run freely. A small model also makes enough mistakes for the later components (reranking, NLI check, decline classifier) to show measurable gains; a flagship model would hide them.
- **Pilot first:** 10 dev questions on C0. If Haiku doesn't follow the citation format reliably, move up to Claude Sonnet 5.5 (~$17 for everything) and record it here.
- **Reproducibility:** the current API no longer accepts `temperature` (it returns an error), so answers can vary slightly between calls. We save every answer with its model ID, API version and timestamp; all scoring reads the saved files, never fresh calls. We run C0 twice on dev and report run-to-run variation as the noise floor.

The prompt says to:
- answer only from the provided context
- cite every sentence in the form `[§ 1798.105(d)]`
- say "The provided CCPA text does not address this" when the context doesn't contain the answer
- caveat inflation-adjusted amounts marked `*`
- **not** write the "not legal advice" disclaimer: the application shows it instead. A disclaimer sentence has no supporting passage, so the NLI check (C5) and citation metrics would wrongly count it as unsupported.

All outputs are cached to JSONL so reruns cost nothing. **Implemented (2026-12-02):** `src/generate.py` (C0 retrieval). Output: `results/<condition>/<split>_<prompt version>_run<N>.jsonl`, one record per question with the retrieved chunk ids, model id, token usage and timestamp.

**Prompt frozen at `v3` (2026-12-06).** The pilot showed v1 sometimes put one citation at the end of a paragraph, which C5's sentence-level check can't use. v2 required a citation on every factual sentence or list item; v3 added a wrong/right example. Uncited factual sentences on the 10-question pilot fell from about 4 to 2; the remaining differences are within noise for 10 questions, so we stopped tuning to avoid fitting the prompt to the pilot. v3 is used unchanged for every condition.
- Considered, not used: **more prompt iterations** (gains within noise; overfits the pilot); **post-processing citations into the answer** (would change the model's output, which the generation metrics should reflect as-is).

**Considered, not used:**
- **Different prompts per condition.** Would confuse the effect of the prompt with the effect of each component.
- **Fine-tuning the generator / Self-RAG reflection tokens.** Needs training data and compute we don't have. We cite Self-RAG as related work.
- **Local open-weight generator (Llama/Qwen 7–8B).** Fully reproducible and free, but slow on a laptop (600 answers plus re-runs) and weaker at following citation instructions. Fallback only if the API budget becomes a problem.
- **A large frontier model as the generator** (Claude Opus 5.5 ~$34, GPT-6.2 Astra ~$68 for all generation). Better answers, but higher cost, and it already declines well and rarely invents facts, which leaves little room to show what C5/C6 add.
- **Mid-tier models (Claude Sonnet 5.5, GPT-6.2 Sol, ~$17).** Kept as the fallback if Haiku fails the pilot.
- **GPT-6 Luna / Gemini Flash.** Similar price and size to Haiku. Not chosen because the judge must come from a different family, and pairing an Anthropic generator with an OpenAI judge keeps us on two well-documented APIs.
- **Setting `thinking` to disabled.** Allowed on Haiku 5.5 at low effort, but the model's guidance is to use `effort` as the lever instead; low effort already keeps thinking (and cost) small.

## 10. Answer verification (NLI)

**Chosen (C5):** Split the answer into sentences. For each sentence, the premise is its cited chunk(s) (if a factual sentence has no citation of its own, the next citation in the same paragraph; if there is none, all retrieved passages), split into windows of 512 tokens or fewer, taking the highest entailment score across windows. NLI model: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (~184M parameters, fine on a laptop). Remove any sentence whose entailment probability is below a threshold tuned on dev. If every sentence is removed, the system declines. This step runs on C4's cached answers, so it needs no new LLM calls.

**Implemented (2026-12-06):** `src/verify_nli.py`. Additions found necessary during development: (1) the premise also includes the cited **subsection's own text with its parent lead-ins** (taking the max with the section windows), because windows over long definition lists separate a list item from its header; (2) **claim normalisation**: list items are joined to their lead-in sentence and attribution phrases ("Under the CCPA regulations, …") are dropped; (3) non-claims are skipped (statements about what the text doesn't cover, lead-ins, short verdicts). These cut removals on dev from 17% to 9% of claims.

**Threshold:** 0.5, **provisional**. With no sentence-level support labels yet, the threshold can't be tuned honestly; the judge's labels (Step 7) will set it. Scores are cached, so a new threshold needs no re-run.

**Dev result (threshold 0.5):** 9% of claims removed, ~half the answers edited, no answers turned into declines; completeness proxy 0.62 → 0.61. **Inspection suggests most removed sentences were correct** (e.g. dev-011 lost the $100–$750 damages and the cure rule). A controlled test (8 true, 6 false cleanly-worded claims) showed the base model is accurate on clean claims (8/8, 6/6) and the large model no better (5/6 false removed), so the difficulty is answer-style sentences: inflation notes added by prompt rule 5, sentences that depend on the previous one ("It also includes…"), and long multi-part sentences. If the judge confirms this, the report states that sentence-level NLI removed more supported than unsupported content; MiniCheck remains the main alternative to test.

**Judge calibration (2026-12-06):** the judge labelled 10 of 169 C4 claims unsupported. NLI removal precision against those labels is 0% at every threshold up to 0.5 and 11–13% at 0.7–0.9; C5 at 0.5 lowered judged correctness 0.60 → 0.57. Confirmed: on dev, sentence-level NLI filtering removes supported content at every threshold.

**MiniCheck tried (2026-12-06), as planned above:** `lytang/MiniCheck-DeBERTa-v3-Large` loaded directly with transformers (no extra package), selectable with `--checker minicheck`. Perfect on the controlled clean-claim set, but on C4's answers its AUC for flagging judge-unsupported claims is 0.59 (NLI: 0.39; chance 0.5); at threshold 0.5 it removes 22 claims of which 2 are unsupported (9% vs a 6% base rate). Neither checker is reliable for the subtle conflicts that make up all of our unsupported claims. Both results depend on the judge's labels, which the human check (Step 7.2) validates. **Human labels confirm it:** on the 30 hand-labelled claims, AUC for flagging human-unsupported claims is NLI 0.56 and MiniCheck 0.68; every subtle conflict passes NLI with entailment ≥ 0.94.

**Decision (2026-12-06): keep C5 as designed** (DeBERTa-v3-base NLI, threshold 0.5, frozen for the test run). Considered, not used: **switching to MiniCheck** (still removes mostly supported claims on dev); **setting the threshold near 0** (the literal dev optimum, but it turns C5 into a no-op chosen after seeing results). The report states that sentence-level verification hurt legal answers on dev and reports MiniCheck as a sensitivity analysis.

**Considered, not used:**
- **`DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (~435M).** More accurate NLI, but about 2–3× slower on a laptop. Try it on dev only if the base model misses obvious unsupported claims.
- **MiniCheck (Tang et al. 2024)**, a checker built specifically for whether text is grounded in documents. Could be more accurate than general NLI. **Try it on dev as a drop-in swap.** If it's clearly better, adopt it and record that here.
- **LLM-as-verifier / self-critique.** Uses the same kind of model that made the error, costs more, and is less transparent.
- **SelfCheckGPT (consistency across samples).** Needs several generations per question. It also checks consistency, not grounding in the source.
- **Regenerating the answer instead of deleting sentences.** Could read better, but makes the effect of this step harder to measure.

## 11. Decline (abstention) classifier

**Chosen (C6):** L2-regularized logistic regression on standardized features:
- top-1 reranker score; the gap between the top-1 and top-2 scores; mean of the top-5 reranker scores
- top BM25 score; top dense cosine score
- fraction of answer sentences that pass NLI; mean entailment score
- whether the LLM itself said "not addressed"
- overlap between the question's key terms and the retrieved text

Train on dev only, using leave-one-out or 5-fold cross-validation to pick the regularization strength and decision threshold. Report the coefficients to show which signals predict missing evidence.

**Implemented (2026-12-06):** `src/decline_classifier.py`. Leave-one-out predictions on dev; C chosen by 5-fold CV inside each training fold from {0.01, 0.1, 1, 10} (F1, class-balanced weights); decision threshold fixed at 0.5 rather than tuned (too few unanswerable questions to tune it as well). C6 only adds declines on top of C5. Final model trained on all dev questions saved to `results/c6/classifier.json` for the test run. **Dev result:** classifier F1 0.82 / 0.91 (runs 1/2) vs 0.48 for the single reranker-threshold baseline; on top of C5 it added one correct decline and no wrong ones. Strongest signals: the LLM's own "not covered" statement and NLI support; C = 0.01 chosen almost every fold, so coefficients are small. **The extra ~40 classifier-training questions were not created**; this is a limitation.

**Data fix:** 40 dev questions contain only ~12 unanswerable ones, which is too few. Add **~40 LLM-drafted, human-checked dev-only questions** (half unanswerable) for classifier training. They must never touch the test set.

**Considered, not used:**
- **A single threshold on the reranker score.** Simpler, and a useful sanity-check baseline to report, but it ignores the verification signals.
- **Gradient boosting / random forest.** Overfits on ~80 examples, and the results are harder to interpret.
- **Trusting only the LLM's own refusal.** Known to be unreliable, but kept as one feature.
- **Conformal prediction.** Gives a formal guarantee, but is overkill for 80 test questions.
- **Corrective RAG-style web fallback.** Contradicts our "official text only" rule.

## 12. Evaluation dataset

**Chosen:**
- ~120 hand-written questions: ~85 answerable, ~35 unanswerable.
- Split 40 dev / 80 test, stratified by question type, plus the extra dev-only classifier set above.
- **Answerable types:**
  - direct lookup
  - exception or negation ("When can a business refuse…")
  - definitions
  - multiple sections
  - provisions new in 2026 (ADMT, risk assessments, cybersecurity audits)
- **Unanswerable types:**
  - other laws (GDPR, Virginia)
  - plausible-sounding provisions that don't exist
  - company-specific facts
  - questions that need legal judgment
- Each question records its gold section(s), subsection(s), a reference answer, its type, and who wrote it.
- ~~About 20 questions are labelled by both of us to check agreement.~~ **Skipped (2026-12-06).** Instead, the rows were split between two human reviewers (Thameem: 23, Vishal: 18; see `reviewed_by`), plus AI cross-checks (ChatGPT and two independent Claude agents), all logged in `eval/dev_review_log.csv`. Reported as a limitation: each row has one human reviewer, so there is no inter-annotator agreement figure for the gold labels.

**Progress (2026-11-30):** 40 **dev** questions drafted by Claude from the corpus text, and `eval/QUESTION_GUIDE.md` explains how to review them. **2026-12-06:** Thameem reviewed all 40 rows (gold labels and reference answers corrected and extended); Claude proposed plain-language rewrites of six questions and an independent agent re-checked every row. The single current file is `eval/dev_questions.csv`; earlier versions are in git history.
- **Mix (as first drafted):** 28 answerable and 12 unanswerable. After review: 41 rows, 29 answerable and 12 unanswerable.
  - 6 are on new 2026 topics (cybersecurity audits, risk assessments, ADMT, insurance).
  - 7 are exception or negation questions.
  - 3 expect an answer with a caveat because they involve inflation-adjusted `*` amounts.
- **Checks done:** every gold id exists in the corpus, and every reference answer was written from text read during drafting.
- **Status: reviewed (2026-12-06).** All 41 rows, including every AI-suggested change, were accepted together by the human reviewers. The dev set becomes `final` when the full pipeline is frozen.
- **Test set (80 questions): AI-assisted generation (2026-12-06).** The plan was for the team to write the test set without an LLM. In the end, Thameem generated the questions with ChatGPT's help, using official FAQs (California AG: 37 links; CPPA: 16) and law-firm guidance (14 links; 1 Justia) as starting points, and reviewed all 80 rows (`status=reviewed`, `reviewed_by=Thameem`). Sources and design notes per question are in `eval/test_question_research_map.csv` (12 rows have no URL: "topic cross-reference only").
  - **Composition:** 56 answerable, 24 unanswerable, 20 on 2026 topics.
  - **Limitations to report:** (1) LLM-drafted questions may share LLM-style wording, which can make retrieval and answering easier than with real user questions, the risk the original plan avoided. (2) The research map lists the conditions each question targets, so the set may lean towards the failure modes the later conditions address. (3) The generator (Claude) and the question drafter (ChatGPT) are different model families, which limits but doesn't remove the shared-style effect; the judge (GPT-6.2 Sol) is from the same family as the drafter.
  - **Kept clean:** the questions were written after the pipeline was frozen on dev, and Claude did not read the question text before the test run (only ids and gold section ids were checked; 14 spreadsheet-damaged ids such as `1798.14` were restored to `1798.140`).
- Each unanswerable question was checked for absence by searching the corpus (e.g. "GDPR", "Data Protection Officer" and "chatbot" have 0 hits). Several are deliberately "tempting", with nearby related text (HIPAA exemptions, the "outside of California" exemption, audit requirements), to test the decline step properly.

**Considered, not used:**
- **Questions fully generated by an LLM.** Risk of being too easy and matching the model's own wording. Used only for the extra classifier-training set, after human review.
- **Reusing PrivacyQA / LegalBench-RAG.** Different documents, and they don't cover 2026 law. They stay as related work.

## 13. Metrics & statistics

**Chosen:**
- **Retrieval (section level, answerable questions only; `eval/score_retrieval.py`):**
  - **Recall@5 (primary):** share of a question's gold sections that appear among the sections of the top 5 chunks, averaged over questions.
  - **Hit Rate@5:** 1 if at least one gold section is in the top 5, else 0. Often loosely called "recall" in RAG papers; we report both under their exact names. They are identical for single-gold questions.
  - **MRR:** 1 / rank of the first chunk containing any gold section.
  - **Gold convention (2026-12-06):** gold sections are **complementary**: a section is gold only if the reference answer needs something unique from it; restatements and indirect sections go in `check_also`. So Recall@5 measures completeness of evidence and Hit Rate@5 measures whether any evidence was found. On the 10-question C0 pilot (scored against the reviewed gold labels) Recall@5 was 0.32 and Hit Rate@5 was 0.60, so the distinction matters.
  - Considered, not used: **keeping all overlapping sections as gold** (penalises correct retrievals on rows like dev-001); **a sidecar file of interchangeable "OR-groups"** (more precise, but an extra file to maintain for few rows).
- **Correctness:** an LLM judge from a **different model family than the generator** scores each answer correct, partial or incorrect against the reference. A human (Thameem) hand-scores ~30 answers, and we report the judge's agreement with those grades (Cohen's κ).
  - **Implemented (2026-12-06):** `eval/judge.py` (`gpt-6.2-sol`, reasoning effort medium, strict JSON schema); claims are pre-split exactly as the NLI step splits them so judge labels align with NLI scores; partial declines are a separate response type. Dev run 1 of C0–C6 cost ~$1.80. Results in the roadmap, Step 7.1.
  - **Judge chosen (2026-12-02): OpenAI GPT-6.2 Sol** (~$2 / $10 per million tokens, ~$10–20 for all judging). It is stronger than the generator (a judge weaker than the model it grades isn't credible) and from a different family, which avoids a model favouring its own family's answers. Prices came from third-party listings; confirm on OpenAI's pricing page before the full runs.
  - **Human check (2026-12-06):** Thameem graded 30 answers and labelled 30 claims blind (`eval/human_check/`). Correctness κ 0.95 (97% agreement), response type κ 0.84 (the 3 disagreements are answers that decline one part of the question: human partial_decline, judge full_answer), claim support κ 0.71 (human agreed with 9 of 10 judge-unsupported claims; 3 of 4 disagreements are uncited claims that the human held to the cited text and the judge checked against all passages). Judge kept as the primary correctness measure.
  - Considered, not used: **GPT-6.2 Astra** (~4× the cost, not needed for a reference-based judgment), **a Gemini Pro model** (equally valid; we chose one provider to keep setup simple), **a Claude model as judge** (same family as the generator).
- **Unsupported claims:** counted per answer using the RAGTruth categories.
- **Citations:** precision (primary) and recall (secondary).
- **Declining:** precision, recall and F1 on unanswerable questions, plus the rate of wrongly declining answerable ones.
- **Statistics:** paired bootstrap over questions (10,000 resamples), 95% confidence intervals for each step (C_n vs C_{n−1}) and for C6 vs C0.
- Also log latency and cost per condition.

**Considered, not used:**
- **The RAGAS library as the main metrics.** Its scores depend on an LLM and are harder to interpret. We borrow its ideas but compute our own transparent metrics.
- **BLEU / ROUGE / BERTScore.** Correlate poorly with whether a legal answer is correct.
- **Human-only grading.** Too slow for 7 conditions × 80 questions. Human scoring is used to check the judge instead.
- **McNemar / t-tests.** Bootstrap handles our metrics, including ratio metrics, more uniformly.

## 14. Tooling & engineering

**Chosen:**
- Plain Python with sentence-transformers, transformers, FAISS, bm25s, scikit-learn and PyMuPDF
- One config file per condition
- All intermediate results (chunks, retrieval results, generations, judge scores) cached as JSONL
- Runs on our laptops: `faiss-cpu`, and PyTorch with `device="mps"` on Apple Silicon or the CPU otherwise (see Section 0)
- Git repository for code and the question set

**Considered, not used:**
- **LangChain / LlamaIndex / Haystack.** Faster to prototype, but they hide defaults like chunking, prompts and retries. That makes the step-by-step comparison less controlled and harder to describe in the report.
- **Hosted experiment trackers (W&B, MLflow).** Nice to have, but JSONL files plus a results table are enough here.

## 15. Demo frontend (planned final step)

**Chosen:** a small **Streamlit** app (`app.py`), built **after** the evaluation is finished. It's for the presentation and for showing the system to others; it isn't part of the research results. It calls the finished pipeline functions (search, rerank, generate, verify, decline) and adds no logic of its own.

**What it shows:**
- a question box and the answer, with citations like `[§ 1798.105(d)(1)]`
- the retrieved chunks with their scores, so a viewer can see *why* it answered that way
- a **condition selector (C0–C6)** to run the same question through the baseline and the full pipeline side by side
- a clear decline message ("The provided CCPA text does not address this") with the classifier's confidence
- a permanent "Research prototype, not legal advice" banner

**Runs:** locally with `streamlit run app.py`. If we want a shareable link, deploy to Streamlit Community Cloud or Hugging Face Spaces (free CPU tier is enough for our ~300M-parameter models), with the LLM API key stored in the host's secrets settings, never in the code.

**Out of scope:** logins, a database, chat history, saving user questions, and production hardening.

**Budget rule (2026-12-05):** no API credit is spent on the demo until the evaluation is finished and Thameem confirms. Evaluation runs get the budget first. If credit runs low, the demo switches to **replay mode**: it shows the saved answers from `results/` for the dev/test questions (C0 vs C6 side by side) and makes no live LLM calls. Retrieval, reranking and NLI are local models, so they can still run live for free. Replay mode works the same in Streamlit or Gradio; the framework choice doesn't change token cost.

**Implemented (2026-12-06): `app.py`, live mode** (Thameem confirmed the demo should run the real pipeline on new questions). Each question runs C1 retrieval → hybrid search → reranking → parent sections (C4) → Claude Haiku 5.5 (~$0.001), then the NLI check (C5) and the saved decline classifier (C6) locally. **Default view is C4**, the best condition on test (correctness 0.81); C5/C6 are shown as warnings (unconfirmed sentences, chance the text doesn't answer) rather than applied, because applying them lowered correctness. A sidebar switch shows the full C6 output, and a checkbox adds the C0 baseline side by side (one more API call). Cost guards: 25 questions per browser session, 500-character questions, answers cached per question. Tested offline with a saved answer in place of the API call.

**Considered, not used:**
- **Gradio.** Equally simple, but Streamlit is easier to lay out with evidence panels and a condition selector beside the answer.
- **Custom web app (React/Next.js + FastAPI).** Weeks of extra work for no research value.
- **No demo at all.** It saves half a day, but a live side-by-side of C0 and C6 shows the study's result much more clearly than a table.
- **Building the demo early.** It would take time the question set and experiments need, and would have to be rebuilt as the pipeline changes.

---

## Changelog
- 2026-11-29: Created the log. Added parent-section expansion (C4) beyond the original P.3 proposal. Added a 50-token overlap to the baseline. Added a dev-only extra question set for the decline classifier. Chose the reranker and NLI models.
- 2026-11-29: Laptop-only compute constraint added (Section 0). Reranker changed from bge-reranker-v2-m3 to bge-reranker-base, and NLI from DeBERTa-v3-large to DeBERTa-v3-base. C5/C6 now reuse C4's answers (no new generation). Colab is now a backup only.
- 2026-11-29: Added Section 0b, which separates methods dropped only because of compute or cost from those dropped for other reasons, with a draft summary for the professor.
- 2026-11-30: Parser implemented and independently checked (Section 2). The statute footnote is now stored as a separate field, with a follow-up for the answering prompt and the question set.
- 2026-12-02: Generator chosen: Claude Haiku 5.5 at low effort (Section 9). Judge chosen: GPT-6.2 Sol (Section 13). "Temperature 0" dropped because the current API no longer accepts it; replaced by saving all outputs and measuring run-to-run variation.
- 2026-12-06: C5 frozen as designed (NLI, 0.5); harm reported as a negative finding.
- 2026-12-06: MiniCheck tested as the alternative C5 checker: AUC 0.59 vs 0.39 for NLI against judge labels; neither reliable. C5 decision pending.
- 2026-12-06: LLM judge run on dev run 1 of C0–C6 (~$1.80). Correctness 0.40 (C0) → 0.60 (C4); C0 → C6 +0.17, CI excludes 0. Hallucination rare (90–96% claims supported, all unsupported claims are subtle conflicts); main failure is under-answering. NLI calibration: C5 removals are 0% precise up to threshold 0.5.
- 2026-12-06: C6 run on dev (leave-one-out logistic regression): classifier F1 0.82/0.91 vs 0.48 for a reranker-threshold baseline; on top of C5 adds one correct decline. Dev ladder C0–C6 complete; next steps need the judge (Step 7) and the test questions.
- 2026-12-06: C5 run on dev (NLI over C4 answers, provisional threshold 0.5): 9% of claims removed, mostly correct ones on inspection; threshold to be set from judge labels. Base vs large NLI compared on a controlled set (base is fine on clean claims).
- 2026-12-06: C4 run on dev: parent-section expansion raises gold-subsection citation recall 0.51 → 0.62 (C0 0.31) at ~2.6× input tokens. Added this completeness proxy to `eval/compare_conditions.py` until the judge exists.
- 2026-12-06: C3 run on dev: reranking C2's 30 candidates gives Recall@5 0.68 (C0 0.53; first CI excluding 0 vs C0), wrong declines 0–1/29.
- 2026-12-06: C2 run on dev: top-5 retrieval slightly worse than C1 (MRR 0.69 → 0.57, CI excludes 0) because BM25 is weak on plain-language questions and RRF weights it equally; but the fused top-30 pool contains gold for 28/29 questions vs 24/29 for dense alone, which C3 reranks. RRF weights deliberately not tuned after seeing the result.
- 2026-12-06: C1 run on dev (Recall@5 0.53 → 0.62, MRR 0.53 → 0.69, 45% fewer input tokens; CIs include 0). Found that exact-sentence decline matching misses "partial declines"; decline scoring to move to the judge (Step 7).
- 2026-12-06: Prompt frozen at v3 (one citation per factual sentence, with an example); result files now include the prompt version. C5 premise rule for uncited sentences added (Section 10).
- 2026-12-06: Dev questions reviewed in four rounds (Thameem's review; Claude plain-language rewrites and an independent agent check; ChatGPT's review cross-checked by a second independent agent; Thameem's decisions). Now 41 rows (dev-041 added for the CPI adjustment rule). All changes are in `eval/dev_review_log.csv`; all rows were then marked `reviewed`, with all logged changes accepted together. Retrieval metrics now report Recall@5 (primary) and Hit Rate@5 separately, with a "gold = unique content" convention (Section 13).
- 2026-12-06: Human check of the judge (Step 7.2): correctness κ 0.95, response type κ 0.84, claim support κ 0.71 on 30 + 30 items. The C5 negative finding holds with human labels.
- 2026-12-06: Test set added (80 questions, AI-assisted generation with ChatGPT, reviewed by Thameem; sources in `eval/test_question_research_map.csv`). Changes the original no-LLM plan; limitations recorded in Section 12.
- 2026-12-06: Final test run (80 questions, frozen setup, one run). Correctness C0 0.64 → C4 0.81 (+0.17, CI [+0.06, +0.28]); C5 −0.05 and C6 −0.01 after C4; C0→C6 +0.11 [−0.02, +0.23]. Recall@5 C0 0.71 → C3 0.86. Unanswerable handled correctly 100% in every condition. C6 test path added: applies the saved dev classifier without refitting.
- 2026-12-06: Streamlit demo built (`app.py`, live mode; C4 answer by default with C5/C6 shown as warnings; optional C0 comparison; per-session cost guard).
