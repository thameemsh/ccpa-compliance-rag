"""Build the search indexes for C0 and C1 chunks, and load them back.

For each chunk set (c0 = fixed windows, c1 = section-aware) this builds:
  * a dense index: bge-base-en-v1.5 embeddings (768 numbers per chunk),
    normalised, in a FAISS IndexFlatIP -> exact cosine-similarity search;
  * a BM25 keyword index (bm25s) with a legal-text tokenizer that keeps section
    numbers like "1798.105" and "7001" as single words.

Files go to data/index/<c0|c1>/ (git-ignored; rebuild with this script):
  dense.faiss      FAISS index, row i = chunk_ids[i]
  chunk_ids.json   row -> chunk_id mapping (shared by dense and BM25)
  bm25/            bm25s index files
  manifest.json    model, settings, counts, and a hash of the chunk file used

Usage:
  python src/indexing.py            # build both indexes, then run a smoke test
  python src/indexing.py --test     # smoke test only (indexes must exist)

Other code should use: load_index(name), search_dense(...), search_bm25(...),
and bm25_tokenize(...) so queries are processed exactly like the chunks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import bm25s
import faiss
import numpy as np
import Stemmer

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
INDEX_DIR = ROOT / "data" / "index"

CHUNK_FILES = {"c0": PROC / "chunks_c0_fixed.jsonl", "c1": PROC / "chunks_c1_section.jsonl"}

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
# bge v1.5: add this instruction to *queries only* (not to the chunks).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

BM25_K1, BM25_B = 1.5, 0.75  # standard defaults; not tuned (avoids overfitting dev)

# --------------------------------------------------------------------------
# BM25 tokenizer
# --------------------------------------------------------------------------
# Keep: section numbers ("1798.105", "1798.199.100", "7001"), words, numbers.
# Lowercase, drop common function words, and stem ("deletion" -> "delet",
# "delete" -> "delet") so plain-language questions match legal wording.
# Negation/exception words are deliberately KEPT as search terms.
TOKEN_RE = re.compile(r"\d+(?:\.\d+)+|\d+|[a-z]+(?:['’][a-z]+)?")
KEEP = {"not", "no", "nor", "except", "unless", "without", "only"}
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "by", "for", "with",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "this",
    "that", "these", "those", "which", "who", "whom", "whose", "what", "when", "where",
    "how", "why", "do", "does", "did", "can", "could", "would", "should", "may", "might",
    "will", "shall", "must", "has", "have", "had", "i", "me", "my", "we", "our", "you",
    "your", "he", "she", "they", "them", "their", "his", "her", "there", "here", "if",
    "then", "than", "so", "such", "any", "all", "each", "other", "into", "about", "under",
    "pursuant", "also", "same", "both", "either", "s",
} - KEEP
_stemmer = Stemmer.Stemmer("english")


def bm25_tokenize(text: str) -> list[str]:
    toks = TOKEN_RE.findall(text.lower().replace("§", " "))
    words = [t for t in toks if t not in STOPWORDS]
    # Stem words only; leave numbers / section ids untouched.
    return [t if t[0].isdigit() else _stemmer.stemWord(t) for t in words]


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------

def load_chunks(name: str) -> list[dict]:
    with open(CHUNK_FILES[name], encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_embedder():
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    return SentenceTransformer(EMBED_MODEL, device=device), device


def build(name: str, model, device: str) -> dict:
    chunks = load_chunks(name)
    texts = [c["text"] for c in chunks]
    out = INDEX_DIR / name
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    emb = model.encode(texts, batch_size=32, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True).astype("float32")
    dense = faiss.IndexFlatIP(emb.shape[1])
    dense.add(emb)
    faiss.write_index(dense, str(out / "dense.faiss"))
    t_dense = time.time() - t0

    t0 = time.time()
    bm25 = bm25s.BM25(k1=BM25_K1, b=BM25_B)
    bm25.index([bm25_tokenize(t) for t in texts], show_progress=False)
    bm25.save(str(out / "bm25"), show_progress=False)
    t_bm25 = time.time() - t0

    (out / "chunk_ids.json").write_text(json.dumps([c["chunk_id"] for c in chunks]))
    manifest = {
        "name": name,
        "chunk_file": str(CHUNK_FILES[name].relative_to(ROOT)),
        "chunk_file_sha256": file_sha256(CHUNK_FILES[name]),
        "n_chunks": len(chunks),
        "embed_model": EMBED_MODEL,
        "embed_dim": int(emb.shape[1]),
        "query_prefix": QUERY_PREFIX,
        "faiss_index": "IndexFlatIP (exact, cosine on normalised vectors)",
        "bm25": {"library": f"bm25s {bm25s.__version__}", "k1": BM25_K1, "b": BM25_B,
                 "tokenizer": "lowercase, keep section numbers, drop stopwords (keep negations), Snowball stem"},
        "device": device,
        "seconds": {"dense": round(t_dense, 1), "bm25": round(t_bm25, 2)},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


# --------------------------------------------------------------------------
# Load + search (used by the retrieval code later)
# --------------------------------------------------------------------------

def load_index(name: str) -> dict:
    d = INDEX_DIR / name
    manifest = json.loads((d / "manifest.json").read_text())
    if manifest["chunk_file_sha256"] != file_sha256(CHUNK_FILES[name]):
        raise RuntimeError(f"{name}: chunk file changed since the index was built; "
                           f"rerun `python src/indexing.py`.")
    chunks = {c["chunk_id"]: c for c in load_chunks(name)}
    return {
        "name": name,
        "manifest": manifest,
        "chunk_ids": json.loads((d / "chunk_ids.json").read_text()),
        "chunks": chunks,
        "dense": faiss.read_index(str(d / "dense.faiss")),
        "bm25": bm25s.BM25.load(str(d / "bm25"), show_progress=False),
    }


def search_dense(idx: dict, model, query: str, k: int = 50) -> list[tuple[str, float]]:
    q = model.encode([QUERY_PREFIX + query], normalize_embeddings=True,
                     convert_to_numpy=True).astype("float32")
    scores, rows = idx["dense"].search(q, k)
    return [(idx["chunk_ids"][r], float(s)) for r, s in zip(rows[0], scores[0]) if r >= 0]


def search_bm25(idx: dict, query: str, k: int = 50) -> list[tuple[str, float]]:
    toks = bm25_tokenize(query)
    if not toks:
        return []
    k = min(k, len(idx["chunk_ids"]))
    rows, scores = idx["bm25"].retrieve([toks], k=k, show_progress=False)
    return [(idx["chunk_ids"][r], float(s)) for r, s in zip(rows[0], scores[0]) if s > 0]


# --------------------------------------------------------------------------
# Smoke test: a few questions where we know the right section
# --------------------------------------------------------------------------

SMOKE = [
    ("Can a business refuse my request to delete my data?", "1798.105"),
    ("What counts as automated decisionmaking technology?", "7001"),
    ("How many days does a business have to respond to a consumer request?", "1798.130"),
    ("What does section 1798.120 say?", "1798.120"),
    ("When must a business complete a cybersecurity audit?", "7121"),
]


def smoke_test(model):
    for name in ("c0", "c1"):
        idx = load_index(name)
        print(f"\n=== {name.upper()} ({idx['manifest']['n_chunks']} chunks) — top-5 sections; ✓ = expected section found")
        for q, gold in SMOKE:
            for label, hits in (("dense", search_dense(idx, model, q, 5)), ("bm25 ", search_bm25(idx, q, 5))):
                secs = []
                for cid, _ in hits:
                    for s in idx["chunks"][cid]["sections"]:
                        if s not in secs:
                            secs.append(s)
                mark = "✓" if gold in secs else "✗"
                print(f"  {mark} {label} | {q[:55]:55s} | gold {gold:9s} | {secs[:6]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="only run the smoke test")
    args = ap.parse_args()
    model, device = get_embedder()
    if not args.test:
        for name in ("c0", "c1"):
            m = build(name, model, device)
            print(f"[{name}] {m['n_chunks']} chunks | dim {m['embed_dim']} | device {device} | "
                  f"dense {m['seconds']['dense']}s | bm25 {m['seconds']['bm25']}s")
    smoke_test(model)


if __name__ == "__main__":
    main()
