"""Live smoke test for the Gemini → ChromaDB RAG pipeline.

Requires a real GEMINI_API_KEY in backend/.env (or the environment).
Run from the backend folder:
    .\\.venv-chroma\\Scripts\\python.exe -m scripts.smoke_gemini

It writes ONLY to backend/data/chroma_smoke/ (never touches the real
data/chroma_db/ collections or uploaded PDFs).
"""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.retrieval.chroma_retriever import ChromaRetriever  # noqa: E402
from app.retrieval.embeddings import EmbeddingError, GeminiEmbedder, make_embedder  # noqa: E402


def main() -> int:
    print("=== Gemini → ChromaDB smoke test ===")
    try:
        embedder = make_embedder()
    except EmbeddingError as exc:
        print(f"FAIL: {exc}")
        return 1

    if not isinstance(embedder, GeminiEmbedder):
        print(f"FAIL: expected GeminiEmbedder, got {type(embedder).__name__} "
              "(check EMBEDDING_PROVIDER)")
        return 1

    print(f"model={embedder.model}  dim={embedder.dimension}")

    # 1) direct embedding check
    vec = embedder.embed_query("Total revenue from operations was 4,37,927 crore")
    print(f"1) embed_query OK — {len(vec)} dims")

    docs = [
        "The company has 80,000 employees across 12 plants.",
        "Risk: rising steel prices may reduce profit margins next year.",
    ]
    vectors = embedder.embed_documents(docs)
    assert len(vectors) == 2 and len(vectors[0]) == len(vec)
    print("2) embed_documents OK — 2 docs, consistent dimensions")

    # 2) index + retrieve through ChromaDB
    r = ChromaRetriever(persist_dir=str(BACKEND_ROOT / "data" / "chroma_smoke"), embedder=embedder)
    r.clear("A")
    r.clear("B")
    added = r.index_chunks("A", [
        {"chunk_id": "A_smoke_p010_c000", "company": "A", "document_name": "demo_a.pdf",
         "page": 10, "sha256": "smoke", "text": "Total revenue from operations was 4,37,927 crore"},
        {"chunk_id": "A_smoke_p025_c000", "company": "A", "document_name": "demo_a.pdf",
         "page": 25, "sha256": "smoke", "text": "The company has 80,000 employees across 12 plants."},
        {"chunk_id": "A_smoke_p060_c000", "company": "A", "document_name": "demo_a.pdf",
         "page": 60, "sha256": "smoke", "text": "Risk: rising steel prices may reduce profit margins."},
    ])
    r.index_chunks("B", [
        {"chunk_id": "B_smoke_p005_c000", "company": "B", "document_name": "demo_b.pdf",
         "page": 5, "sha256": "smoke-b", "text": "Tractor sales revenue grew in rural markets"},
    ])
    print(f"3) indexed OK — A: {added} new, A total: {r.count('A')}, B total: {r.count('B')}")

    hits = r.search("A", "how much money did they earn?", k=2)
    if not hits:
        print("FAIL: no hits")
        return 1
    print("4) retrieval OK (Company A):")
    for hit in hits:
        print(f"   score={hit['score']:.4f} page={hit['page']} {hit['text'][:70]}")

    b_hits = r.search("B", "how much money did they earn?", k=2)
    if any(not h["chunk_id"].startswith("B_") for h in b_hits):
        print("FAIL: isolation broken — B search returned A chunks")
        return 1
    print("5) isolation OK — A and B collections never mix")
    print("\nOK — Gemini RAG smoke passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
