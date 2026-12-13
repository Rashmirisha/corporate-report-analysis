"""Safe re-indexing of existing uploaded PDFs with the CURRENT embedder.

Why this exists: embedding spaces are incompatible across models
(Ollama nomic-embed-text vs gemini-embedding-2 vs gemini-embedding-001).
Old vectors must never be mixed with new ones. This script re-ingests the
PDFs already stored under backend/data/uploads/<company>/<sha256>.pdf and
regenerates each company's Chroma collection with the current embedder
(Gemini by default). Uploaded PDF files are NEVER modified or deleted —
only the vector data in data/chroma_db is regenerated.

Run from the backend folder (needs GEMINI_API_KEY in backend/.env):
    .\\.venv-chroma\\Scripts\\python.exe -m scripts.reindex_chroma

Dry run (no writes, just shows what would be re-indexed):
    .\\.venv-chroma\\Scripts\\python.exe -m scripts.reindex_chroma --dry-run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ingest.pipeline import IngestError, ingest_pdf_bytes  # noqa: E402
from app.retrieval.chroma_retriever import ChromaRetriever  # noqa: E402
from app.retrieval.embeddings import EmbeddingError, make_embedder  # noqa: E402

UPLOADS_ROOT = BACKEND_ROOT / "data" / "uploads"
CHROMA_DIR = BACKEND_ROOT / "data" / "chroma_db"


def _collect_company_chunks(company: str, limit: int | None = None) -> list:
    """Re-ingest stored PDFs for a company and return fresh chunks.

    Real annual reports are slow to parse (a 590-page PDF ≈ 3–4 min with
    pdfplumber), so `limit` can cap the number of PDFs per company.
    """
    company_dir = UPLOADS_ROOT / company
    if not company_dir.exists():
        return []
    pdfs = sorted(company_dir.glob("*.pdf"))
    if limit is not None:
        pdfs = pdfs[:limit]
    chunks, docs = [], 0
    for pdf in pdfs:
        print(f"  - parsing {pdf.name} ({pdf.stat().st_size / 1024:.1f} KB) ...", flush=True)
        try:
            state = ingest_pdf_bytes(
                content=pdf.read_bytes(),
                company=company,
                uploads_root=UPLOADS_ROOT,
                document_name=pdf.name,
            )
        except IngestError as exc:
            print(f"    ! skipping: {exc}")
            continue
        chunks.extend(state.chunks)
        docs += 1
        print(f"    {len(state.chunks)} chunks, {len(state.tables)} tables", flush=True)
    if docs:
        print(f"  = {company}: {docs} document(s), {len(chunks)} chunks")
    return chunks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="scan only, no writes")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="max PDFs per company (useful for a quick first run)",
    )
    args = parser.parse_args()

    print("=== ChromaDB re-index with current embedder ===")
    try:
        embedder = make_embedder()
    except EmbeddingError as exc:
        print(f"FAIL: {exc}")
        return 1

    print(f"embedder: {type(embedder).__name__} model={getattr(embedder, 'model', '?')} "
          f"dim={getattr(embedder, 'dimension', '?')}")
    if args.dry_run:
        print("(dry run — nothing will be written)\n")

    retriever = ChromaRetriever(persist_dir=str(CHROMA_DIR), embedder=embedder)

    exit_code = 0
    for company in ("A", "B"):
        print(f"\nCompany {company}: scanning {UPLOADS_ROOT / company}", flush=True)
        chunks = _collect_company_chunks(company, limit=args.limit)
        if not chunks:
            print(f"  = Company {company}: no uploaded PDFs found — nothing to do")
            continue

        before = retriever.embedding_info(company)
        if before["count"]:
            print(f"  current collection: {before['count']} vectors, "
                  f"model={before['embedding_model']}")

        if args.dry_run:
            print(f"  would re-embed {len(chunks)} chunks with {embedder.model}")
            continue

        try:
            added = retriever.reindex_company(company, chunks)
        except EmbeddingError as exc:
            print(f"  FAIL: {exc}")
            exit_code = 1
            continue
        info = retriever.embedding_info(company)
        print(f"  re-indexed {added} chunks → {info['count']} vectors, "
              f"model={info['embedding_model']}, dim={info['embedding_dim']}")

        # quick sanity: a semantic query must return this company's chunks
        hits = retriever.search(company, "revenue from operations", k=1)
        if hits:
            h = hits[0]
            print(f"  sanity query OK: {h['chunk_id']} page={h['page']} score={h['score']}")
        else:
            print("  sanity query returned no hits (collection may be small)")

    print("\n" + ("OK — re-index complete." if not args.dry_run else "OK — dry run complete."))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
