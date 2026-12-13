"""Targeted, safe, resumable re-indexing of the TWO genuine annual reports.

Unlike ``reindex_chroma.py`` (which re-ingests EVERY PDF in uploads/ for
both companies), this script processes EXACTLY the production manifest:

  Company A: Tata Motors  - SHA 5e909788...e360
  Company B: Mahindra     - SHA 467c23a8...70a8

Safety guarantees:

* Original PDFs on disk are only READ (hash verified before ingestion).
* Synthetic fixtures and unrelated uploads are never indexed.
* The active Chroma collection is NOT cleared up-front. Vectors are built
  in ``company_<x>__staging``, validated, and only then copied into the
  active collection (see ``ChromaRetriever.reindex_company``).
* Progress survives interruptions: already-embedded ids are skipped on the
  next run (``--resume`` is the default).
* The script stops at the first failure, exits non-zero, and never prints a
  success banner for an incomplete/failed run.

Exit codes:
    0  every requested company was fully indexed and verified
    1  a failure occurred (embedding, validation or post-check)
    2  Gemini daily quota exhausted — staging preserved, resume later
    3  intentionally incomplete (``--max-new-texts`` reached); resume later

Usage (from the backend folder):
    # Inspect current state only (no writes):
    .\\.venv-chroma\\Scripts\\python.exe -m scripts.reindex_targeted --verify-only

    # Dry run (ingest + count, no writes):
    .\\.venv-chroma\\Scripts\\python.exe -m scripts.reindex_targeted --dry-run

    # Index both companies (resumable, stops on quota):
    .\\.venv-chroma\\Scripts\\python.exe -m scripts.reindex_targeted

    # Stay under a daily quota window (e.g. ~900 new texts):
    .\\.venv-chroma\\Scripts\\python.exe -m scripts.reindex_targeted --max-new-texts 900

    # Rebuild staging from scratch instead of resuming:
    .\\.venv-chroma\\Scripts\\python.exe -m scripts.reindex_targeted --no-resume
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.bootstrap import (  # noqa: E402
    PRODUCTION_MANIFEST,
    load_or_ingest,
    locate_target,
)
from app.retrieval.chroma_retriever import ChromaRetriever  # noqa: E402
from app.retrieval.embeddings import (  # noqa: E402
    EmbeddingError,
    EmbeddingQuotaExhausted,
    make_embedder,
)

UPLOADS_ROOT = BACKEND_ROOT / "data" / "uploads"
CHROMA_DIR = BACKEND_ROOT / "data" / "chroma_db"

TARGETS = PRODUCTION_MANIFEST


def _verify_company(r: ChromaRetriever, company: str, state) -> dict:
    expected_pages = {c.page_number for c in state.chunks}
    return r.verify_collection(
        company,
        expected_count=len(state.chunks),
        expected_pages=expected_pages,
        expected_sha=state.source.document_sha256,
    )


def _print_verification(v: dict) -> None:
    print("    collection:      %s" % v.get("collection"))
    print("    count:           %s" % v.get("count"))
    print("    model:           %s (active %s)" % (v.get("embedding_model"), v.get("active_model")))
    print("    dim:             %s (active %s)" % (v.get("embedding_dim"), v.get("active_dim")))
    print("    pages indexed:   %s (min=%s max=%s)" % (
        v.get("pages_indexed"), v.get("min_page"), v.get("max_page")))
    print("    documents:       %s" % (v.get("documents"),))
    print("    shas:            %s" % (v.get("shas"),))
    print("    foreign vectors: %s" % v.get("foreign_vectors"))
    if v.get("problems"):
        for problem in v["problems"]:
            print("    PROBLEM: %s" % problem)


def _process(
    company: str,
    r: ChromaRetriever,
    *,
    dry_run: bool,
    verify_only: bool,
    batch_size: int,
    max_new_texts: int | None,
    resume: bool,
    use_cache: bool,
) -> tuple[str, str]:
    """Return (status, detail) with status in complete/partial/failed/quota."""
    entry = TARGETS[company]
    sha = entry["sha256"]
    print("\n" + "=" * 80)
    print("Company %s - %s" % (company, entry["company_label"]))
    print("SHA-256: %s" % sha)
    print("=" * 80)

    # Hash-verify the on-disk PDF first (read-only).
    pdf = locate_target(company)
    print("PDF verified: %s (%d bytes)" % (pdf, pdf.stat().st_size))

    if verify_only:
        v = r.verify_collection(company)
        print("VERIFY-ONLY (no writes):")
        _print_verification(v)
        info = r.embedding_info(company)
        print("    staging:         %s vectors" % info["staging_count"])
        return "complete", "verify-only"

    print("Loading state%s..." % ("" if use_cache else " (cache disabled)"))
    t0 = time.time()
    load_info: dict = {}
    state = load_or_ingest(company, use_cache=use_cache, info=load_info)
    elapsed = time.time() - t0
    origin = " [cache hit]" if load_info.get("source") == "cache" else " [ingested from PDF]"
    print("  pages=%d  chunks=%d  tables=%d  (%.1fs)%s" % (
        state.source.page_count,
        len(state.chunks),
        len(state.tables),
        elapsed,
        origin,
    ))
    chunk_pages = sorted({c.page_number for c in state.chunks})
    print("  chunk page coverage: %d distinct pages, min=%s max=%s (of %d total)" % (
        len(chunk_pages),
        min(chunk_pages) if chunk_pages else None,
        max(chunk_pages) if chunk_pages else None,
        state.source.page_count,
    ))

    if dry_run:
        info = r.embedding_info(company)
        print("  DRY RUN: would stage/replace %d chunks for 'company_%s'" % (
            len(state.chunks), company.lower()))
        print("  current: active=%d vectors, model=%s, staging=%d" % (
            info["count"], info["embedding_model"], info["staging_count"]))
        print("  (no writes performed)")
        return "complete", "dry-run"

    before = r.embedding_info(company)
    print("  before: active=%d model=%s staging=%d" % (
        before["count"], before["embedding_model"], before["staging_count"]))
    print("  embedding into '%s' with %s dim=%s batch=%d resume=%s max_new=%s" % (
        r._staging_name(company),
        getattr(r._embedder, "model", "?"),
        getattr(r._embedder, "dimension", "?"),
        batch_size,
        resume,
        max_new_texts if max_new_texts is not None else "unlimited",
    ))

    t1 = time.time()
    try:
        report = r.reindex_company(
            company,
            state.chunks,
            batch_size=batch_size,
            max_new_texts=max_new_texts,
            resume=resume,
        )
    except EmbeddingQuotaExhausted as exc:
        elapsed2 = time.time() - t1
        print("  QUOTA EXHAUSTED after %.1fs: %s" % (elapsed2, exc))
        staging_count = r.embedding_info(company)["staging_count"]
        print("  Staging progress preserved: %d vector(s) in %s" % (
            staging_count, r._staging_name(company)))
        print("  Rerun after the quota reset; already-staged chunks are skipped.")
        return "quota", str(exc)
    except EmbeddingError as exc:
        elapsed2 = time.time() - t1
        print("  RE-INDEX FAILED after %.1fs: %s" % (elapsed2, exc))
        staging_count = r.embedding_info(company)["staging_count"]
        print("  Staging progress preserved: %d vector(s) in %s" % (
            staging_count, r._staging_name(company)))
        return "failed", str(exc)
    except Exception as exc:  # noqa: BLE001 - never print a false success
        elapsed2 = time.time() - t1
        print("  RE-INDEX FAILED after %.1fs: %s: %s" % (
            elapsed2, type(exc).__name__, exc))
        return "failed", str(exc)

    elapsed2 = time.time() - t1
    print("  staged=%d/%d, added=%d, activated=%s (%.1fs)" % (
        report.staged, report.expected, report.added, report.activated, elapsed2))

    if not report.activated:
        print("  INCOMPLETE: only %d/%d chunks staged; staging kept for resume." % (
            report.staged, report.expected))
        print("  Rerun the same command to continue without re-embedding.")
        return "partial", "staged %d/%d" % (report.staged, report.expected)

    v = _verify_company(r, company, state)
    print("  POST-CHECK:")
    _print_verification(v)
    if v.get("problems"):
        return "failed", "post-check failed: %s" % "; ".join(v["problems"])
    print("  OK: %d vectors, 100%% page coverage (%d pages), model=%s dim=%s" % (
        v["count"], v["pages_indexed"], v["embedding_model"], v["embedding_dim"]))
    return "complete", "%d vectors" % v["count"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--company", choices=["A", "B", "both"], default="both",
                        help="which company to re-index (default: both)")
    parser.add_argument("--dry-run", action="store_true",
                        help="ingest + count only, no writes")
    parser.add_argument("--verify-only", action="store_true",
                        help="inspect current state, no ingest, no writes")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="texts per embedding request (1-100; default: embedder setting)")
    parser.add_argument("--max-new-texts", type=int, default=None,
                        help="quota guard: embed at most N new texts this run, then stop")
    parser.add_argument("--no-resume", dest="resume", action="store_false",
                        help="discard the staging collection and rebuild from scratch")
    parser.add_argument("--no-cache", dest="use_cache", action="store_false",
                        help="ignore the parsed-state cache and re-ingest the PDF")
    parser.set_defaults(resume=True, use_cache=True)
    args = parser.parse_args()

    print("=== Targeted re-index: Tata Motors (A) + Mahindra (B) ===")
    print("Embedder:", end=" ")
    try:
        embedder = make_embedder()
    except EmbeddingError as exc:
        print("FAIL: %s" % exc)
        return 1
    batch_size = args.batch_size if args.batch_size is not None else getattr(
        embedder, "batch_size", 100)
    print("%s model=%s dim=%s batch=%s" % (
        type(embedder).__name__,
        getattr(embedder, "model", "?"),
        getattr(embedder, "dimension", "?"),
        batch_size,
    ))

    r = ChromaRetriever(persist_dir=str(CHROMA_DIR), embedder=embedder)

    companies = ["A", "B"] if args.company == "both" else [args.company]
    outcomes: dict[str, str] = {}
    rc = 0
    for company in companies:
        status, detail = _process(
            company,
            r,
            dry_run=args.dry_run,
            verify_only=args.verify_only,
            batch_size=batch_size,
            max_new_texts=args.max_new_texts,
            resume=args.resume,
            use_cache=args.use_cache,
        )
        outcomes[company] = status
        if status == "quota":
            rc = 2
            break
        if status == "failed":
            rc = 1
            break
        if status == "partial":
            rc = 3
            break

    print("\n" + "=" * 80)
    print("SUMMARY: %s" % outcomes)
    if args.verify_only:
        print("OK - verify-only complete.")
        return 0
    if args.dry_run:
        if rc:
            print("FAILED - dry run did not complete (exit %d)." % rc)
        else:
            print("OK - dry run complete; no writes performed.")
        return rc
    if rc == 0 and all(s == "complete" for s in outcomes.values()):
        print("OK - targeted re-index complete and verified.")
    elif rc == 2:
        print("STOPPED - Gemini daily quota exhausted. Staging preserved;")
        print("          rerun after the quota reset (resume is automatic).")
    elif rc == 3:
        print("STOPPED - run intentionally incomplete (--max-new-texts).")
        print("          Rerun to resume without re-embedding.")
    else:
        print("FAILED - re-index did not complete (exit %d)." % (rc or 1))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
