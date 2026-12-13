"""Legacy demo reindex helpers and dynamic corpus startup diagnostics.

Active uploads are restored by ``CorpusStore`` from a persisted corpus
snapshot. The optional production manifest below remains only for the
explicit targeted reindex script; it is never used to select startup data.

* ``load_or_ingest`` reads the PDF from ``backend/data/uploads``, verifies
  its SHA-256, and returns a ``CompanyState``. Parsed states are cached as
  JSON under ``backend/data/state_cache`` keyed by SHA so a restart does not
  re-parse 800+ pages; a corrupt/stale cache is ignored and rebuilt.
* ``register_existing`` puts missing companies into the in-process
  ``CorpusStore`` (idempotent — an upload already registered wins).
* ``bootstrap_app`` is called from the FastAPI lifespan. It is OFF in tests
  via ``CRA_AUTOLOAD_PDFS=0``.

It never embeds anything (that would spend Gemini quota). Chroma collection
counts are only logged so a missing index is visible, not silently ignored.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict, Optional

from app.ingest.pipeline import ingest_pdf_bytes
from app.schemas import CompanyState
from app.storage import CorpusStore, store

logger = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parent.parent
UPLOADS_ROOT = Path(os.environ.get("CRA_UPLOADS_DIR", str(BACKEND_ROOT / "data" / "uploads")))
STATE_CACHE_DIR = Path(
    os.environ.get("CRA_STATE_CACHE_DIR", str(BACKEND_ROOT / "data" / "state_cache"))
)

# The ONLY documents that belong in production collections. Synthetic test
# fixtures and unrelated uploads are deliberately excluded.
PRODUCTION_MANIFEST: Dict[str, dict] = {
    "A": {
        "sha256": "5e90978857f304a9f08b5eade121e14256756d4c8db0f87cf964f54d512ce360",
        "document_name": "tata-motor-IAR-2024-25.pdf",
        "company_label": "Tata Motors",
    },
    "B": {
        "sha256": "467c23a8367ce8c6e259adebf96e24b98beeb976eba4b5d0fe806c08c32670a8",
        "document_name": "MMAnnualReportFY2025.pdf",
        "company_label": "Mahindra & Mahindra",
    },
}


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def locate_target(company: str) -> Path:
    """Return the verified on-disk path of a target PDF (read-only)."""
    entry = PRODUCTION_MANIFEST[company]
    path = UPLOADS_ROOT / company / (entry["sha256"] + ".pdf")
    if not path.exists():
        raise FileNotFoundError(
            f"target PDF for company {company} not found: {path} "
            f"(expected {entry['document_name']})"
        )
    actual = _sha256_file(path)
    if actual != entry["sha256"]:
        raise ValueError(
            f"SHA-256 mismatch for {path}: on-disk={actual} "
            f"manifest={entry['sha256']}"
        )
    return path


def _cache_path(company: str) -> Path:
    sha = PRODUCTION_MANIFEST[company]["sha256"]
    return STATE_CACHE_DIR / f"company_{company.lower()}_{sha[:16]}.json"


def _cache_is_usable(state: CompanyState, expected_sha: str) -> bool:
    return (
        state.source.document_sha256 == expected_sha
        and state.source.page_count > 0
        and len(state.chunks) == state.chunk_count
        and state.chunk_count > 0
    )


def _write_cache(company: str, state: CompanyState) -> None:
    try:
        STATE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        target = _cache_path(company)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(state.model_dump_json(), encoding="utf-8")
        os.replace(tmp, target)
    except Exception:  # noqa: BLE001 - cache is an optimisation only
        logger.warning("could not write state cache for company %s", company, exc_info=True)


def load_or_ingest(
    company: str, *, use_cache: bool = True, info: Optional[dict] = None
) -> CompanyState:
    """Load a cached state or ingest the verified target PDF from disk.

    ``info['source']`` (when supplied) is set to ``"cache"`` or ``"ingest"``
    so callers can report provenance honestly.
    """
    entry = PRODUCTION_MANIFEST[company]
    sha = entry["sha256"]
    cache = _cache_path(company)

    if use_cache and cache.exists():
        try:
            cached = CompanyState.model_validate_json(cache.read_text(encoding="utf-8"))
            if _cache_is_usable(cached, sha):
                logger.info(
                    "loaded cached state for company %s (%s chunks, %s pages)",
                    company,
                    cached.chunk_count,
                    cached.source.page_count,
                )
                if info is not None:
                    info["source"] = "cache"
                return cached
            logger.warning("ignoring stale state cache for company %s: %s", company, cache)
        except Exception:  # noqa: BLE001 - rebuild on corrupt cache
            logger.warning("ignoring unreadable state cache for company %s", company, exc_info=True)

    pdf = locate_target(company)
    logger.info("ingesting target PDF for company %s: %s", company, pdf)
    state = ingest_pdf_bytes(
        content=pdf.read_bytes(),
        company=company,
        uploads_root=UPLOADS_ROOT,
        document_name=entry["document_name"],
    )
    _write_cache(company, state)
    if info is not None:
        info["source"] = "ingest"
    return state


def register_existing(
    target: CorpusStore = store,
    *,
    companies: tuple[str, ...] = ("A", "B"),
    use_cache: bool = True,
) -> Dict[str, Optional[str]]:
    """Idempotently register the target reports that are not already loaded.

    Returns ``{company: status}`` where status is ``loaded`` / ``already`` /
    ``failed``. Never raises: startup must not be blocked by a bad PDF.
    """
    status: Dict[str, Optional[str]] = {}
    for company in companies:
        if target.get(company) is not None:
            status[company] = "already"
            continue
        try:
            state = load_or_ingest(company, use_cache=use_cache)
            target.set(state)
            status[company] = "loaded"
        except Exception:  # noqa: BLE001 - log and continue
            logger.exception("failed to register production PDF for company %s", company)
            status[company] = "failed"
    return status


def log_chroma_status() -> None:
    """Log production collection counts so an empty index is visible."""
    try:
        from app.retrieval.chroma_retriever import ChromaRetriever

        persist_dir = os.environ.get("CRA_CHROMA_DIR") or str(
            BACKEND_ROOT / "data" / "chroma_db"
        )
        retriever = ChromaRetriever(persist_dir=persist_dir)
        for company in ("A", "B"):
            try:
                info = retriever.embedding_info(company)
                logger.info(
                    "Chroma company %s: %s vectors (model=%s dim=%s, staging=%s)",
                    company,
                    info["count"],
                    info["embedding_model"],
                    info["embedding_dim"],
                    info["staging_count"],
                )
            except Exception:  # noqa: BLE001
                logger.warning("could not read Chroma status for company %s", company, exc_info=True)
    except Exception:  # noqa: BLE001 - diagnostics only
        logger.warning("Chroma status check skipped", exc_info=True)


def bootstrap_app() -> None:
    """Log the persisted dynamic corpus; never replaces it with demo PDFs.

    ``CorpusStore`` restores SHA-verified active uploads during construction.
    The old ``PRODUCTION_MANIFEST`` remains available only to the explicit
    reindex utility and is not consulted during application startup.
    """
    if os.environ.get("CRA_AUTOLOAD_PDFS", "1").strip().lower() in ("0", "false", "no", "off"):
        logger.info("CRA_AUTOLOAD_PDFS is off; skipping startup diagnostics")
        return
    corpus = store.corpus()
    status = {
        "A": corpus.state_a.source.document_name if corpus.state_a else "empty",
        "B": corpus.state_b.source.document_name if corpus.state_b else "empty",
    }
    logger.info("restored persisted upload slots: %s", json.dumps(status))
    log_chroma_status()


__all__ = [
    "PRODUCTION_MANIFEST",
    "bootstrap_app",
    "load_or_ingest",
    "locate_target",
    "register_existing",
]
