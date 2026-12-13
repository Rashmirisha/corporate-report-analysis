"""ChromaDB semantic retriever.

- One Chroma collection per company, so Company A and B never mix.
- Evidence is preserved: chunk id, page, document name, kind and sha256
  are stored as metadata and returned with every hit.
- Embeddings: Google Gemini (default, see ``app.retrieval.embeddings``).
  ``OllamaEmbedder`` is kept for backwards compatibility but is no longer
  the default. Vectors from DIFFERENT embedding models are never mixed:
  every collection records the embedding model + dimension, and a
  mismatch raises ``EmbeddingMismatchError`` (fix via ``reindex_company``).
- Re-indexing is staged and resumable (see ``reindex_company``):
    * vectors are built in ``company_<x>__staging`` and never touch the
      active collection until every check passes;
    * already-embedded ids are skipped, so a run interrupted by a quota
      reset resumes where it stopped without duplicate API calls;
    * the active collection is replaced only after count / model /
      dimension / page / document-sha validation;
    * the previous active collection is copied to
      ``company_<x>__previous`` and restored if activation fails.
- This module does NOT touch the existing TF-IDF retriever.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

from app.retrieval.embeddings import (
    EmbeddingError,
    EmbeddingMismatchError,
    make_embedder,
)

VALID_COMPANIES = ("A", "B")


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    """Local embeddings via Ollama. Needs: ollama pull nomic-embed-text

    No longer the default — kept so an air-gapped deployment can opt in via
    ``EMBEDDING_PROVIDER=ollama``.
    """

    dimension: int | None = None  # unknown until a vector comes back

    def __init__(self, model: str = "nomic-embed-text") -> None:
        self.model = model

    def _embed(self, text: str) -> list[float]:
        import ollama  # lazy import: tests and TF-IDF mode don't need it

        return ollama.embeddings(model=self.model, prompt=text)["embedding"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed("search_document: " + t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed("search_query: " + text)


class FakeEmbedder:
    """Deterministic word-hash embeddings for tests (no network needed)."""

    model = "fake-word-hash"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    @property
    def dimension(self) -> int:
        return self.dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return v

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _unit(vec: list[float]) -> list[float]:
    """Normalise to length 1 so Chroma's default L2 ranking equals cosine ranking."""
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first available field from a dict or an object."""
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if value is not None:
            return value
    return default


def _plain(value: Any) -> str:
    """Turn enums such as Company.A into plain strings."""
    return str(getattr(value, "value", value))


@dataclass
class ReindexReport:
    """Outcome of one staged ``reindex_company`` call."""

    company: str
    staging_collection: str
    expected: int = 0
    staged: int = 0
    added: int = 0
    activated: bool = False
    model: Optional[str] = None
    dimension: Optional[int] = None
    pages_expected: int = 0
    pages_indexed: int = 0
    documents: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.activated

    def as_dict(self) -> dict:
        return {
            "company": self.company,
            "staging_collection": self.staging_collection,
            "expected": self.expected,
            "staged": self.staged,
            "added": self.added,
            "activated": self.activated,
            "model": self.model,
            "dimension": self.dimension,
            "pages_expected": self.pages_expected,
            "pages_indexed": self.pages_indexed,
            "documents": list(self.documents),
        }


class ChromaRetriever:
    def __init__(self, persist_dir: str = "data/chroma_db", embedder: Embedder | None = None) -> None:
        import chromadb

        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        # Default: Gemini embeddings (GEMINI_API_KEY via backend/.env).
        # Raises EmbeddingError when no API key is configured — callers
        # (e.g. the TF-IDF Retriever) catch it and fall back gracefully.
        self._embedder = embedder if embedder is not None else make_embedder()

    # ---- helpers ---------------------------------------------------------
    @staticmethod
    def _name(company: str) -> str:
        if company not in VALID_COMPANIES:
            raise ValueError(f"company must be 'A' or 'B', got {company!r}")
        return f"company_{company.lower()}"

    @classmethod
    def _staging_name(cls, company: str) -> str:
        return cls._name(company) + "__staging"

    @classmethod
    def _previous_name(cls, company: str) -> str:
        return cls._name(company) + "__previous"

    def _collection_names(self) -> set[str]:
        return {getattr(c, "name", c) for c in self._client.list_collections()}

    def _has_collection(self, name: str) -> bool:
        return name in self._collection_names()

    def _existing_collection(self, name: str):
        if not self._has_collection(name):
            return None
        return self._client.get_collection(name)

    def _delete_collection(self, name: str) -> None:
        if self._has_collection(name):
            self._client.delete_collection(name)
            if self._has_collection(name):
                raise EmbeddingError(f"ChromaDB collection {name!r} still exists after delete")

    def _collection(self, company: str):
        """Get-or-create the collection, stamping embedding provenance on CREATE.

        ChromaDB ignores the ``metadata`` argument when the collection
        already exists, so we only pass it for a genuinely new collection —
        an existing (possibly legacy, metadata-less) collection must keep
        its real metadata so _check_compatibility can judge it honestly.
        """
        name = self._name(company)
        if self._has_collection(name):
            return self._client.get_or_create_collection(name=name)
        return self._client.get_or_create_collection(
            name=name,
            metadata=self._embedding_metadata({"reindex_state": "active"}),
        )

    def _stamped_collection(self, company: str):
        """Alias of _collection — creation is always provenance-stamped."""
        return self._collection(company)

    def _embedding_metadata(self, extra: Optional[dict] = None) -> dict:
        meta = {
            "embedding_model": str(getattr(self._embedder, "model", "unknown")),
            "embedding_provider": str(getattr(self._embedder, "provider_label", "unknown")),
        }
        dim = getattr(self._embedder, "dimension", None)
        if isinstance(dim, int):
            meta["embedding_dim"] = dim
        if extra:
            meta.update(extra)
        return meta

    def _check_compatibility(self, col) -> None:
        """Refuse to mix vectors from different embedding models/dims.

        Raises EmbeddingMismatchError when the stored collection was built
        with another model, another dimension, or has no embedding
        provenance (legacy collections from the Ollama era).
        """
        meta = col.metadata or {}
        stored_model = meta.get("embedding_model")
        current_model = str(getattr(self._embedder, "model", "unknown"))

        if stored_model is None:
            raise EmbeddingMismatchError(
                f"collection '{col.name}' has no embedding provenance metadata "
                "(legacy Ollama-era collection). Re-index it with the current "
                "embedder before use — mixing embedding spaces is not allowed."
            )
        if stored_model != current_model:
            raise EmbeddingMismatchError(
                f"collection '{col.name}' was embedded with model "
                f"'{stored_model}' but the active embedder is '{current_model}'. "
                "Re-index (ChromaRetriever.reindex_company) before use."
            )

        stored_dim = meta.get("embedding_dim")
        current_dim = getattr(self._embedder, "dimension", None)
        if stored_dim is not None and isinstance(current_dim, int) and int(stored_dim) != current_dim:
            raise EmbeddingMismatchError(
                f"collection '{col.name}' has {stored_dim}-dim vectors but the "
                f"active embedder produces {current_dim}-dim vectors. Re-index "
                "before use."
            )

    # ---- staged re-indexing ---------------------------------------------

    def reindex_company(
        self,
        company: str,
        chunks: list,
        batch_size: int = 100,
        *,
        max_new_texts: Optional[int] = None,
        resume: bool = True,
    ) -> ReindexReport:
        """Safely rebuild ONE company's collection from ``chunks``.

        The active collection is never cleared up-front. Vectors are written
        to a per-company staging collection, validated, and only then copied
        into the active collection (no duplicate embedding calls).

        Args:
            company: ``"A"`` or ``"B"``.
            chunks: Stage-1 chunk/table records for THIS company only.
            batch_size: texts per embedding batch (clamped to 1..100).
            max_new_texts: optional quota guard — stop after embedding at
                most this many NEW texts this run. Progress stays in the
                staging collection; call again to resume.
            resume: reuse the staging collection (default). ``False`` wipes
                it first and starts from scratch.
        """
        raw_records = [self._to_record(company, c) for c in chunks]
        deduped: dict[str, dict] = {}
        for record in raw_records:
            deduped.setdefault(record["id"], record)
        records = list(deduped.values())
        if not records:
            return ReindexReport(
                company=company,
                staging_collection=self._staging_name(company),
                model=str(getattr(self._embedder, "model", "unknown")),
                dimension=getattr(self._embedder, "dimension", None),
            )

        expected_pages = {int(r["meta"]["page"]) for r in records}
        expected_ids = {r["id"] for r in records}
        expected_shas = {r["meta"]["sha256"] for r in records}
        expected_docs = sorted({r["meta"]["document_name"] for r in records})
        model = str(getattr(self._embedder, "model", "unknown"))
        dim = getattr(self._embedder, "dimension", None)
        if not isinstance(dim, int):
            dim = None

        staging_name = self._staging_name(company)
        staging = self._prepare_staging(company, model=model, dim=dim, resume=resume)

        # Drop anything in staging that is not part of this document set
        # (e.g. leftover chunks from an older chunking scheme).
        stale = set(staging.get(include=["metadatas"])["ids"]) - expected_ids
        if stale:
            staging.delete(ids=list(stale))

        added = self._index_records(company, staging, records, batch_size, max_new=max_new_texts)
        staged = staging.count()

        report = ReindexReport(
            company=company,
            staging_collection=staging_name,
            expected=len(records),
            staged=staged,
            added=added,
            model=model,
            dimension=dim,
            pages_expected=len(expected_pages),
            documents=expected_docs,
        )

        # Quota window exhausted: leave staging intact for the next run.
        if staged < len(records):
            report.pages_indexed = self._pages(staging)
            return report

        # Full chunk set is staged — validate BEFORE touching the active
        # collection.
        self._validate_staged(
            company,
            staging,
            expected_ids=expected_ids,
            expected_pages=expected_pages,
            expected_shas=expected_shas,
            model=model,
            dim=dim,
        )
        report.pages_indexed = len(expected_pages)

        self._activate(company, staging)
        report.activated = True

        # The staging collection is no longer needed after a clean swap.
        self._delete_collection(staging_name)
        return report

    def _prepare_staging(self, company: str, *, model: str, dim: Optional[int], resume: bool):
        name = self._staging_name(company)
        meta = self._embedding_metadata(
            {
                "reindex_state": "staging",
                "reindex_target": self._name(company),
            }
        )
        if not resume:
            self._delete_collection(name)

        existing = self._existing_collection(name)
        if existing is None:
            return self._client.get_or_create_collection(name=name, metadata=meta)

        stored_model = (existing.metadata or {}).get("embedding_model")
        stored_dim = (existing.metadata or {}).get("embedding_dim")
        incompatible = stored_model not in (None, model) or (
            stored_dim is not None and dim is not None and int(stored_dim) != dim
        )
        if incompatible:
            # A staging collection from another embedder is disposable.
            self._delete_collection(name)
            return self._client.get_or_create_collection(name=name, metadata=meta)
        return existing

    @staticmethod
    def _pages(col) -> int:
        if col.count() == 0:
            return 0
        metas = col.get(include=["metadatas"])["metadatas"] or []
        return len({m.get("page") for m in metas})

    def _validate_staged(
        self,
        company: str,
        staging,
        *,
        expected_ids: set[str],
        expected_pages: set[int],
        expected_shas: set[str],
        model: str,
        dim: Optional[int],
    ) -> None:
        """Fail loudly if staging is incomplete/mixed before activation."""
        count = staging.count()
        if count != len(expected_ids):
            raise EmbeddingError(
                f"staging collection '{staging.name}' has {count} vectors but "
                f"{len(expected_ids)} chunks were expected"
            )

        data = staging.get(include=["metadatas", "embeddings"])
        ids = set(data.get("ids") or [])
        if ids != expected_ids:
            missing = sorted(expected_ids - ids)[:5]
            extra = sorted(ids - expected_ids)[:5]
            raise EmbeddingError(
                f"staging id mismatch for company {company}: "
                f"missing={missing} extra={extra}"
            )

        metas = data.get("metadatas") or []
        pages = {int(m.get("page", 0)) for m in metas}
        if pages != expected_pages:
            missing = sorted(expected_pages - pages)[:10]
            raise EmbeddingError(
                f"page coverage mismatch in staging for company {company}: "
                f"{len(pages)}/{len(expected_pages)} pages, missing={missing}"
            )
        bad_company = [m.get("company") for m in metas if m.get("company") != company]
        if bad_company:
            raise EmbeddingError(
                f"staging for company {company} contains foreign company tags: "
                f"{sorted(set(bad_company))[:5]}"
            )
        bad_sha = [m.get("sha256") for m in metas if m.get("sha256") not in expected_shas]
        if bad_sha:
            raise EmbeddingError(
                f"staging for company {company} contains foreign document shas: "
                f"{sorted(set(bad_sha))[:5]}"
            )

        stored_model = (staging.metadata or {}).get("embedding_model")
        if stored_model != model:
            raise EmbeddingError(
                f"staging collection '{staging.name}' model is {stored_model!r}, "
                f"expected {model!r}"
            )
        stored_dim = (staging.metadata or {}).get("embedding_dim")
        if dim is not None and stored_dim is not None and int(stored_dim) != dim:
            raise EmbeddingError(
                f"staging collection '{staging.name}' dimension is {stored_dim}, "
                f"expected {dim}"
            )
        embeddings = data.get("embeddings")
        if embeddings is not None:
            for vec in list(embeddings)[:5]:
                if dim is not None and len(vec) != dim:
                    raise EmbeddingError(
                        f"staging vector dimension {len(vec)} != expected {dim}"
                    )

    def _read_collection(self, col) -> dict:
        """Read all ids/documents/embeddings/metadatas from a collection."""
        data = col.get(include=["documents", "embeddings", "metadatas"])
        embeddings = data.get("embeddings")
        if embeddings is None:
            embeddings = []
        return {
            "ids": list(data.get("ids") or []),
            "documents": list(data.get("documents") or []),
            "embeddings": [list(vec) for vec in embeddings],
            "metadatas": list(data.get("metadatas") or []),
        }

    @staticmethod
    def _write_collection(col, payload: dict, batch_size: int = 256) -> None:
        ids = payload["ids"]
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            col.add(
                ids=ids[start:end],
                documents=payload["documents"][start:end],
                embeddings=payload["embeddings"][start:end],
                metadatas=payload["metadatas"][start:end],
            )

    def _backup_active(self, company: str) -> bool:
        """Copy the current active collection to ``__previous`` (if non-empty)."""
        active = self._existing_collection(self._name(company))
        if active is None or active.count() == 0:
            return False
        payload = self._read_collection(active)
        previous_name = self._previous_name(company)
        self._delete_collection(previous_name)
        meta = active.metadata or self._embedding_metadata()
        previous = self._client.create_collection(name=previous_name, metadata=meta)
        self._write_collection(previous, payload)
        return True

    def _restore_previous(self, company: str) -> None:
        """Best-effort restore of ``__previous`` into the active name."""
        previous = self._existing_collection(self._previous_name(company))
        if previous is None:
            return
        payload = self._read_collection(previous)
        meta = previous.metadata or self._embedding_metadata()
        self._delete_collection(self._name(company))
        active = self._client.create_collection(name=self._name(company), metadata=meta)
        self._write_collection(active, payload)

    def _activate(self, company: str, staging) -> None:
        """Replace the active collection with validated staging data.

        No embedding API calls happen here: vectors are copied from staging.
        The previous active collection is backed up first and restored if
        activation fails.
        """
        payload = self._read_collection(staging)
        had_backup = self._backup_active(company)
        active_name = self._name(company)
        try:
            self._delete_collection(active_name)
            active = self._client.create_collection(
                name=active_name,
                metadata=self._embedding_metadata({"reindex_state": "active"}),
            )
            self._write_collection(active, payload)
            if active.count() != len(payload["ids"]):
                raise EmbeddingError(
                    f"activation copy incomplete: {active.count()} of "
                    f"{len(payload['ids'])} vectors"
                )
        except Exception:
            if had_backup:
                try:
                    self._restore_previous(company)
                except Exception:  # noqa: BLE001 - keep the original error
                    pass
            raise

        # Successful swap: drop the backup copy.
        self._delete_collection(self._previous_name(company))

    def _index_records(
        self,
        company: str,
        col,
        records: list[dict],
        batch_size: int,
        *,
        max_new: Optional[int] = None,
    ) -> int:
        """Embed + store records, skipping already-indexed ids.

        Returns the number of NEW vectors added this call. ``max_new`` caps
        the number of new texts (and therefore API inputs) for this run.
        """
        if not records:
            return 0
        batch_size = max(1, min(100, int(batch_size)))
        known = set(col.get(ids=[r["id"] for r in records])["ids"])
        new = [r for r in records if r["id"] not in known]
        if max_new is not None:
            new = new[: max(0, int(max_new))]

        added = 0
        for i in range(0, len(new), batch_size):
            batch = new[i : i + batch_size]
            vectors = self._embedder.embed_documents([r["text"] for r in batch])
            if len(vectors) != len(batch):
                raise EmbeddingError(
                    f"embedder returned {len(vectors)} vectors for {len(batch)} texts"
                )
            width = len(vectors[0]) if vectors else 0
            if any(len(v) != width for v in vectors):
                raise EmbeddingError(
                    "embedder returned inconsistent dimensions within one batch"
                )
            col.add(
                ids=[r["id"] for r in batch],
                documents=[r["text"] for r in batch],
                embeddings=[_unit(v) for v in vectors],
                metadatas=[r["meta"] for r in batch],
            )
            added += len(batch)
        return added

    # ---- diagnostics -----------------------------------------------------

    def embedding_info(self, company: str) -> dict:
        """Diagnostics: what the collection was embedded with, and how much."""
        col = self._collection(company)
        meta = col.metadata or {}
        staging = self._existing_collection(self._staging_name(company))
        return {
            "company": company,
            "collection": col.name,
            "count": col.count(),
            "embedding_model": meta.get("embedding_model"),
            "embedding_provider": meta.get("embedding_provider"),
            "embedding_dim": meta.get("embedding_dim"),
            "active_embedder": str(getattr(self._embedder, "model", "unknown")),
            "staging_collection": self._staging_name(company),
            "staging_count": staging.count() if staging is not None else 0,
        }

    def verify_collection(
        self,
        company: str,
        *,
        expected_count: Optional[int] = None,
        expected_pages: Optional[set[int]] = None,
        expected_sha: Optional[str] = None,
    ) -> dict:
        """Read-only verification of a company's ACTIVE collection.

        Returns a dict with the observed facts plus a ``problems`` list. It
        never mutates data and never raises for a missing/empty collection.
        """
        name = self._name(company)
        col = self._existing_collection(name)
        if col is None:
            return {
                "company": company,
                "collection": name,
                "exists": False,
                "count": 0,
                "problems": ["active collection is missing"],
            }

        meta = col.metadata or {}
        count = col.count()
        problems: list[str] = []
        model = str(getattr(self._embedder, "model", "unknown"))
        dim = getattr(self._embedder, "dimension", None)

        stored_model = meta.get("embedding_model")
        stored_dim = meta.get("embedding_dim")
        if stored_model is None:
            problems.append("missing embedding provenance metadata")
        elif stored_model != model:
            problems.append(f"model mismatch: stored={stored_model} active={model}")
        if isinstance(dim, int) and stored_dim is not None and int(stored_dim) != dim:
            problems.append(f"dimension mismatch: stored={stored_dim} active={dim}")
        if expected_count is not None and count != expected_count:
            problems.append(f"count mismatch: stored={count} expected={expected_count}")

        pages: set[int] = set()
        docs: set[str] = set()
        shas: set[str] = set()
        foreign = 0
        if count:
            data = col.get(include=["metadatas", "embeddings"])
            metas = data.get("metadatas") or []
            for item in metas:
                pages.add(int(item.get("page", 0)))
                docs.add(str(item.get("document_name", "")))
                shas.add(str(item.get("sha256", "")))
                if item.get("company") != company:
                    foreign += 1
            if foreign:
                problems.append(f"{foreign} vectors tagged with another company")
            if expected_sha is not None and shas != {expected_sha}:
                problems.append(f"document sha mismatch: {sorted(shas)[:3]}")
            if expected_pages is not None and pages != set(expected_pages):
                missing = sorted(set(expected_pages) - pages)[:10]
                problems.append(
                    f"page coverage mismatch: {len(pages)}/{len(set(expected_pages))} "
                    f"pages, missing={missing}"
                )
            embeddings = data.get("embeddings")
            if embeddings is not None and isinstance(dim, int):
                for vec in list(embeddings)[:5]:
                    if len(vec) != dim:
                        problems.append(f"vector dimension {len(vec)} != expected {dim}")
                        break

        return {
            "company": company,
            "collection": name,
            "exists": True,
            "count": count,
            "embedding_model": stored_model,
            "embedding_provider": meta.get("embedding_provider"),
            "embedding_dim": stored_dim,
            "active_model": model,
            "active_dim": dim,
            "pages_indexed": len(pages),
            "min_page": min(pages) if pages else None,
            "max_page": max(pages) if pages else None,
            "documents": sorted(docs),
            "shas": sorted(shas),
            "foreign_vectors": foreign,
            "problems": problems,
        }

    @staticmethod
    def _to_record(company: str, chunk: Any) -> dict:
        owner = _get(chunk, "company")
        if owner is not None and _plain(owner).upper() != company:
            raise ValueError(f"chunk belongs to company {_plain(owner)}, not {company}")
        chunk_id = _get(chunk, "chunk_id", "id", "table_id")
        text = _get(chunk, "text", "content", "markdown")
        if chunk_id is None or not text:
            raise ValueError("each chunk needs an id and text")
        return {
            "id": str(chunk_id),
            "text": str(text),
            "meta": {
                "company": company,
                "document_name": _plain(_get(chunk, "document_name", "filename", "source", default="")),
                "page": int(_get(chunk, "page", "page_number", default=0)),
                "kind": _plain(_get(chunk, "kind", "type", default="text")),
                "sha256": _plain(_get(chunk, "sha256", "document_sha256", default="")),
            },
        }

    # ---- public API ------------------------------------------------------
    def index_chunks(self, company: str, chunks: list, batch_size: int = 100) -> int:
        """Embed and store chunks. Already-indexed ids are skipped. Returns number added.

        Raises EmbeddingMismatchError if the collection holds vectors from a
        different embedding model/dimension — call reindex_company() instead.
        """
        records = {r["id"]: r for r in (self._to_record(company, c) for c in chunks)}
        if not records:
            return 0
        col = self._stamped_collection(company)
        self._check_compatibility(col)
        known = set(col.get(ids=list(records))["ids"])
        new = [r for rid, r in records.items() if rid not in known]
        return self._index_records(company, col, new, batch_size)

    def search(self, company: str, query: str, k: int = 5) -> list[dict]:
        """Return the k most similar chunks for ONE company, with evidence fields.

        Raises EmbeddingMismatchError if the collection was built with a
        different embedding model — the query vector would be meaningless.
        """
        col = self._collection(company)
        total = col.count()
        if total == 0 or not query.strip():
            return []
        self._check_compatibility(col)
        res = col.query(
            query_embeddings=[_unit(self._embedder.embed_query(query))],
            n_results=min(k, total),
            where={"company": company},
        )
        hits = []
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            if meta.get("company") != company:  # isolation guard
                continue
            hits.append(
                {
                    "chunk_id": cid,
                    "text": doc,
                    "company": company,
                    "page": meta.get("page"),
                    "document_name": meta.get("document_name"),
                    "kind": meta.get("kind"),
                    "sha256": meta.get("sha256"),
                    "score": round(1 - dist / 2, 4),  # cosine similarity for unit vectors
                }
            )
        return hits

    def count(self, company: str) -> int:
        return self._collection(company).count()

    def clear(self, company: str) -> None:
        self._delete_collection(self._name(company))
