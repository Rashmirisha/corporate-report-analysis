"""ChromaDB + Gemini-style embedder integration tests (fully offline).

Uses a deterministic stub with the SAME interface as GeminiEmbedder
(model attribute, dimension property, same doc/query vector space) to
verify the Chroma integration rules without network access:

* Gemini-model indexing + semantic retrieval with evidence metadata
* consistent embedding dimensions across a collection
* duplicate indexing is idempotent
* Company A / B isolation
* collections from a DIFFERENT embedding model are refused
  (EmbeddingMismatchError) and fixed by reindex_company()
* legacy collections without provenance metadata are refused
"""
from __future__ import annotations

import hashlib
import re

import pytest

pytest.importorskip("chromadb")

from app.retrieval.chroma_retriever import ChromaRetriever  # noqa: E402
from app.retrieval.embeddings import EmbeddingError, EmbeddingMismatchError  # noqa: E402


class StubGeminiEmbedder:
    """Deterministic stand-in for GeminiEmbedder (no network, no key).

    Produces unit-norm word-hash vectors in a single doc+query space, just
    like Gemini embeddings (which need no search_document/search_query
    prefixes).
    """

    model = "gemini-embedding-2"
    provider_label = "gemini"

    def __init__(self, dim: int = 64, model: str = "gemini-embedding-2") -> None:
        self._dim = dim
        self.model = model

    @property
    def dimension(self) -> int:
        return self._dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self._dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            v[h % self._dim] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _chunk(cid, company, page, text, doc="report.pdf", sha="abc123"):
    return {
        "chunk_id": cid,
        "company": company,
        "document_name": doc,
        "page": page,
        "text": text,
        "sha256": sha,
    }


@pytest.fixture
def retriever(tmp_path):
    r = ChromaRetriever(
        persist_dir=str(tmp_path / "chroma"), embedder=StubGeminiEmbedder()
    )
    r.index_chunks("A", [
        _chunk("A_abc123_p010_c000", "A", 10, "Total revenue from operations increased strongly"),
        _chunk("A_abc123_p025_c000", "A", 25, "Employees across plants and canteen facilities"),
        _chunk("A_abc123_p060_c000", "A", 60, "Risk of rising steel prices reducing profit"),
    ])
    r.index_chunks("B", [
        _chunk("B_def456_p005_c000", "B", 5, "Tractor sales revenue grew in rural markets", "other.pdf"),
        _chunk("B_def456_p033_c000", "B", 33, "Risk of monsoon failure affecting demand", "other.pdf"),
    ])
    return r


# ---------- indexing + retrieval ----------

def test_gemini_indexing_enables_semantic_search_with_evidence(retriever):
    hit = retriever.search("A", "total revenue operations", k=1)[0]
    assert hit["chunk_id"] == "A_abc123_p010_c000"
    assert hit["page"] == 10
    assert hit["document_name"] == "report.pdf"
    assert hit["sha256"] == "abc123"
    assert hit["company"] == "A"
    assert hit["kind"] == "text"
    assert 0.0 <= hit["score"] <= 1.0


def test_query_uses_same_embedding_model_as_indexing(retriever):
    """The stub records nothing, but Chroma proves it: the query vector must
    rank the chunk whose text shares vocabulary — impossible unless index
    and query vectors live in the same space."""
    hits = retriever.search("A", "steel prices profit", k=3)
    assert hits[0]["chunk_id"] == "A_abc123_p060_c000"


def test_collection_metadata_records_gemini_provenance(retriever):
    info = retriever.embedding_info("A")
    assert info["embedding_model"] == "gemini-embedding-2"
    assert info["embedding_provider"] == "gemini"
    assert info["embedding_dim"] == 64
    assert info["active_embedder"] == "gemini-embedding-2"
    assert info["count"] == 3


def test_all_stored_vectors_have_consistent_dimension(tmp_path):
    import chromadb

    r = ChromaRetriever(
        persist_dir=str(tmp_path / "dims"), embedder=StubGeminiEmbedder(dim=64)
    )
    r.index_chunks("A", [
        _chunk("A-1", "A", 1, "one two three"),
        _chunk("A-2", "A", 2, "four five six"),
    ])
    col = chromadb.PersistentClient(path=str(tmp_path / "dims")).get_collection("company_a")
    for vec in col.get(include=["embeddings"])["embeddings"]:
        assert len(vec) == 64


def test_duplicate_indexing_is_idempotent(retriever):
    assert retriever.count("A") == 3
    added = retriever.index_chunks(
        "A", [_chunk("A_abc123_p010_c000", "A", 10, "Total revenue from operations increased strongly")]
    )
    assert added == 0
    assert retriever.count("A") == 3


def test_company_isolation(retriever):
    for query in ["revenue", "risk", "tractor", "steel", "employees"]:
        assert all(h["chunk_id"].startswith("A_") for h in retriever.search("A", query, k=10))
        assert all(h["chunk_id"].startswith("B_") for h in retriever.search("B", query, k=10))


# ---------- mixing embedding models is forbidden ----------

def test_search_with_different_embedder_model_raises(tmp_path):
    r1 = ChromaRetriever(
        persist_dir=str(tmp_path / "mix"), embedder=StubGeminiEmbedder(dim=64)
    )
    r1.index_chunks("A", [_chunk("A-1", "A", 1, "revenue grew")])

    # Same store, now an embedder claiming a DIFFERENT model.
    r2 = ChromaRetriever(
        persist_dir=str(tmp_path / "mix"),
        embedder=StubGeminiEmbedder(dim=64, model="gemini-embedding-001"),
    )
    with pytest.raises(EmbeddingMismatchError, match="gemini-embedding-001"):
        r2.search("A", "revenue")
    with pytest.raises(EmbeddingMismatchError):
        r2.index_chunks("A", [_chunk("A-2", "A", 2, "profit fell")])


def test_search_with_different_dimension_raises(tmp_path):
    r1 = ChromaRetriever(
        persist_dir=str(tmp_path / "dim"), embedder=StubGeminiEmbedder(dim=64)
    )
    r1.index_chunks("A", [_chunk("A-1", "A", 1, "revenue grew")])

    r2 = ChromaRetriever(
        persist_dir=str(tmp_path / "dim"), embedder=StubGeminiEmbedder(dim=32)
    )
    with pytest.raises(EmbeddingMismatchError, match="dim"):
        r2.search("A", "revenue")


def test_legacy_collection_without_metadata_is_refused(tmp_path):
    import chromadb

    # Simulate a legacy Ollama-era collection: vectors but no provenance.
    client = chromadb.PersistentClient(path=str(tmp_path / "legacy"))
    col = client.get_or_create_collection(name="company_a")
    col.add(
        ids=["A-1"],
        documents=["old ollama vector"],
        embeddings=[[1.0] * 768],
        metadatas=[{"company": "A"}],
    )

    r = ChromaRetriever(
        persist_dir=str(tmp_path / "legacy"), embedder=StubGeminiEmbedder()
    )
    with pytest.raises(EmbeddingMismatchError, match="no embedding provenance"):
        r.search("A", "revenue")


# ---------- safe re-indexing ----------

class _CountingEmbedder(StubGeminiEmbedder):
    """Records every text actually embedded (to prove resume avoids rework)."""

    def __init__(self, dim: int = 64, model: str = "gemini-embedding-2") -> None:
        super().__init__(dim=dim, model=model)
        self.embedded: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return super().embed_documents(texts)


class _ExplodingEmbedder(StubGeminiEmbedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise EmbeddingError("simulated API outage")


class _WrongDimEmbedder(StubGeminiEmbedder):
    """Claims dim=64 but returns 31-dim vectors."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.5] * 31 for _ in texts]


def test_reindex_company_replaces_vectors_and_restores_search(tmp_path):
    r_old = ChromaRetriever(
        persist_dir=str(tmp_path / "re"), embedder=StubGeminiEmbedder(dim=64, model="gemini-embedding-001")
    )
    chunks = [
        _chunk("A_abc123_p010_c000", "A", 10, "Total revenue from operations increased strongly"),
        _chunk("A_abc123_p025_c000", "A", 25, "Employees across plants and canteen facilities"),
    ]
    r_old.index_chunks("A", chunks)

    r_new = ChromaRetriever(
        persist_dir=str(tmp_path / "re"), embedder=StubGeminiEmbedder(dim=64, model="gemini-embedding-2")
    )
    # The old vectors are incompatible → indexing/search must refuse.
    with pytest.raises(EmbeddingMismatchError):
        r_new.index_chunks("A", chunks)

    # Safe re-index: only vector data is regenerated.
    report = r_new.reindex_company("A", chunks)
    assert report.added == 2
    assert report.staged == 2
    assert report.expected == 2
    assert report.pages_indexed == 2
    assert report.activated is True
    assert report.complete is True
    assert r_new.count("A") == 2

    info = r_new.embedding_info("A")
    assert info["embedding_model"] == "gemini-embedding-2"
    assert info["embedding_dim"] == 64
    # Staging is removed after a clean activation.
    assert r_new._existing_collection("company_a__staging") is None
    assert r_new._existing_collection("company_a__previous") is None

    hit = r_new.search("A", "total revenue operations", k=1)[0]
    assert hit["chunk_id"] == "A_abc123_p010_c000"
    assert hit["page"] == 10
    assert hit["document_name"] == "report.pdf"
    assert hit["sha256"] == "abc123"


def test_reindex_company_with_no_chunks_is_a_noop(tmp_path):
    r = ChromaRetriever(
        persist_dir=str(tmp_path / "noop"), embedder=StubGeminiEmbedder()
    )
    report = r.reindex_company("A", [])
    assert report.added == 0
    assert report.activated is False
    assert r.count("A") == 0


def test_reindex_rejects_cross_company_chunks_before_touching_data(tmp_path):
    r = ChromaRetriever(
        persist_dir=str(tmp_path / "guard"), embedder=StubGeminiEmbedder()
    )
    r.index_chunks("A", [_chunk("A-1", "A", 1, "revenue")])
    with pytest.raises(ValueError):
        r.reindex_company("A", [_chunk("B-9", "B", 1, "wrong company")])
    assert r.count("A") == 1  # untouched


def test_reindex_partial_run_keeps_staging_and_resumes_without_reembedding(tmp_path):
    embedder = _CountingEmbedder()
    r = ChromaRetriever(persist_dir=str(tmp_path / "resume"), embedder=embedder)
    chunks = [
        _chunk("A-1", "A", 1, "revenue grew strongly"),
        _chunk("A-2", "A", 2, "risk of steel prices"),
        _chunk("A-3", "A", 3, "employee benefit expense"),
    ]

    first = r.reindex_company("A", chunks, batch_size=2, max_new_texts=1)
    assert first.added == 1
    assert first.staged == 1
    assert first.activated is False
    assert r.count("A") == 0  # active collection untouched
    assert len(embedder.embedded) == 1
    assert r._existing_collection("company_a__staging").count() == 1

    second = r.reindex_company("A", chunks, batch_size=2)
    assert second.added == 2
    assert second.staged == 3
    assert second.activated is True
    assert r.count("A") == 3
    # Exactly 3 texts embedded in total — the staged vector was not redone.
    assert len(embedder.embedded) == 3
    assert len(set(embedder.embedded)) == 3


def test_reindex_failure_during_embedding_keeps_active_collection(tmp_path):
    chunks = [_chunk("A-1", "A", 1, "revenue grew"), _chunk("A-2", "A", 2, "profit fell")]
    r_old = ChromaRetriever(
        persist_dir=str(tmp_path / "fail"), embedder=StubGeminiEmbedder(model="gemini-embedding-001")
    )
    r_old.index_chunks("A", chunks)
    assert r_old.count("A") == 2

    r_new = ChromaRetriever(
        persist_dir=str(tmp_path / "fail"), embedder=_ExplodingEmbedder(model="gemini-embedding-2")
    )
    with pytest.raises(EmbeddingError, match="simulated API outage"):
        r_new.reindex_company("A", chunks)

    # Old collection is fully intact, with its ORIGINAL provenance.
    assert r_new.count("A") == 2
    info = r_new.embedding_info("A")
    assert info["embedding_model"] == "gemini-embedding-001"
    # Staging survives so the run can resume later.
    assert r_new._existing_collection("company_a__staging") is not None


def test_reindex_rejects_bad_dimensions_before_activation(tmp_path):
    chunks = [_chunk("A-1", "A", 1, "revenue grew"), _chunk("A-2", "A", 2, "profit fell")]
    r_old = ChromaRetriever(
        persist_dir=str(tmp_path / "dims"), embedder=StubGeminiEmbedder(model="gemini-embedding-001")
    )
    r_old.index_chunks("A", chunks)

    r_new = ChromaRetriever(
        persist_dir=str(tmp_path / "dims"), embedder=_WrongDimEmbedder(model="gemini-embedding-2")
    )
    with pytest.raises(EmbeddingError, match="dimension"):
        r_new.reindex_company("A", chunks)

    assert r_new.count("A") == 2
    assert r_new.embedding_info("A")["embedding_model"] == "gemini-embedding-001"


def test_reindex_page_coverage_failure_preserves_active(tmp_path, monkeypatch):
    chunks = [_chunk("A-1", "A", 1, "revenue grew"), _chunk("A-2", "A", 2, "profit fell")]
    r_old = ChromaRetriever(
        persist_dir=str(tmp_path / "pages"), embedder=StubGeminiEmbedder(model="gemini-embedding-001")
    )
    r_old.index_chunks("A", chunks)

    r_new = ChromaRetriever(
        persist_dir=str(tmp_path / "pages"), embedder=StubGeminiEmbedder(model="gemini-embedding-2")
    )

    def fail_validation(*args, **kwargs):
        raise EmbeddingError("page coverage mismatch")

    monkeypatch.setattr(r_new, "_validate_staged", fail_validation)
    with pytest.raises(EmbeddingError, match="page coverage"):
        r_new.reindex_company("A", chunks)

    assert r_new.count("A") == 2
    assert r_new.embedding_info("A")["embedding_model"] == "gemini-embedding-001"
    assert r_new._existing_collection("company_a__staging").count() == 2


def test_reindex_restores_previous_collection_if_activation_copy_fails(tmp_path, monkeypatch):
    chunks = [_chunk("A-1", "A", 1, "revenue grew"), _chunk("A-2", "A", 2, "profit fell")]
    r_old = ChromaRetriever(
        persist_dir=str(tmp_path / "restore"), embedder=StubGeminiEmbedder(model="gemini-embedding-001")
    )
    r_old.index_chunks("A", chunks)

    r_new = ChromaRetriever(
        persist_dir=str(tmp_path / "restore"), embedder=StubGeminiEmbedder(model="gemini-embedding-2")
    )

    original_write = ChromaRetriever._write_collection
    calls = {"n": 0}

    def flaky_write(col, payload, batch_size=256):
        calls["n"] += 1
        if calls["n"] == 2:  # first write = backup, second = activation copy
            raise RuntimeError("simulated activation failure")
        return original_write(col, payload, batch_size)

    monkeypatch.setattr(ChromaRetriever, "_write_collection", staticmethod(flaky_write))
    with pytest.raises(RuntimeError, match="activation failure"):
        r_new.reindex_company("A", chunks)

    # The old collection was restored (same count and provenance).
    assert calls["n"] == 3
    assert r_new.count("A") == 2
    assert r_new.embedding_info("A")["embedding_model"] == "gemini-embedding-001"



# ---------- empty inputs ----------

def test_empty_query_and_empty_collection(tmp_path):
    r = ChromaRetriever(
        persist_dir=str(tmp_path / "empty"), embedder=StubGeminiEmbedder()
    )
    assert r.search("A", "revenue") == []
    r.index_chunks("A", [_chunk("A-1", "A", 1, "revenue")])
    assert r.search("A", "   ") == []


# ---------- verification ----------

def test_verify_collection_reports_problems_without_mutating(tmp_path):
    r = ChromaRetriever(
        persist_dir=str(tmp_path / "verify"), embedder=StubGeminiEmbedder(dim=64)
    )
    chunks = [
        _chunk("A-1", "A", 10, "revenue grew"),
        _chunk("A-2", "A", 25, "profit fell"),
    ]
    r.reindex_company("A", chunks)

    good = r.verify_collection(
        "A", expected_count=2, expected_pages={10, 25}, expected_sha="abc123"
    )
    assert good["count"] == 2
    assert good["pages_indexed"] == 2
    assert good["problems"] == []
    assert good["embedding_model"] == "gemini-embedding-2"
    assert good["embedding_dim"] == 64

    bad = r.verify_collection(
        "A", expected_count=3, expected_pages={10}, expected_sha="other"
    )
    joined = " ".join(bad["problems"])
    assert "count mismatch" in joined
    assert "page coverage" in joined
    assert "sha mismatch" in joined
    assert r.count("A") == 2  # read-only


def test_verify_collection_handles_missing_collection(tmp_path):
    r = ChromaRetriever(
        persist_dir=str(tmp_path / "missing"), embedder=StubGeminiEmbedder()
    )
    result = r.verify_collection("A")
    assert result["exists"] is False
    assert result["count"] == 0
    assert result["problems"]
