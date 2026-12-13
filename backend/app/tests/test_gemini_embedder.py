"""Gemini embedder tests — all against a FAKE SDK client (no network).

Covers:
* genuine multi-input batching: one call, one request item per text, order
  and count preserved
* batch splitting at ``batch_size``
* gemini-embedding-2 prompt prefixes (task_type is unsupported there)
* gemini-embedding-001 task_type configuration
* missing API key / missing SDK
* failures, retries (429/500/503 + DNS/connection) and retry-after
* daily quota exhaustion surfaced immediately (never slept through)
* embedding-dimension consistency (configured dim + drift detection)
* oversized-input truncation and empty-input handling
* model fallback on 404
* env-var configuration and the factory
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("google.genai")

from app.retrieval.embeddings import (  # noqa: E402
    EmbeddingError,
    EmbeddingQuotaExhausted,
    GeminiEmbedder,
    make_embedder,
)

DIM = 8


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch):
    """Isolate these tests from backend/.env and the conftest provider pin."""
    for name in list(os.environ):
        if name.startswith("GEMINI_") or name in ("EMBEDDING_PROVIDER", "GOOGLE_API_KEY"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_EMBEDDING_MIN_INTERVAL", "0")


def _sent_texts(contents) -> list[str]:
    """Flatten the SDK Content objects the embedder sends."""
    if isinstance(contents, str):
        return [contents]
    texts = []
    for content in contents:
        if isinstance(content, str):
            texts.append(content)
        else:
            texts.append(content.parts[0].text)
    return texts


def _vector(n: int = DIM, marker: float = 0.1) -> SimpleNamespace:
    return SimpleNamespace(values=[marker] * n)


class _FakeModels:
    """Records calls; behaviour is a callable(model, contents, config)."""

    def __init__(self, behaviour) -> None:
        self._behaviour = behaviour
        self.calls: list[dict] = []

    def embed_content(self, *, model, contents, config=None):
        self.calls.append(
            {"model": model, "contents": contents, "config": config}
        )
        return self._behaviour(model, contents, config)


class _FakeClient:
    def __init__(self, behaviour) -> None:
        self.models = _FakeModels(behaviour)


class _FakeAPIError(Exception):
    """Mimics google.genai.errors.APIError (has .code)."""

    def __init__(self, code: int, message: str = "api error") -> None:
        super().__init__(message)
        self.code = code


class _FakeConnectError(Exception):
    """Mimics httpx.ConnectError (DNS failure, no HTTP status)."""


def _ok_behaviour(dim: int = DIM):
    """Return one vector per input text, marker = input index."""

    def behaviour(model, contents, config=None):
        n = dim
        od = getattr(config, "output_dimensionality", None) if config is not None else None
        if od:
            n = od
        count = len(_sent_texts(contents))
        return SimpleNamespace(
            embeddings=[_vector(n, marker=float(i)) for i in range(count)]
        )

    return behaviour


# ---------- genuine batching ----------

def test_embed_query_returns_vector_with_query_prefix():
    client = _FakeClient(_ok_behaviour())
    e = GeminiEmbedder(client=client, api_key="dummy")
    vec = e.embed_query("total revenue")
    assert len(vec) == DIM
    assert all(isinstance(v, float) for v in vec)
    assert len(client.models.calls) == 1
    assert _sent_texts(client.models.calls[0]["contents"]) == [
        "task: search result | query: total revenue"
    ]


def test_embed_documents_uses_one_call_with_one_item_per_text():
    client = _FakeClient(_ok_behaviour())
    e = GeminiEmbedder(client=client, api_key="dummy")
    texts = ["alpha", "beta", "gamma"]
    vecs = e.embed_documents(texts)

    assert len(vecs) == 3
    assert all(len(v) == DIM for v in vecs)
    # ONE HTTP-level call for all three texts (genuine batching).
    assert len(client.models.calls) == 1
    sent = _sent_texts(client.models.calls[0]["contents"])
    assert sent == ["title: none | text: alpha", "title: none | text: beta", "title: none | text: gamma"]
    # Order preserved: the fake encodes the input index as the marker.
    assert [v[0] for v in vecs] == [0.0, 1.0, 2.0]


def test_documents_split_into_batches_of_at_most_batch_size():
    client = _FakeClient(_ok_behaviour())
    e = GeminiEmbedder(client=client, api_key="dummy", batch_size=2)
    vecs = e.embed_documents(["t1", "t2", "t3", "t4", "t5"])
    assert len(vecs) == 5
    sizes = [len(_sent_texts(c["contents"])) for c in client.models.calls]
    assert sizes == [2, 2, 1]


def test_batch_size_is_clamped_to_api_maximum():
    e = GeminiEmbedder(client=_FakeClient(_ok_behaviour()), api_key="dummy", batch_size=5000)
    assert e.batch_size == 100


def test_wrong_number_of_embeddings_is_rejected():
    """If the API silently aggregates inputs, refuse rather than misalign."""

    def aggregated(model, contents, config=None):
        return SimpleNamespace(embeddings=[_vector(DIM)])  # 1 for N texts

    e = GeminiEmbedder(client=_FakeClient(aggregated), api_key="dummy")
    with pytest.raises(EmbeddingError, match="returned 1 embeddings for 3 inputs"):
        e.embed_documents(["a", "b", "c"])


# ---------- task types / prompt prefixes ----------

def test_embedding_2_uses_prompts_and_never_sends_task_type():
    client = _FakeClient(_ok_behaviour())
    e = GeminiEmbedder(client=client, api_key="dummy", model="gemini-embedding-2")
    e.embed_documents(["doc text"])
    e.embed_query("query text")
    doc_config = client.models.calls[0]["config"]
    query_config = client.models.calls[1]["config"]
    if doc_config is not None:
        assert getattr(doc_config, "task_type", None) is None
    if query_config is not None:
        assert getattr(query_config, "task_type", None) is None
    assert _sent_texts(client.models.calls[0]["contents"]) == ["title: none | text: doc text"]
    assert _sent_texts(client.models.calls[1]["contents"]) == [
        "task: search result | query: query text"
    ]


def test_embedding_001_uses_task_type_not_prompt_prefix():
    client = _FakeClient(_ok_behaviour())
    e = GeminiEmbedder(client=client, api_key="dummy", model="gemini-embedding-001")
    e.embed_documents(["doc text"])
    e.embed_query("query text")
    assert client.models.calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert client.models.calls[1]["config"].task_type == "RETRIEVAL_QUERY"
    assert _sent_texts(client.models.calls[0]["contents"]) == ["doc text"]


def test_task_types_can_be_disabled():
    client = _FakeClient(_ok_behaviour())
    e = GeminiEmbedder(client=client, api_key="dummy", use_task_types=False)
    e.embed_query("x")
    assert client.models.calls[0]["config"] is None
    assert _sent_texts(client.models.calls[0]["contents"]) == ["x"]


def test_output_dimensionality_passed_to_api():
    client = _FakeClient(_ok_behaviour(dim=256))
    e = GeminiEmbedder(client=client, api_key="dummy", output_dimensionality=256)
    vec = e.embed_query("revenue")
    assert len(vec) == 256
    assert client.models.calls[0]["config"].output_dimensionality == 256
    assert e.dimension == 256


# ---------- missing API key / SDK ----------

def test_missing_api_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(EmbeddingError, match="GEMINI_API_KEY"):
        GeminiEmbedder()


def test_key_from_env_is_used(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-env-key")
    created = {}

    def _fake_make_client(key):
        created["key"] = key
        return _FakeClient(_ok_behaviour())

    monkeypatch.setattr(GeminiEmbedder, "_make_client", staticmethod(_fake_make_client))
    GeminiEmbedder()
    assert created["key"] == "fake-env-key"


def test_missing_sdk_raises_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "google", None)
    monkeypatch.setitem(sys.modules, "google.genai", None)
    with pytest.raises(EmbeddingError, match="google-genai"):
        GeminiEmbedder(api_key="dummy")


# ---------- failure + retry handling ----------

def test_generic_api_failure_raises_embedding_error():
    def boom(model, contents, config=None):
        raise RuntimeError("server exploded")

    e = GeminiEmbedder(client=_FakeClient(boom), api_key="dummy", max_retries=0)
    with pytest.raises(EmbeddingError, match="Gemini embedding API call failed"):
        e.embed_query("revenue")


def test_rate_limit_retries_then_succeeds(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("app.retrieval.embeddings.time.sleep", lambda s: sleeps.append(s))
    state = {"n": 0}

    def flaky(model, contents, config=None):
        state["n"] += 1
        if state["n"] < 3:
            raise _FakeAPIError(429, "rate limited")
        return _ok_behaviour()(model, contents, config)

    e = GeminiEmbedder(client=_FakeClient(flaky), api_key="dummy", max_retries=3)
    assert len(e.embed_query("revenue")) == DIM
    assert state["n"] == 3
    assert len(sleeps) == 2


def test_rate_limit_retries_exhausted():
    def always_429(model, contents, config=None):
        raise _FakeAPIError(429, "rate limited")

    e = GeminiEmbedder(client=_FakeClient(always_429), api_key="dummy", max_retries=2)
    with pytest.raises(EmbeddingError, match="status=429"):
        e.embed_query("revenue")


def test_server_errors_500_and_503_are_retried(monkeypatch):
    monkeypatch.setattr("app.retrieval.embeddings.time.sleep", lambda s: None)
    state = {"n": 0}

    def flaky(model, contents, config=None):
        state["n"] += 1
        raise _FakeAPIError(503 if state["n"] == 1 else 500, "server")

    e = GeminiEmbedder(client=_FakeClient(flaky), api_key="dummy", max_retries=2)
    with pytest.raises(EmbeddingError, match="status=500"):
        e.embed_query("revenue")
    assert state["n"] == 3


def test_dns_connection_error_is_retried_then_succeeds(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("app.retrieval.embeddings.time.sleep", lambda s: sleeps.append(s))
    state = {"n": 0}

    def flaky(model, contents, config=None):
        state["n"] += 1
        if state["n"] < 3:
            raise _FakeConnectError("[Errno -2] Name or service not known")
        return _ok_behaviour()(model, contents, config)

    e = GeminiEmbedder(client=_FakeClient(flaky), api_key="dummy", max_retries=3)
    assert len(e.embed_query("revenue")) == DIM
    assert state["n"] == 3
    assert len(sleeps) == 2


def test_retry_after_is_honoured(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("app.retrieval.embeddings.time.sleep", lambda s: sleeps.append(s))
    state = {"n": 0}

    def flaky(model, contents, config=None):
        state["n"] += 1
        if state["n"] == 1:
            exc = _FakeAPIError(429, "rate limited")
            exc.retry_after = 7.0
            raise exc
        return _ok_behaviour()(model, contents, config)

    e = GeminiEmbedder(client=_FakeClient(flaky), api_key="dummy", max_retries=2)
    e.embed_query("revenue")
    assert len(sleeps) == 1
    assert 7.0 <= sleeps[0] <= 8.5


def test_daily_quota_is_not_slept_through(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("app.retrieval.embeddings.time.sleep", lambda s: sleeps.append(s))

    def daily_429(model, contents, config=None):
        exc = _FakeAPIError(
            429,
            "Quota exceeded ... quota_metric: EmbedContentRequestsPerDayPerUserPerProject "
            "retryDelay: 64800s",
        )
        raise exc

    e = GeminiEmbedder(client=_FakeClient(daily_429), api_key="dummy", max_retries=5)
    with pytest.raises(EmbeddingQuotaExhausted) as info:
        e.embed_query("revenue")
    assert info.value.retry_after == 64800
    assert sleeps == []  # stopped immediately


def test_per_minute_429_is_retried_not_treated_as_daily(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("app.retrieval.embeddings.time.sleep", lambda s: sleeps.append(s))

    def per_minute(model, contents, config=None):
        raise _FakeAPIError(
            429,
            "Quota exceeded ... quotaId: "
            "EmbedContentRequestsPerMinutePerUserPerProjectPerModel-FreeTier "
            "description: Embed content requests per minute limit exceeded "
            "retryDelay': '12s'",
        )

    e = GeminiEmbedder(client=_FakeClient(per_minute), api_key="dummy", max_retries=1)
    with pytest.raises(EmbeddingError) as info:
        e.embed_query("revenue")
    assert not isinstance(info.value, EmbeddingQuotaExhausted)
    assert len(sleeps) == 1  # retried the per-minute rate limit


def test_daily_quota_id_is_detected_even_with_a_short_retry(monkeypatch):
    monkeypatch.setattr("app.retrieval.embeddings.time.sleep", lambda s: None)

    def per_day(model, contents, config=None):
        raise _FakeAPIError(
            429,
            "Quota exceeded ... quotaId: "
            "EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier "
            "retryDelay': '10s'",
        )

    e = GeminiEmbedder(client=_FakeClient(per_day), api_key="dummy", max_retries=5)
    with pytest.raises(EmbeddingQuotaExhausted):
        e.embed_query("revenue")


def test_client_error_is_not_retried():
    calls = {"n": 0}

    def bad_request(model, contents, config=None):
        calls["n"] += 1
        raise _FakeAPIError(400, "invalid argument")

    e = GeminiEmbedder(client=_FakeClient(bad_request), api_key="dummy", max_retries=3)
    with pytest.raises(EmbeddingError, match="status=400"):
        e.embed_query("revenue")
    assert calls["n"] == 1


# ---------- dimension consistency ----------

def test_dimension_drift_detected():
    def varying(model, contents, config=None):
        n = len(_sent_texts(contents)[0])
        return SimpleNamespace(embeddings=[_vector(n)])

    e = GeminiEmbedder(client=_FakeClient(varying), api_key="dummy")
    e.embed_query("12345678")  # resolves dim = 8
    with pytest.raises(EmbeddingError, match="dimension drift"):
        e.embed_query("1234")  # 4 != 8


def test_dimension_mismatch_with_configured_dim():
    def stubborn_wrong_dim(model, contents, config=None):
        return SimpleNamespace(embeddings=[_vector(5)])

    e = GeminiEmbedder(client=_FakeClient(stubborn_wrong_dim), api_key="dummy", output_dimensionality=8)
    with pytest.raises(EmbeddingError, match="dimension mismatch"):
        e.embed_query("revenue")


# ---------- truncation / empty ----------

def test_oversized_text_is_truncated_before_prefixing():
    client = _FakeClient(_ok_behaviour())
    e = GeminiEmbedder(client=client, api_key="dummy", max_chars=50)
    e.embed_query("x" * 1000)
    sent = _sent_texts(client.models.calls[0]["contents"])[0]
    assert len(sent) == len("task: search result | query: ") + 50
    assert sent.endswith("x" * 50)


def test_document_truncation_keeps_all_outputs_aligned():
    client = _FakeClient(_ok_behaviour())
    e = GeminiEmbedder(client=client, api_key="dummy", max_chars=20)
    vecs = e.embed_documents(["short", "y" * 500, "also short"])
    assert len(vecs) == 3
    sent = _sent_texts(client.models.calls[0]["contents"])
    assert sent[1] == "title: none | text: " + "y" * 20


def test_empty_documents_list_returns_empty():
    e = GeminiEmbedder(client=_FakeClient(_ok_behaviour()), api_key="dummy")
    assert e.embed_documents([]) == []


def test_empty_document_texts_become_zero_vectors_without_breaking_alignment():
    client = _FakeClient(_ok_behaviour())
    e = GeminiEmbedder(client=client, api_key="dummy", output_dimensionality=4)
    vecs = e.embed_documents(["real text", "   ", "more text"])
    assert len(vecs) == 3
    assert vecs[1] == [0.0] * 4
    assert len(client.models.calls) == 1
    assert len(_sent_texts(client.models.calls[0]["contents"])) == 2


def test_empty_query_raises():
    e = GeminiEmbedder(client=_FakeClient(_ok_behaviour()), api_key="dummy")
    with pytest.raises(EmbeddingError, match="empty text"):
        e.embed_query("   ")


# ---------- model fallback ----------

def test_404_falls_back_to_embedding_001_once():
    calls = {"model": []}

    def behaviour(model, contents, config=None):
        calls["model"].append(model)
        if model == "gemini-embedding-2":
            raise _FakeAPIError(404, "model not found")
        return _ok_behaviour()(model, contents, config)

    e = GeminiEmbedder(client=_FakeClient(behaviour), api_key="dummy")
    assert len(e.embed_query("revenue")) == DIM
    assert calls["model"] == ["gemini-embedding-2", "gemini-embedding-001"]
    e.embed_query("another")
    assert calls["model"][-1] == "gemini-embedding-001"


def test_404_on_fallback_model_itself_raises():
    def always_404(model, contents, config=None):
        raise _FakeAPIError(404, "model not found")

    e = GeminiEmbedder(client=_FakeClient(always_404), api_key="dummy")
    with pytest.raises(EmbeddingError, match="status=404"):
        e.embed_query("revenue")


# ---------- configuration / factory ----------

def test_env_configuration_is_picked_up(monkeypatch):
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    monkeypatch.setenv("GEMINI_EMBEDDING_DIMENSIONS", "512")
    client = _FakeClient(_ok_behaviour(dim=512))
    e = GeminiEmbedder(client=client, api_key="dummy")
    assert e.model == "gemini-embedding-001"
    assert e.dimension == 512


def test_provider_label_is_gemini():
    e = GeminiEmbedder(client=_FakeClient(_ok_behaviour()), api_key="dummy")
    assert e.provider_label == "gemini"


def test_make_embedder_default_is_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(
        GeminiEmbedder,
        "_make_client",
        staticmethod(lambda key: _FakeClient(_ok_behaviour())),
    )
    e = make_embedder()
    assert isinstance(e, GeminiEmbedder)


def test_make_embedder_none_provider(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "none")
    with pytest.raises(EmbeddingError, match="disabled"):
        make_embedder()


def test_make_embedder_unknown_provider(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "palm")
    with pytest.raises(EmbeddingError, match="unknown EMBEDDING_PROVIDER"):
        make_embedder()


def test_make_embedder_fake_provider(monkeypatch):
    from app.retrieval.chroma_retriever import FakeEmbedder

    monkeypatch.setenv("EMBEDDING_PROVIDER", "fake")
    e = make_embedder()
    assert isinstance(e, FakeEmbedder)
