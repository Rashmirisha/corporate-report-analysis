"""Embedding service — Google Gemini embeddings for the RAG pipeline.

This module replaces the previous Ollama-based embeddings (nomic-embed-text)
as the DEFAULT embedder for ChromaDB indexing and querying. The
``OllamaEmbedder`` is kept in ``chroma_retriever.py`` but is no longer the
default; nothing else in the pipeline changed.

Design:

* Uses Google's official ``google-genai`` SDK
  (``pip install google-genai``) — no hand-rolled HTTP.
* Reads ``GEMINI_API_KEY`` from the project-local ``backend/.env`` (same
  loading pattern as ``app.agents.llm_client``). Real environment variables
  always win (``override=False``); nothing in an existing ``.env`` is
  overwritten.
* Prefers ``gemini-embedding-2`` (8,192-token input, 128–3072 output dims).
  If the configured API does not know that model (HTTP 404), it falls back
  once to ``gemini-embedding-001`` and logs a warning.
* The SAME model + the SAME fixed ``output_dimensionality`` are used for
  both indexing and querying, so every vector in a collection has one
  consistent dimension.

Genuine batching (verified against the installed SDK 3.3.0 and a local mock
server, zero Gemini quota):

* Passing ``contents=[types.Content(parts=[types.Part(text=t)]), ...]``
  makes the SDK emit ONE ``:batchEmbedContents`` HTTP POST with one
  ``requests[]`` entry per text and returns one embedding per text, in
  order.
* Passing a plain ``list[str]`` is a trap: the SDK puts every string into a
  single ``requests[]`` entry, so the API returns ONE aggregated embedding.
  This module therefore always wraps each text in its own ``Content`` and
  validates that the number of returned vectors equals the number of
  inputs.

Quota handling:

* The free tier for ``gemini-embedding-2`` is ~1,000 texts/day. A daily
  quota reset (retry-after measured in hours) is surfaced immediately as
  ``EmbeddingQuotaExhausted`` instead of sleeping for hours. The reindex
  script catches it, keeps its staging collection and exits with code 2 so
  the run can resume after the reset.
* Transient failures (DNS/connection errors, 429 per-minute, 500, 503) are
  retried with exponential backoff and honour the server's retry-after.

Configuration (all optional, defaults in parentheses):

* ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``  — required for real embeddings
* ``GEMINI_EMBEDDING_MODEL``               — (gemini-embedding-2)
* ``GEMINI_EMBEDDING_DIMENSIONS``          — (768) fixed output dim; "" = model default
* ``GEMINI_EMBEDDING_MAX_CHARS``           — (16000) hard truncation per text
* ``GEMINI_EMBEDDING_BATCH_SIZE``          — (100) texts per batch API request (max 100)
* ``GEMINI_EMBEDDING_MAX_RETRIES``         — (5) retries for 429/500/503/DNS
* ``GEMINI_EMBEDDING_MIN_INTERVAL``        — (0.7) min seconds between HTTP requests
* ``GEMINI_EMBEDDING_TASK_TYPES``          — (1) use prompt prefixes (embedding-2)
* ``EMBEDDING_PROVIDER``                   — (gemini) or "fake"/"ollama"/"none"
"""
from __future__ import annotations

import logging
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, List, Optional, Protocol, Sequence

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# ---------- module-level, thread-safe rate limiter ----------
# Free tier allows ~100 embedding requests/minute. We pace requests so
# bursts don't trip the per-minute quota. Paid tiers can lower
# GEMINI_EMBEDDING_MIN_INTERVAL (e.g. 0.02).
_RATE_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0

# Load .env from the backend folder if present, otherwise from the repo root.
# Same pattern as app.agents.llm_client — existing env vars always win.
_BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent
for _candidate in (_BACKEND_ROOT / ".env", _BACKEND_ROOT.parent / ".env"):
    if _candidate.exists():
        load_dotenv(_candidate, override=False)


# ---------- errors ----------

class EmbeddingError(RuntimeError):
    """Raised for any embedding failure (missing key, API error, bad input)."""


class EmbeddingMismatchError(EmbeddingError):
    """The stored collection was built with a DIFFERENT embedding model/dim.

    Never mix vectors from two embedding models — the caller must re-index
    (e.g. ``ChromaRetriever.reindex_company``) before searching.
    """


class EmbeddingQuotaExhausted(EmbeddingError):
    """The daily embedding quota is exhausted (reset is hours away).

    Callers should STOP embedding, preserve any partial progress and resume
    after the quota resets instead of retrying in a tight loop.
    """

    def __init__(self, message: str, *, retry_after: Optional[float] = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


# ---------- embedder protocol ----------

class Embedder(Protocol):
    """Anything that can embed documents and queries (same vector space)."""

    model: str

    def embed_documents(self, texts: List[str]) -> List[List[float]]: ...
    def embed_query(self, text: str) -> List[float]: ...


# ---------- Gemini embedder ----------

# Status codes worth retrying (rate limits + transient server errors).
_RETRYABLE_STATUS = frozenset({429, 500, 503})
_FALLBACK_STATUS = 404
_FALLBACK_MODEL = "gemini-embedding-001"

# SDK/API maximum for one batchEmbedContents request.
_MAX_BATCH = 100

# A retry-after this large means "quota resets later" (daily), not a blip.
_QUOTA_RETRY_THRESHOLD = 3600.0

# Prompt prefixes recommended by Google for gemini-embedding-2 (the model
# does not accept task_type). Applied consistently to index AND query time.
_DOC_PREFIX = "title: none | text: "
_QUERY_PREFIX = "task: search result | query: "

# Exception class names that indicate a transient network problem.
_TRANSIENT_EXC_NAMES = (
    "connecterror",
    "connecttimeout",
    "readtimeout",
    "writetimeout",
    "timeout",
    "timeoutexception",
    "gaierror",
    "herror",
    "remoteprotocol",
    "serverdisconnected",
    "transport",
    "network",
    "apiconnection",
)


def _status_code(exc: BaseException) -> Optional[int]:
    """Best-effort HTTP status from an SDK exception (works with mocks too)."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status
    return None


def _is_transient_network_error(exc: BaseException) -> bool:
    """True for DNS/connection/timeout failures worth retrying."""
    name = type(exc).__name__.lower()
    if any(token in name for token in _TRANSIENT_EXC_NAMES):
        return True
    text = str(exc).lower()
    return any(
        token in text
        for token in (
            "name or service not known",
            "getaddrinfo",
            "nodename nor servname",
            "connection reset",
            "connection refused",
            "connection aborted",
            "server disconnected",
            "temporary failure in name resolution",
            "network is unreachable",
        )
    )


class GeminiEmbedder:
    """Embeddings via the official Gemini API (``google-genai`` SDK).

    The same instance must be used for indexing AND querying: model and
    output dimensionality are fixed at construction, guaranteeing that every
    vector lives in the same space.
    """

    provider_label = "gemini"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        output_dimensionality: Optional[int] = None,
        max_chars: Optional[int] = None,
        max_retries: Optional[int] = None,
        use_task_types: Optional[bool] = None,
        min_interval: Optional[float] = None,
        batch_size: Optional[int] = None,
        client: Any = None,  # injectable for tests (any object with .models.embed_content)
    ) -> None:
        self.model = (
            model
            if model is not None
            else (os.environ.get("GEMINI_EMBEDDING_MODEL", "").strip() or "gemini-embedding-2")
        )
        self._preferred_model = self.model

        raw_dim = os.environ.get("GEMINI_EMBEDDING_DIMENSIONS", "").strip()
        self.output_dimensionality = (
            output_dimensionality
            if output_dimensionality is not None
            else (int(raw_dim) if raw_dim else None)
        )

        self.max_chars = (
            max_chars
            if max_chars is not None
            else int(os.environ.get("GEMINI_EMBEDDING_MAX_CHARS", "16000"))
        )
        self.max_retries = (
            max_retries
            if max_retries is not None
            else max(0, int(os.environ.get("GEMINI_EMBEDDING_MAX_RETRIES", "5")))
        )
        raw_batch = os.environ.get("GEMINI_EMBEDDING_BATCH_SIZE", "100").strip()
        requested_batch = (
            batch_size
            if batch_size is not None
            else (int(raw_batch) if raw_batch else _MAX_BATCH)
        )
        self.batch_size = max(1, min(_MAX_BATCH, int(requested_batch)))
        self.use_task_types = (
            use_task_types
            if use_task_types is not None
            else os.environ.get("GEMINI_EMBEDDING_TASK_TYPES", "1").strip()
            not in ("0", "false", "no", "off")
        )

        raw_interval = os.environ.get("GEMINI_EMBEDDING_MIN_INTERVAL", "0.7").strip()
        self.min_interval = (
            min_interval
            if min_interval is not None
            else (float(raw_interval) if raw_interval else 0.0)
        )

        self._resolved_dim: Optional[int] = None
        self._fallback_used = False
        self._client = client  # when provided, no SDK/key is needed (tests)

        if self._client is None:
            key = api_key if api_key is not None else self._key_from_env()
            if not key:
                raise EmbeddingError(
                    "GEMINI_API_KEY is not set. Add it to backend/.env "
                    "(e.g. GEMINI_API_KEY=AIza...) or export it in the shell. "
                    "Get a key at https://aistudio.google.com/apikey"
                )
            self._client = self._make_client(key)

    # ---- construction helpers ----

    @staticmethod
    def _key_from_env() -> Optional[str]:
        for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            value = os.environ.get(name, "").strip()
            if value:
                return value
        return None

    @staticmethod
    def _make_client(api_key: str) -> Any:
        try:
            from google import genai as _genai
        except ImportError as exc:  # pragma: no cover - depends on install
            raise EmbeddingError(
                "The official Gemini SDK is not installed. Run: "
                "pip install google-genai"
            ) from exc
        return _genai.Client(api_key=api_key)

    @staticmethod
    def _make_config(kwargs: dict) -> Any:
        """Build the SDK's EmbedContentConfig when available (else a dict)."""
        if not kwargs:
            return None
        try:
            from google.genai import types as _types

            return _types.EmbedContentConfig(**kwargs)
        except Exception:  # pragma: no cover - only without the SDK
            return dict(kwargs)

    @staticmethod
    def _content(text: str) -> Any:
        """Wrap one text in its own ``Content`` so the SDK sends one request
        item per text (a plain ``list[str]`` would be merged into one)."""
        try:
            from google.genai import types as _types

            return _types.Content(parts=[_types.Part(text=text)])
        except Exception:  # pragma: no cover - only without the SDK
            return text

    def _contents(self, texts: Sequence[str]) -> list:
        return [self._content(t) for t in texts]

    # ---- dimension handling ----

    @property
    def dimension(self) -> Optional[int]:
        """Configured or first-observed vector dimension (None until known)."""
        return self.output_dimensionality if self.output_dimensionality is not None else self._resolved_dim

    def _validate_dimension(self, values: Sequence[float], *, model: str) -> None:
        if self.output_dimensionality is not None and len(values) != self.output_dimensionality:
            raise EmbeddingError(
                f"embedding dimension mismatch: configured "
                f"output_dimensionality={self.output_dimensionality} but the API "
                f"returned {len(values)} (model={model})"
            )
        if self._resolved_dim is None:
            self._resolved_dim = len(values)
            logger.debug("Gemini embedding dimension resolved: %s", self._resolved_dim)
        elif len(values) != self._resolved_dim:
            raise EmbeddingError(
                f"embedding dimension drift: expected {self._resolved_dim} but got "
                f"{len(values)} — vectors would not be comparable (model={model})"
            )

    # ---- prompt prefixes / config ----

    @property
    def _uses_prompt_prefixes(self) -> bool:
        """gemini-embedding-2 rejects task_type; use in-text instructions."""
        return "gemini-embedding-2" in self.model

    def _prepare_text(self, text: str, task_type: Optional[str]) -> str:
        truncated = text if len(text) <= self.max_chars else text[: self.max_chars]
        if len(truncated) < len(text):
            logger.debug(
                "truncated embedding input from %s to %s chars", len(text), self.max_chars
            )
        if not self.use_task_types or not task_type or not self._uses_prompt_prefixes:
            return truncated
        prefix = _DOC_PREFIX if task_type == "RETRIEVAL_DOCUMENT" else _QUERY_PREFIX
        return prefix + truncated

    def _config_for(self, task_type: Optional[str]) -> Any:
        config_kwargs: dict[str, Any] = {}
        if self.output_dimensionality is not None:
            config_kwargs["output_dimensionality"] = self.output_dimensionality
        # gemini-embedding-2 does not accept task_type (400) — the task
        # instruction goes into the text instead.
        if self.use_task_types and task_type and not self._uses_prompt_prefixes:
            config_kwargs["task_type"] = task_type
        return self._make_config(config_kwargs)

    # ---- retry / rate limiting ----

    def _rate_limit(self) -> None:
        """Pace requests to stay under the per-minute quota (free tier ~100).

        Thread-safe: serialises the *start* of each request so concurrent
        callers cannot burst past the quota.
        """
        global _LAST_REQUEST_AT
        if self.min_interval <= 0:
            return
        with _RATE_LOCK:
            now = time.monotonic()
            wait = _LAST_REQUEST_AT + self.min_interval - now
            if wait > 0:
                time.sleep(wait)
            _LAST_REQUEST_AT = time.monotonic()

    @staticmethod
    def _parse_retry_after(exc: BaseException) -> Optional[float]:
        """Best-effort extraction of the server-suggested retry delay (seconds)."""
        for attr in ("retry_after", "retry_delay"):
            v = getattr(exc, attr, None)
            if isinstance(v, (int, float)) and v > 0:
                return float(v)
        text = str(exc)

        # "Please retry in 21.5s", "retryDelay: 64800s"
        for pattern in (
            r"retry in (\d+(?:\.\d+)?)\s*s",
            r"retryDelay[^0-9]*(\d+(?:\.\d+)?)\s*s",
        ):
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                return float(m.group(1))

        # "retryDelay: 18h", "retry in 1h2m3s"
        m = re.search(
            r"(?:retryDelay[^0-9]*|retry in\s*)(\d+(?:\.\d+)?)\s*h",
            text,
            re.IGNORECASE,
        )
        if m:
            return float(m.group(1)) * 3600.0
        return None

    @staticmethod
    def _quota_scope(exc: BaseException) -> Optional[str]:
        """Return ``"day"`` / ``"minute"`` when the API names the quota."""
        text = str(exc)
        if re.search(r"PerDay|per[\s_-]*day|daily\s+(?:quota|limit)", text, re.IGNORECASE):
            return "day"
        if re.search(r"PerMinute|per[\s_-]*minute|per[\s_-]*min\b", text, re.IGNORECASE):
            return "minute"
        return None

    @classmethod
    def _is_daily_quota(cls, exc: BaseException, retry_after: Optional[float]) -> bool:
        scope = cls._quota_scope(exc)
        if scope == "day":
            return True
        if scope == "minute":
            return False
        # Unknown scope: only a multi-hour reset implies a daily quota. Short
        # 429s are per-minute rate limits and must be retried, not abandoned.
        if retry_after is not None and retry_after >= _QUOTA_RETRY_THRESHOLD:
            return True
        text = str(exc).lower()
        return "quota" in text and "per day" in text

    # ---- core batched call ----

    def _embed_batch(self, texts: Sequence[str], task_type: Optional[str]) -> List[List[float]]:
        """Embed up to ``_MAX_BATCH`` texts in ONE batch request, in order."""
        if not texts:
            return []
        if len(texts) > _MAX_BATCH:
            raise EmbeddingError(
                f"batch too large: {len(texts)} texts (API max {_MAX_BATCH})"
            )
        for text in texts:
            if not isinstance(text, str):
                raise EmbeddingError(f"cannot embed non-string input: {type(text)!r}")
            if not text.strip():
                raise EmbeddingError("cannot embed empty text")

        prepared = [self._prepare_text(t, task_type) for t in texts]

        attempt = 0
        while True:
            config = self._config_for(task_type)
            self._rate_limit()
            try:
                result = self._client.models.embed_content(
                    model=self.model,
                    contents=self._contents(prepared),
                    config=config,
                )
                embeddings = list(getattr(result, "embeddings", None) or [])
                if len(embeddings) != len(texts):
                    raise EmbeddingError(
                        f"Gemini returned {len(embeddings)} embeddings for "
                        f"{len(texts)} inputs (model={self.model}); refusing to "
                        "misalign chunks and vectors"
                    )
                vectors: List[List[float]] = []
                for embedding in embeddings:
                    values = list(getattr(embedding, "values", None) or [])
                    if not values:
                        raise EmbeddingError(
                            f"Gemini returned an empty embedding vector for model={self.model}"
                        )
                    self._validate_dimension(values, model=self.model)
                    vectors.append([float(v) for v in values])
                return vectors
            except EmbeddingError:
                raise
            except Exception as exc:  # noqa: BLE001 - normalised below
                status = _status_code(exc)
                retry_after = self._parse_retry_after(exc)

                # Model not available on this API key → one-time fallback.
                if status == _FALLBACK_STATUS and not self._fallback_used:
                    self._fallback_used = True
                    self.model = _FALLBACK_MODEL
                    logger.warning(
                        "embedding model %s not available (404); falling back to %s",
                        self._preferred_model,
                        self.model,
                    )
                    continue

                # Daily quota: stop immediately, let the caller resume later.
                if self._is_daily_quota(exc, retry_after):
                    hours = (retry_after / 3600.0) if retry_after else None
                    detail = (
                        f" (resets in ~{hours:.1f}h)" if hours is not None else ""
                    )
                    raise EmbeddingQuotaExhausted(
                        "Gemini daily embedding quota exhausted"
                        f"{detail} — stop and resume after the reset "
                        f"(model={self.model})",
                        retry_after=retry_after,
                    ) from exc

                transient = status in _RETRYABLE_STATUS or _is_transient_network_error(exc)
                if transient and attempt < self.max_retries:
                    attempt += 1
                    if retry_after is not None:
                        delay = min(120.0, max(2.0, retry_after)) + random.uniform(0, 1.0)
                    else:
                        delay = min(30.0, (0.5 * (2 ** (attempt - 1)))) + random.uniform(0, 0.25)
                    logger.warning(
                        "Gemini embedding request failed (status=%s, %s), retry "
                        "%s/%s in %.1fs: %s",
                        status,
                        type(exc).__name__,
                        attempt,
                        self.max_retries,
                        delay,
                        exc,
                    )
                    time.sleep(delay)
                    continue

                raise EmbeddingError(
                    f"Gemini embedding API call failed "
                    f"(model={self.model}, status={status}): {type(exc).__name__}: {exc}"
                ) from exc

    def _embed_one(self, text: str, task_type: Optional[str]) -> List[float]:
        """Embed exactly one text (backwards-compatible helper)."""
        if not isinstance(text, str):
            raise EmbeddingError(f"cannot embed non-string input: {type(text)!r}")
        if not text.strip():
            raise EmbeddingError("cannot embed empty text")
        return self._embed_batch([text], task_type)[0]

    # ---- public API (Embedder protocol) ----

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed document texts in genuine batches; order and count preserved.

        Empty inputs become zero vectors rather than shifting alignment. The
        number of HTTP calls is ``ceil(non_empty / batch_size)`` — each call
        carries one request item per text.
        """
        if not texts:
            return []

        zero_dim = self.output_dimensionality or self._resolved_dim or 768
        prepared = [
            t if (isinstance(t, str) and t.strip()) else None for t in texts
        ]
        missing = [i for i, t in enumerate(prepared) if t is None]
        if missing:
            logger.warning(
                "skipping %s empty document text(s) at indices %s — they get "
                "zero vectors to preserve alignment",
                len(missing),
                missing[:5],
            )

        result: List[Optional[List[float]]] = [None] * len(prepared)
        for i, text in enumerate(prepared):
            if text is None:
                result[i] = [0.0] * zero_dim

        pending = [i for i, text in enumerate(prepared) if text is not None]
        for start in range(0, len(pending), self.batch_size):
            indices = pending[start : start + self.batch_size]
            vectors = self._embed_batch(
                [prepared[i] for i in indices],  # type: ignore[list-item]
                task_type="RETRIEVAL_DOCUMENT",
            )
            for i, vector in zip(indices, vectors):
                result[i] = vector

        return [vector if vector is not None else [0.0] * zero_dim for vector in result]

    def embed_query(self, text: str) -> List[float]:
        """Embed one query with the same model/dimension as the documents."""
        return self._embed_one(text, task_type="RETRIEVAL_QUERY")


# ---------- factory ----------

def make_embedder() -> Embedder:
    """Build the embedder selected by ``EMBEDDING_PROVIDER``.

    Default is Gemini (needs ``GEMINI_API_KEY``). ``fake`` gives the
    deterministic offline embedder used by tests; ``ollama`` restores the
    previous local behaviour; ``none`` disables embeddings entirely
    (callers fall back to TF-IDF).
    """
    provider = os.environ.get("EMBEDDING_PROVIDER", "").strip().lower()
    if provider in ("", "gemini", "auto"):
        return GeminiEmbedder()
    if provider == "fake":
        from app.retrieval.chroma_retriever import FakeEmbedder  # deferred: circular import

        return FakeEmbedder()
    if provider == "ollama":
        from app.retrieval.chroma_retriever import OllamaEmbedder  # deferred: circular import

        return OllamaEmbedder(model=os.environ.get("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"))
    if provider == "none":
        raise EmbeddingError("EMBEDDING_PROVIDER=none — semantic embeddings are disabled")
    raise EmbeddingError(
        f"unknown EMBEDDING_PROVIDER {provider!r} "
        "(expected one of: gemini, fake, ollama, none)"
    )


__all__ = [
    "Embedder",
    "EmbeddingError",
    "EmbeddingMismatchError",
    "EmbeddingQuotaExhausted",
    "GeminiEmbedder",
    "make_embedder",
]
