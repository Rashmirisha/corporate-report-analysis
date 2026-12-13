"""Regression tests for the re-index script's failure/quota/exit behaviour.

These don't touch Gemini or Chroma: ``_process`` and ``main`` are exercised
with fakes so we can prove that:
* a quota error stops the run with exit code 2 (staging preserved);
* an embedding failure stops the run with exit code 1;
* an intentional partial run stops with exit code 3;
* the success banner is printed ONLY when every company completed.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.retrieval.embeddings import EmbeddingError, EmbeddingQuotaExhausted
from scripts import reindex_targeted as script


class _FakeRetriever:
    _embedder = SimpleNamespace(model="fake-model", dimension=8, batch_size=100)

    def __init__(self, *, outcome=None, info=None):
        self.outcome = outcome
        self._info = info or {
            "count": 0,
            "embedding_model": None,
            "staging_count": 0,
        }

    @staticmethod
    def _staging_name(company):
        return f"company_{company.lower()}__staging"

    def embedding_info(self, company):
        return dict(self._info)

    def verify_collection(self, company, **kwargs):
        return {
            "collection": f"company_{company.lower()}",
            "count": 0,
            "embedding_model": None,
            "embedding_dim": None,
            "active_model": "fake-model",
            "active_dim": 8,
            "pages_indexed": 0,
            "documents": [],
            "shas": [],
            "foreign_vectors": 0,
            "problems": [],
        }

    def reindex_company(self, company, chunks, **kwargs):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def _fake_state():
    chunk = SimpleNamespace(page_number=1)
    return SimpleNamespace(
        chunks=[chunk],
        tables=[],
        source=SimpleNamespace(
            document_sha256=script.TARGETS["A"]["sha256"],
            page_count=1,
        ),
    )


@pytest.fixture
def patched_process(monkeypatch, tmp_path):
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    monkeypatch.setattr(script, "locate_target", lambda company: pdf)
    monkeypatch.setattr(script, "load_or_ingest", lambda *a, **k: _fake_state())
    return tmp_path


def _run(retriever, patched_process):
    return script._process(
        "A",
        retriever,
        dry_run=False,
        verify_only=False,
        batch_size=100,
        max_new_texts=None,
        resume=True,
        use_cache=True,
    )


def test_quota_exhaustion_returns_quota_status_without_success(patched_process, capsys):
    retriever = _FakeRetriever(outcome=EmbeddingQuotaExhausted("daily quota", retry_after=68400))
    status, detail = _run(retriever, patched_process)
    out = capsys.readouterr().out
    assert status == "quota"
    assert "QUOTA EXHAUSTED" in out
    assert "Staging progress preserved" in out
    assert "POST-CHECK" not in out


def test_embedding_failure_returns_failed_status(patched_process, capsys):
    retriever = _FakeRetriever(outcome=EmbeddingError("API down"))
    status, detail = _run(retriever, patched_process)
    out = capsys.readouterr().out
    assert status == "failed"
    assert "RE-INDEX FAILED" in out


def test_partial_run_returns_partial_status(patched_process, capsys):
    report = SimpleNamespace(staged=1, expected=2, added=1, activated=False)
    retriever = _FakeRetriever(outcome=report)
    status, detail = _run(retriever, patched_process)
    out = capsys.readouterr().out
    assert status == "partial"
    assert "INCOMPLETE" in out


@pytest.fixture
def patched_main(monkeypatch):
    monkeypatch.setattr(
        script,
        "make_embedder",
        lambda: SimpleNamespace(model="fake-model", dimension=8, batch_size=100),
    )
    monkeypatch.setattr(script, "ChromaRetriever", lambda **kwargs: object())


def _set_argv(monkeypatch, *extra):
    monkeypatch.setattr(sys, "argv", ["reindex_targeted", *extra])


def test_main_exits_2_on_quota_and_does_not_print_success(monkeypatch, patched_main, capsys):
    _set_argv(monkeypatch)
    monkeypatch.setattr(script, "_process", lambda *a, **k: ("quota", "daily"))
    rc = script.main()
    out = capsys.readouterr().out
    assert rc == 2
    assert "OK - targeted re-index complete" not in out
    assert "STOPPED - Gemini daily quota exhausted" in out


def test_main_exits_1_on_failure_and_does_not_print_success(monkeypatch, patched_main, capsys):
    _set_argv(monkeypatch)
    monkeypatch.setattr(script, "_process", lambda *a, **k: ("failed", "boom"))
    rc = script.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "OK - targeted re-index complete" not in out
    assert "FAILED - re-index did not complete" in out


def test_main_exits_3_on_partial_and_does_not_print_success(monkeypatch, patched_main, capsys):
    _set_argv(monkeypatch)
    monkeypatch.setattr(script, "_process", lambda *a, **k: ("partial", "1/2"))
    rc = script.main()
    out = capsys.readouterr().out
    assert rc == 3
    assert "OK - targeted re-index complete" not in out
    assert "STOPPED - run intentionally incomplete" in out


def test_main_prints_success_only_when_all_complete(monkeypatch, patched_main, capsys):
    _set_argv(monkeypatch)
    monkeypatch.setattr(script, "_process", lambda *a, **k: ("complete", "ok"))
    rc = script.main()
    out = capsys.readouterr().out
    assert rc == 0
    assert "OK - targeted re-index complete and verified." in out


def test_main_stops_after_first_failing_company(monkeypatch, patched_main, capsys):
    _set_argv(monkeypatch)
    calls = []

    def fake_process(company, *a, **k):
        calls.append(company)
        return ("failed", "boom") if company == "A" else ("complete", "ok")

    monkeypatch.setattr(script, "_process", fake_process)
    rc = script.main()
    assert rc == 1
    assert calls == ["A"]  # B was never attempted after A failed
