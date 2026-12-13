"""Production bootstrap / startup-loader tests (offline, tiny PDFs)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from app import bootstrap
from app.storage import CorpusStore
from app.tests._fixtures import build_minimal_pdf_two_pages


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Point the bootstrap module at a temp uploads/cache directory."""
    uploads = tmp_path / "uploads"
    cache = tmp_path / "state_cache"
    uploads.mkdir()
    cache.mkdir()
    (uploads / "A").mkdir()
    (uploads / "B").mkdir()

    pdf = build_minimal_pdf_two_pages(
        "Acme FY24 revenue grew strongly.",
        "Acme FY24 profit improved on lower costs.",
    )
    sha = hashlib.sha256(pdf).hexdigest()
    (uploads / "A" / f"{sha}.pdf").write_bytes(pdf)

    manifest = {
        "A": {
            "sha256": sha,
            "document_name": "Acme.pdf",
            "company_label": "Acme",
        }
    }
    monkeypatch.setattr(bootstrap, "UPLOADS_ROOT", uploads)
    monkeypatch.setattr(bootstrap, "STATE_CACHE_DIR", cache)
    monkeypatch.setattr(bootstrap, "PRODUCTION_MANIFEST", manifest)
    return {"sha": sha, "pdf": pdf, "cache": cache, "uploads": uploads}


def test_load_or_ingest_uses_cache_on_second_call(sandbox, monkeypatch):
    calls = {"n": 0}
    real = bootstrap.ingest_pdf_bytes

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(bootstrap, "ingest_pdf_bytes", counting)

    first = bootstrap.load_or_ingest("A")
    second = bootstrap.load_or_ingest("A")

    assert calls["n"] == 1  # second load came from the JSON cache
    assert first.source.document_sha256 == sandbox["sha"]
    assert first.chunk_count > 0
    assert second.chunk_count == first.chunk_count
    assert second.source.page_count == first.source.page_count
    cache_file = bootstrap._cache_path("A")
    assert cache_file.exists()
    json.loads(cache_file.read_text(encoding="utf-8"))


def test_corrupt_cache_falls_back_to_reingest(sandbox, monkeypatch):
    calls = {"n": 0}
    real = bootstrap.ingest_pdf_bytes

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(bootstrap, "ingest_pdf_bytes", counting)
    bootstrap.load_or_ingest("A")
    bootstrap._cache_path("A").write_text("{not valid json", encoding="utf-8")
    bootstrap.load_or_ingest("A")
    assert calls["n"] == 2


def test_register_existing_is_idempotent(sandbox, monkeypatch):
    calls = {"n": 0}
    real = bootstrap.ingest_pdf_bytes

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(bootstrap, "ingest_pdf_bytes", counting)
    target = CorpusStore()

    first = bootstrap.register_existing(target, companies=("A",), use_cache=False)
    assert first == {"A": "loaded"}
    assert target.get("A") is not None

    second = bootstrap.register_existing(target, companies=("A",), use_cache=False)
    assert second == {"A": "already"}
    assert calls["n"] == 1  # no duplicate ingestion


def test_register_existing_reports_failure_without_raising(sandbox, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(bootstrap, "ingest_pdf_bytes", boom)
    target = CorpusStore()
    status = bootstrap.register_existing(target, companies=("A",), use_cache=False)
    assert status == {"A": "failed"}
    assert target.get("A") is None


def test_bootstrap_is_disabled_by_env(monkeypatch):
    monkeypatch.setenv("CRA_AUTOLOAD_PDFS", "0")

    def should_not_run(*args, **kwargs):
        raise AssertionError("bootstrap must not register PDFs when disabled")

    monkeypatch.setattr(bootstrap, "register_existing", should_not_run)
    bootstrap.bootstrap_app()  # must return silently


def test_production_manifest_excludes_everything_but_the_two_reports():
    assert set(bootstrap.PRODUCTION_MANIFEST) == {"A", "B"}
    assert bootstrap.PRODUCTION_MANIFEST["A"]["sha256"].startswith("5e909788")
    assert bootstrap.PRODUCTION_MANIFEST["B"]["sha256"].startswith("467c23a8")
