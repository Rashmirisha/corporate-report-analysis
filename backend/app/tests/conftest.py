"""Shared pytest config — make `app.*` importable when running `pytest` from
the backend directory.

Also pins the embedding environment for the whole suite so tests are
deterministic and never touch the network or the real ChromaDB:

* ``EMBEDDING_PROVIDER=fake``  — deterministic word-hash embedder, no API key
* ``CRA_CHROMA_DIR``           — a throwaway ChromaDB dir outside the repo
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

# Keep the suite offline even if a real GEMINI_API_KEY exists in backend/.env.
# Individual tests can still override these (monkeypatch.setenv / delenv).
os.environ.setdefault("EMBEDDING_PROVIDER", "fake")
os.environ.setdefault(
    "CRA_CHROMA_DIR",
    os.path.join(tempfile.gettempdir(), "cra_test_chroma"),
)
# Never parse/index the real production PDFs during tests.
os.environ.setdefault("CRA_AUTOLOAD_PDFS", "0")
os.environ.setdefault(
    "CRA_UPLOADS_DIR",
    tempfile.mkdtemp(prefix="cra_test_uploads_"),
)
# Isolate the on-disk runtime state (agent/comparison persistence) per test run.
os.environ.setdefault(
    "CRA_RUNTIME_STATE_DIR",
    tempfile.mkdtemp(prefix="cra_test_runtime_"),
)


@pytest.fixture(autouse=True)
def _isolate_chroma_per_test(tmp_path, monkeypatch):
    """Give API upload tests a clean vector store; never touch production Chroma."""
    monkeypatch.setenv("CRA_CHROMA_DIR", str(tmp_path / "chroma_db"))
