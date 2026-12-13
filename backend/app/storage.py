"""In-process corpus store for Stage 1.

Stage 2+ can swap this for a DB or vector index without changing call sites.
"""
from __future__ import annotations

import threading
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Optional

from app.schemas import Company, CompanyState, Corpus


class CorpusStore:
    def __init__(self, *, persistent: bool = False, persistence_path: Path | None = None, uploads_root: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._corpus = Corpus()
        self._state_path = persistence_path if persistence_path is not None else (self._persistence_path() if persistent else None)
        self._uploads_root = uploads_root or Path(os.environ.get(
            "CRA_UPLOADS_DIR", str(Path(__file__).resolve().parents[1] / "data" / "uploads")
        ))
        if self._state_path is not None:
            self._restore()

    @staticmethod
    def _persistence_path() -> Optional[Path]:
        raw_dir = os.environ.get("CRA_RUNTIME_STATE_DIR", "").strip()
        if raw_dir == "0":
            return None
        base = Path(raw_dir) if raw_dir else Path(__file__).resolve().parents[1] / "data" / "runtime_state"
        return base / "corpus.json"

    def _write_snapshot(self, corpus: Corpus) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix="corpus.", suffix=".tmp", dir=str(self._state_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(corpus.model_dump_json())
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self._state_path)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    def _restore(self) -> None:
        assert self._state_path is not None
        try:
            saved = Corpus.model_validate_json(self._state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except Exception:
            # A corrupt state snapshot must never make the API fail to start.
            return

        valid = Corpus()
        for state in (saved.state_a, saved.state_b):
            if state is None:
                continue
            pdf = self._uploads_root / state.company / f"{state.source.document_sha256}.pdf"
            try:
                digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
            except OSError:
                continue
            if digest == state.source.document_sha256:
                if state.company == "A":
                    valid.state_a = state
                else:
                    valid.state_b = state
        self._corpus = valid

    def set(self, state: CompanyState) -> None:
        with self._lock:
            candidate = Corpus.model_validate(self._corpus.model_dump())
            if state.company == "A":
                candidate.state_a = state
            elif state.company == "B":
                candidate.state_b = state
            else:
                raise ValueError(f"unknown company {state.company!r}")
            self._write_snapshot(candidate)
            self._corpus = candidate

    def get(self, company: Company) -> Optional[CompanyState]:
        with self._lock:
            return self._corpus.state_a if company == "A" else self._corpus.state_b

    def corpus(self) -> Corpus:
        with self._lock:
            # Return a shallow copy so callers can't mutate stored state.
            return Corpus.model_validate(self._corpus.model_dump())

    def reset(self) -> None:
        with self._lock:
            empty = Corpus()
            self._write_snapshot(empty)
            self._corpus = empty

    def clear_company(self, company: Company) -> None:
        with self._lock:
            candidate = Corpus.model_validate(self._corpus.model_dump())
            if company == "A":
                candidate.state_a = None
            elif company == "B":
                candidate.state_b = None
            else:
                raise ValueError(f"unknown company {company!r}")
            self._write_snapshot(candidate)
            self._corpus = candidate


# Single global instance for the FastAPI app.
store = CorpusStore(persistent=True)
