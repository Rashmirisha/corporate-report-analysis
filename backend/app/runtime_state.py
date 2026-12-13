"""Tiny JSON persistence for the in-memory run registries.

The Stage-2 agent analyses and the Stage-3 comparison live in process-local
registries. On a CPU-only host a full agent run takes ~12 minutes, so losing
those results on every restart is expensive. This module mirrors the registries
to a small JSON directory and restores the last *completed* result at import.

Design rules:
  * Best-effort: any I/O failure is swallowed; the API keeps working in memory.
  * Atomic writes via a temp file + ``os.replace`` so a crash cannot leave a
    half-written JSON file.
  * ``CRA_RUNTIME_STATE_DIR=0`` disables persistence entirely (tests use a
    throwaway directory instead).
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

_DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "runtime_state"


def _state_dir() -> Optional[Path]:
    raw = os.environ.get("CRA_RUNTIME_STATE_DIR", "").strip()
    if raw == "0":
        return None
    base = Path(raw) if raw else _DEFAULT_DIR
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return base


def _path(name: str) -> Optional[Path]:
    base = _state_dir()
    if base is None:
        return None
    safe = "".join(ch for ch in name if ch.isalnum() or ch in ("_", "-"))
    if not safe:
        return None
    return base / f"{safe}.json"


def save(name: str, payload: Any) -> None:
    """Atomically write ``payload`` as JSON. Never raises."""
    path = _path(name)
    if path is None:
        return
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
    except (OSError, TypeError, ValueError):
        try:
            if "tmp_name" in locals() and os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass


def load(name: str) -> Any:
    """Read a previously saved payload, or ``None`` when absent/corrupt."""
    path = _path(name)
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def clear(name: str) -> None:
    """Delete a saved payload. Never raises."""
    path = _path(name)
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
