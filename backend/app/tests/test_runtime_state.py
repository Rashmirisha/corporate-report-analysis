"""Tests for the tiny runtime-state persistence helper."""
from __future__ import annotations

import json

from app import runtime_state


def test_save_load_roundtrip(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CRA_RUNTIME_STATE_DIR", str(tmp_path))
    payload = {"status": "completed", "analysis": {"company": "A"}}
    runtime_state.save("agent_A", payload)
    assert runtime_state.load("agent_A") == payload
    assert json.loads((tmp_path / "agent_A.json").read_text(encoding="utf-8")) == payload


def test_clear_removes_payload(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CRA_RUNTIME_STATE_DIR", str(tmp_path))
    runtime_state.save("comparison", {"status": "completed"})
    runtime_state.clear("comparison")
    assert runtime_state.load("comparison") is None


def test_disabled_when_zero(monkeypatch) -> None:
    monkeypatch.setenv("CRA_RUNTIME_STATE_DIR", "0")
    runtime_state.save("agent_A", {"status": "completed"})
    assert runtime_state.load("agent_A") is None


def test_corrupt_payload_returns_none(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CRA_RUNTIME_STATE_DIR", str(tmp_path))
    (tmp_path / "agent_A.json").write_text("{not json", encoding="utf-8")
    assert runtime_state.load("agent_A") is None


def test_names_are_sanitised(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CRA_RUNTIME_STATE_DIR", str(tmp_path))
    runtime_state.save("../../evil", {"ok": True})
    assert runtime_state.load("../../evil") == {"ok": True}
    assert not (tmp_path.parent / "evil.json").exists()
