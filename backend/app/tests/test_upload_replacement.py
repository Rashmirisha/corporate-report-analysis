"""Regression tests for PDF upload/replacement state handling.

Covers:
- A different PDF replacing a company resets that company's agent
  analysis and the comparison, while the other company is untouched.
- Re-uploading the same PDF preserves existing analysis and comparison.
- An invalid PDF upload preserves the previous corpus and analysis.
- Chroma vector cleanup is invoked only when the document actually
  changed.
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.storage import store
from app.agents import reset_state
from app.comparator import reset_comparison
from app.agents.llm_client import StubLLMClient
from app.agents.schemas import AgentAnalysis
from app.tests._fixtures import build_minimal_pdf_two_pages


@pytest.fixture
def client() -> TestClient:
    from app.main import app

    store.reset()
    reset_state("A")
    reset_state("B")
    reset_comparison()
    return TestClient(app)


def _pdf_a1() -> bytes:
    return build_minimal_pdf_two_pages("Acme FY24 revenue 1200.", "Acme FY24 profit 200.")


def _pdf_a2() -> bytes:
    return build_minimal_pdf_two_pages("Walmart FY24 revenue 5000.", "Walmart FY24 profit 700.")


def _pdf_b1() -> bytes:
    return build_minimal_pdf_two_pages("Globex FY24 revenue 900.", "Globex FY24 profit 80.")


def _pdf_b2() -> bytes:
    return build_minimal_pdf_two_pages("Mahindra FY24 revenue 4000.", "Mahindra FY24 profit 600.")


def _upload(client: TestClient, company: str, filename: str, content: bytes):
    return client.post(
        "/api/ingest/upload",
        data={"company": company},
        files={"file": (filename, content, "application/pdf")},
    )


def _analysis_for(company: str, doc: str, sha: str, page_count: int) -> AgentAnalysis:
    return AgentAnalysis.model_validate(
        {
            "company": company,
            "document_name": doc,
            "document_sha256": sha,
            "page_count": page_count,
            "company_overview": {
                "summary": f"{company} operates in widgets.",
                "evidence": [],
            },
            "financial_performance": {
                "summary": "Revenue figures follow the highlights.",
                "key_metrics": [],
                "evidence": [],
            },
            "operational_information": {"summary": "Ops.", "evidence": []},
            "strategic_information": {"summary": "Strategy.", "evidence": []},
            "business_information": {"summary": "Business.", "evidence": []},
            "strengths": [],
            "weaknesses": [],
            "risks": [],
            "important_observations": [],
        }
    )


def _set_completed(company: str, analysis: AgentAnalysis) -> None:
    from app.agents.runner import _mark

    _mark(company, "completed", analysis=analysis)


def _min_comparison_payload() -> dict:
    def side(company: str) -> dict:
        return {"company": company, "summary": "Not available in the provided reports.", "evidence": []}

    def section() -> dict:
        return {
            "a": side("A"),
            "b": side("B"),
            "narrative": "Not available in the provided reports.",
        }

    return {
        "company_a_name": "Acme.pdf",
        "company_b_name": "Globex.pdf",
        "overview_comparison": section(),
        "financial_comparison": {
            "a": [],
            "b": [],
            "narrative": "Not available in the provided reports.",
        },
        "operational_comparison": section(),
        "business_comparison": section(),
        "strategic_comparison": section(),
        "strengths_comparison": section(),
        "weaknesses_comparison": section(),
        "risks_comparison": section(),
        "important_observations_comparison": section(),
    }


def _complete_comparison(a: AgentAnalysis, b: AgentAnalysis) -> None:
    from app.comparator import run_comparison

    stub = StubLLMClient()
    stub.expect(response=json.dumps(_min_comparison_payload()))
    run_comparison(a, b, client=stub)


def _ingest_pair(client: TestClient) -> tuple[dict, dict]:
    r_a = _upload(client, "A", "Acme.pdf", _pdf_a1())
    assert r_a.status_code == 200, r_a.text
    r_b = _upload(client, "B", "Globex.pdf", _pdf_b1())
    assert r_b.status_code == 200, r_b.text
    a = client.get("/api/corpus/A").json()
    b = client.get("/api/corpus/B").json()
    assert a is not None and b is not None
    return a, b


def _populate_completed_states(client: TestClient) -> tuple[AgentAnalysis, AgentAnalysis]:
    """Upload both PDFs, then mark both agents completed and run the
    comparator once, so the comparison registry holds a completed run."""
    a, b = _ingest_pair(client)
    a_analysis = _analysis_for(
        "A",
        a["source"]["document_name"],
        a["source"]["document_sha256"],
        a["source"]["page_count"],
    )
    b_analysis = _analysis_for(
        "B",
        b["source"]["document_name"],
        b["source"]["document_sha256"],
        b["source"]["page_count"],
    )
    _set_completed("A", a_analysis)
    _set_completed("B", b_analysis)
    _complete_comparison(a_analysis, b_analysis)
    return a_analysis, b_analysis


def test_different_pdf_replacement_resets_agent_and_comparison(client) -> None:
    a_analysis, b_analysis = _populate_completed_states(client)

    # Sanity: both agents completed and the comparison has an analysis.
    status = client.get("/api/agents/status").json()
    assert status["A"]["status"] == "completed"
    assert status["B"]["status"] == "completed"
    comp = client.get("/api/comparison").json()
    assert comp["status"] == "completed"
    assert comp["analysis"] is not None

    # Replace Company A with a different PDF.
    r = _upload(client, "A", "Walmart.pdf", _pdf_a2())
    assert r.status_code == 200, r.text

    # A's corpus now reflects the new document.
    a_after = client.get("/api/corpus/A").json()
    assert a_after["source"]["document_name"] == "Walmart.pdf"
    assert a_after["source"]["document_sha256"] != a_analysis.document_sha256

    # B is untouched.
    b_after = client.get("/api/corpus/B").json()
    assert b_after["source"]["document_name"] == "Globex.pdf"
    assert b_after["source"]["document_sha256"] == b_analysis.document_sha256

    # A's agent state was reset to idle with no analysis.
    status = client.get("/api/agents/status").json()
    assert status["A"]["status"] == "idle"
    assert status["A"]["analysis"] is None
    assert client.get("/api/agents/A/analysis").status_code == 404

    # B was untouched: still completed with its analysis.
    assert status["B"]["status"] == "completed"
    assert status["B"]["analysis"] is not None
    rb = client.get("/api/agents/B/analysis")
    assert rb.status_code == 200

    # The comparison was reset.
    comp = client.get("/api/comparison").json()
    assert comp["status"] == "idle"
    assert comp["analysis"] is None


def test_same_pdf_reupload_preserves_agent_and_comparison(client) -> None:
    _populate_completed_states(client)

    # Re-upload the exact same PDF for Company A.
    r = _upload(client, "A", "Acme.pdf", _pdf_a1())
    assert r.status_code == 200, r.text

    status = client.get("/api/agents/status").json()
    assert status["A"]["status"] == "completed"
    assert status["A"]["analysis"] is not None

    comp = client.get("/api/comparison").json()
    assert comp["status"] == "completed"
    assert comp["analysis"] is not None


def test_invalid_pdf_upload_preserves_previous_state(client) -> None:
    _populate_completed_states(client)

    r = _upload(client, "A", "bad.pdf", b"this is not a pdf")
    assert r.status_code == 400, r.text

    # Corpus unchanged.
    a = client.get("/api/corpus/A").json()
    assert a["source"]["document_name"] == "Acme.pdf"

    # Agent A still completed with its analysis.
    status = client.get("/api/agents/status").json()
    assert status["A"]["status"] == "completed"
    assert status["A"]["analysis"] is not None

    # Comparison still completed.
    comp = client.get("/api/comparison").json()
    assert comp["status"] == "completed"
    assert comp["analysis"] is not None


def test_replace_b_resets_only_b(client) -> None:
    a_analysis, b_analysis = _populate_completed_states(client)

    # Replace Company B with a different PDF.
    r = _upload(client, "B", "Mahindra.pdf", _pdf_b2())
    assert r.status_code == 200, r.text

    # B updated.
    b_after = client.get("/api/corpus/B").json()
    assert b_after["source"]["document_name"] == "Mahindra.pdf"
    assert b_after["source"]["document_sha256"] != b_analysis.document_sha256

    # A untouched.
    a_after = client.get("/api/corpus/A").json()
    assert a_after["source"]["document_sha256"] == a_analysis.document_sha256

    # B's agent reset.
    status = client.get("/api/agents/status").json()
    assert status["B"]["status"] == "idle"
    assert status["B"]["analysis"] is None
    assert client.get("/api/agents/B/analysis").status_code == 404

    # A still completed.
    assert status["A"]["status"] == "completed"

    # Comparison reset.
    comp = client.get("/api/comparison").json()
    assert comp["status"] == "idle"
    assert comp["analysis"] is None


def test_clear_company_vectors_called_only_on_replacement(client, monkeypatch) -> None:
    calls: list[str] = []
    from app.main import _clear_company_vectors as real_clear

    def tracked_clear(company: str) -> None:
        calls.append(company)
        real_clear(company)

    monkeypatch.setattr("app.main._clear_company_vectors", tracked_clear)

    r = _upload(client, "A", "Acme.pdf", _pdf_a1())
    assert r.status_code == 200, r.text
    assert calls == []

    r = _upload(client, "A", "Walmart.pdf", _pdf_a2())
    assert r.status_code == 200, r.text
    assert calls == ["A"]

    # Re-uploading the same PDF must not trigger another cleanup.
    r = _upload(client, "A", "Walmart.pdf", _pdf_a2())
    assert r.status_code == 200, r.text
    assert calls == ["A"]


def test_upload_response_reports_verified_index_and_company_name(client) -> None:
    response = _upload(client, "A", "Northstar.pdf", build_minimal_pdf_two_pages(
        "Northstar Corporation", "Revenue was 900 million dollars."
    ))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["company_name"] == "Northstar Corporation"
    assert body["indexing_status"] == "indexed"
    assert body["indexing_message"] is None


def test_replacement_cleanup_failure_is_not_reported_as_success(client, monkeypatch) -> None:
    first = _upload(client, "A", "Acme.pdf", _pdf_a1())
    assert first.status_code == 200

    def fail_clear(company):
        raise RuntimeError("simulated Chroma deletion failure")

    monkeypatch.setattr("app.main._clear_company_vectors", fail_clear)
    replacement = _upload(client, "A", "Walmart.pdf", _pdf_a2())
    assert replacement.status_code == 503
    assert "could not inspect/clear ChromaDB" in replacement.json()["detail"]
    assert client.get("/api/corpus/A").json()["source"]["document_name"] == "Acme.pdf"
