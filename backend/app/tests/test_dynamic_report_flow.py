"""Integration regression for new identities, Chroma isolation and restart state."""
from __future__ import annotations

import json
import os

from fastapi.testclient import TestClient

from app.agents.llm_client import StubLLMClient
from app.agents import reset_state
from app.comparator import reset_comparison
from app.storage import CorpusStore, store
from app.tests._fixtures import build_minimal_pdf_two_pages
from app.tests.test_agents_api import _stub_response
from app.tests.test_comparator_api import _stub_comparator_payload


def test_new_company_pair_chroma_comparison_replacement_and_restart(monkeypatch):
    from app.main import UPLOADS_ROOT, app
    from app.retrieval.chroma_retriever import ChromaRetriever, FakeEmbedder

    store.reset()
    reset_state("A")
    reset_state("B")
    reset_comparison()
    client = TestClient(app)

    pdf_a = build_minimal_pdf_two_pages(
        "Juniper Labs Inc.", "Juniper Labs revenue reached 1200 million INR."
    )
    pdf_b = build_minimal_pdf_two_pages(
        "Orchid Robotics Ltd.", "Orchid Robotics revenue reached 900 million INR."
    )
    upload_a = client.post("/api/ingest/upload", data={"company": "A"}, files={"file": ("juniper-report.pdf", pdf_a, "application/pdf")})
    upload_b = client.post("/api/ingest/upload", data={"company": "B"}, files={"file": ("orchid-report.pdf", pdf_b, "application/pdf")})
    assert upload_a.status_code == upload_b.status_code == 200
    a, b = upload_a.json(), upload_b.json()
    # Company labels are normalized without terminal punctuation.
    assert a["company_name"] == "Juniper Labs Inc"
    assert b["company_name"] == "Orchid Robotics Ltd"
    assert a["indexing_status"] == b["indexing_status"] == "indexed"

    chroma = ChromaRetriever(os.environ["CRA_CHROMA_DIR"], embedder=FakeEmbedder())
    verify_a = chroma.verify_collection("A", expected_count=a["chunk_count"], expected_sha=a["document_sha256"])
    verify_b = chroma.verify_collection("B", expected_count=b["chunk_count"], expected_sha=b["document_sha256"])
    assert verify_a["problems"] == verify_b["problems"] == []
    hit_a = chroma.search("A", "Juniper Labs revenue")
    hit_b = chroma.search("B", "Orchid Robotics revenue")
    assert hit_a and all(hit["company"] == "A" and hit["page"] in (1, 2) for hit in hit_a)
    assert hit_b and all(hit["company"] == "B" and hit["page"] in (1, 2) for hit in hit_b)
    assert all(hit["company"] == "A" for hit in chroma.search("A", "Orchid Robotics"))

    def agent_client(*, force_stub=False):
        stub = StubLLMClient()
        stub.expect(system_contains="Agent A", user_contains=a["document_name"], response=json.dumps(_stub_response("A", a["document_name"], a["document_sha256"], a["page_count"])))
        stub.expect(system_contains="Agent B", user_contains=b["document_name"], response=json.dumps(_stub_response("B", b["document_name"], b["document_sha256"], b["page_count"])))
        return stub

    def comparator_client(*, force_stub=False):
        stub = StubLLMClient()
        stub.expect(system_contains="COMPARATIVE ANALYSIS", user_contains=a["document_name"], response=json.dumps(_stub_comparator_payload(
            a_name=a["document_name"], a_sha=a["document_sha256"],
            b_name=b["document_name"], b_sha=b["document_sha256"],
        )))
        return stub

    monkeypatch.setattr("app.agents.runner.make_default_client", agent_client)
    monkeypatch.setattr("app.comparator.runner.make_default_client", comparator_client)
    run = client.post("/api/agents/run", params={"target": "both"})
    assert run.status_code == 200
    comparison = client.get("/api/comparison").json()
    assert comparison["status"] == "completed"
    assert comparison["analysis"]["company_a_name"] == "Juniper Labs Inc"
    assert comparison["analysis"]["company_b_name"] == "Orchid Robotics Ltd"

    replaced_pdf = build_minimal_pdf_two_pages("Juniper Next plc", "New report revenue was 1500 million INR.")
    replaced = client.post("/api/ingest/upload", data={"company": "A"}, files={"file": ("juniper-next.pdf", replaced_pdf, "application/pdf")})
    assert replaced.status_code == 200
    new_a = replaced.json()
    assert new_a["document_changed"] is True
    assert client.get("/api/agents/A/analysis").status_code == 404
    assert client.get("/api/agents/B/analysis").status_code == 200
    assert client.get("/api/comparison").json()["status"] == "idle"
    verify_replacement = chroma.verify_collection("A", expected_count=new_a["chunk_count"], expected_sha=new_a["document_sha256"])
    assert verify_replacement["problems"] == []

    restarted = CorpusStore(
        persistent=True,
        persistence_path=store._state_path,
        uploads_root=UPLOADS_ROOT,
    )
    assert restarted.get("A").source.document_sha256 == new_a["document_sha256"]
    assert restarted.get("B").source.document_sha256 == b["document_sha256"]
