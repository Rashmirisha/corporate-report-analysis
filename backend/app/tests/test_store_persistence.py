"""Active corpus snapshot persistence and SHA-verified restart recovery."""
from app.ingest.pipeline import ingest_pdf_bytes
from app.storage import CorpusStore
from app.tests._fixtures import build_minimal_pdf_two_pages


def test_active_upload_restores_after_store_restart(tmp_path):
    uploads = tmp_path / "uploads"
    snapshot = tmp_path / "runtime" / "corpus.json"
    pdf = build_minimal_pdf_two_pages("Acme Corporation", "FY24 revenue 1200")
    state = ingest_pdf_bytes(pdf, "A", uploads, document_name="annual-report.pdf")

    first_process = CorpusStore(persistent=True, persistence_path=snapshot, uploads_root=uploads)
    first_process.set(state)
    restarted_process = CorpusStore(persistent=True, persistence_path=snapshot, uploads_root=uploads)

    restored = restarted_process.get("A")
    assert restored is not None
    assert restored.source.document_sha256 == state.source.document_sha256
    assert restored.source.company_name == "Acme Corporation"
    assert restored.chunk_count == state.chunk_count


def test_restart_ignores_missing_or_hash_mismatched_pdf(tmp_path):
    uploads = tmp_path / "uploads"
    snapshot = tmp_path / "runtime" / "corpus.json"
    pdf = build_minimal_pdf_two_pages("Globex Inc.", "FY24 revenue 500")
    state = ingest_pdf_bytes(pdf, "B", uploads, document_name="report.pdf")
    CorpusStore(persistent=True, persistence_path=snapshot, uploads_root=uploads).set(state)

    target = uploads / "B" / f"{state.source.document_sha256}.pdf"
    target.write_bytes(b"tampered bytes")
    restarted_process = CorpusStore(persistent=True, persistence_path=snapshot, uploads_root=uploads)
    assert restarted_process.get("B") is None


def test_company_delete_clears_snapshot_but_preserves_pdf(tmp_path):
    uploads = tmp_path / "uploads"
    snapshot = tmp_path / "runtime" / "corpus.json"
    pdf = build_minimal_pdf_two_pages("Acme Corporation", "FY24 revenue 1200")
    state = ingest_pdf_bytes(pdf, "A", uploads, document_name="report.pdf")
    store = CorpusStore(persistent=True, persistence_path=snapshot, uploads_root=uploads)
    store.set(state)

    pdf_path = uploads / "A" / f"{state.source.document_sha256}.pdf"
    store.clear_company("A")
    restarted = CorpusStore(persistent=True, persistence_path=snapshot, uploads_root=uploads)

    assert restarted.get("A") is None
    assert pdf_path.exists()
