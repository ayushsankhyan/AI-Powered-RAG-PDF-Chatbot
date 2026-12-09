from fastapi.testclient import TestClient

from api import main
from utils.pdf_loader import Document, PDFValidationError


client = TestClient(main.app)


def test_health_endpoints():
    assert client.get("/health/live").json() == {"status": "ok"}
    readiness = client.get("/health/ready").json()
    assert readiness["status"] == "ok"
    assert readiness["generation_mode"] in {"gemini", "local"}


def test_upload_chat_citations_and_session_reset(monkeypatch):
    def fake_load_pdf(_content, filename):
        if filename == "water.pdf":
            return [Document("The reported water pH value was 7.1.", {"source": filename, "page": 2})]
        return [Document("The building used 1200 kWh of electricity.", {"source": filename, "page": 1})]

    monkeypatch.setattr(main, "load_pdf", fake_load_pdf)
    uploaded = client.post(
        "/api/sessions",
        files=[
            ("files", ("water.pdf", b"%PDF-water", "application/pdf")),
            ("files", ("energy.pdf", b"%PDF-energy", "application/pdf")),
        ],
    )
    assert uploaded.status_code == 201
    body = uploaded.json()
    assert body["indexed_pages"] == 2
    session_id = body["session_id"]

    result = client.post(
        f"/api/sessions/{session_id}/chat",
        json={"question": "What was the water pH value?"},
    )
    assert result.status_code == 200
    assert "7.1" in result.json()["answer"]
    assert result.json()["citations"][0]["filename"] == "water.pdf"
    assert result.json()["citations"][0]["page"] == 2
    assert "7.1" in result.json()["citations"][0]["excerpt"]

    unsupported = client.post(
        f"/api/sessions/{session_id}/chat",
        json={"question": "What is the launch code?"},
    )
    assert unsupported.status_code == 200
    assert "couldn't find enough evidence" in unsupported.json()["answer"]
    assert unsupported.json()["citations"] == []

    assert client.delete(f"/api/sessions/{session_id}").status_code == 204
    assert client.post(
        f"/api/sessions/{session_id}/chat",
        json={"question": "Tell me the pH value"},
    ).status_code == 404


def test_scanned_file_feedback_is_returned_to_client(monkeypatch):
    def scanned(_content, filename):
        raise PDFValidationError(f"{filename}: no selectable text was found. Scanned PDFs need OCR before upload.")

    monkeypatch.setattr(main, "load_pdf", scanned)
    response = client.post(
        "/api/sessions",
        files=[("files", ("scan.pdf", b"%PDF-scan", "application/pdf"))],
    )
    assert response.status_code == 422
    assert response.json()["detail"]["files"][0]["status"] == "rejected"
    assert "need OCR" in response.json()["detail"]["files"][0]["message"]
