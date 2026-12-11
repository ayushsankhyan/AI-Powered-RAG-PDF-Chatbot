import json

import pytest
from fastapi.testclient import TestClient

from docmind.api.main import create_app


@pytest.fixture
def client(settings, pipeline):
    with TestClient(create_app(settings, pipeline)) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["documents"] == 3 and body["llm"] == "fake"


def test_upload_rejects_non_pdf_and_accepts_pdf(client, sample_pdf_bytes):
    bad = client.post("/v1/documents", files=[("files", ("x.pdf", b"hello", "application/pdf"))])
    assert bad.status_code == 415
    ok = client.post(
        "/v1/documents", files=[("files", ("../../evil.pdf", sample_pdf_bytes, "application/pdf"))]
    )
    assert ok.status_code == 200
    assert ok.json()[0]["pages"] == 5


def test_upload_size_limit(settings, pipeline):
    settings.max_upload_mb = 0
    with TestClient(create_app(settings, pipeline)) as c:
        r = c.post("/v1/documents", files=[("files", ("a.pdf", b"%PDF-1.4 x", "application/pdf"))])
    assert r.status_code == 413


def test_chat(client):
    body = client.post("/v1/chat", json={"question": "What is the R7 list price?"}).json()
    assert "38,500" in body["answer"]
    assert body["citations"][0]["page"] == 5


def test_chat_validates_input(client):
    assert client.post("/v1/chat", json={"question": ""}).status_code == 422


def test_chat_stream_emits_sources_tokens_and_done(client):
    with client.stream("POST", "/v1/chat/stream", json={"question": "Who is the CEO?"}) as r:
        raw = "".join(r.iter_text())
    events = [block.split("\n") for block in raw.strip().split("\n\n")]
    names = [e[0].removeprefix("event: ") for e in events]
    assert names[0] == "sources" and names[-1] == "done" and "token" in names
    done = json.loads(events[-1][1].removeprefix("data: "))
    assert done["grounded"] and "Meera Kulkarni" in done["answer"]


def test_agent_endpoint(client):
    body = client.post("/v1/agent/run", json={"task": "What is the R7 payload?"}).json()
    assert body["steps"][0]["tool"] == "search_documents"
    assert body["stopped_reason"] == "final_answer"


def test_clear_documents(client):
    assert client.delete("/v1/documents").status_code == 204
    assert client.get("/v1/documents").json() == []


def test_bearer_token_is_enforced_when_configured(settings, pipeline):
    settings.api_token = "s3cret"
    with TestClient(create_app(settings, pipeline)) as c:
        assert c.get("/v1/documents").status_code == 401
        assert c.get("/v1/documents", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.get("/v1/documents", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert c.get("/health").status_code == 200  # health stays open for Cloud Run probes
