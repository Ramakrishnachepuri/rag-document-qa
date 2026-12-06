import pytest
from fastapi.testclient import TestClient

from ragqa.api import create_app


@pytest.fixture
def client(pipeline):
    return TestClient(create_app(pipeline))


def test_health_on_empty_index(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["chunks"] == 0
    assert body["generator"] == "extractive" and body["vector_store"] == "numpy"


def test_query_before_ingest_returns_409(client):
    assert client.post("/query", json={"question": "anything?"}).status_code == 409


def test_ingest_and_query_end_to_end(client, sample_docs):
    files = [
        ("files", (p.name, p.read_bytes(), "text/markdown"))
        for p in sorted(sample_docs.glob("*.md"))
    ]
    r = client.post("/ingest", files=files)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["chunks_added"] > 0 and body["total_chunks"] == body["chunks_added"]
    assert len(body["files"]) == len(files)

    # Re-ingesting the same files is idempotent.
    again = client.post("/ingest", files=files).json()
    assert again["chunks_added"] == 0 and again["total_chunks"] == body["total_chunks"]

    r = client.post("/query", json={"question": "What caused the checkout outage?", "top_k": 3})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["mode"] == "extractive"
    assert "expired TLS certificate" in out["answer"]
    assert out["citations"] and out["citations"][0]["source"] == "postmortem-cache-outage.md"
    assert len(out["contexts"]) <= 3


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_query_modes(client, mode):
    client.post(
        "/ingest/text", json={"text": "The launch code word is PINEAPPLE-42.", "source": "memo.txt"}
    )
    r = client.post("/query", json={"question": "What is the launch code word?", "mode": mode})
    assert r.status_code == 200
    assert r.json()["contexts"][0]["source"] == "memo.txt"


def test_unsupported_upload_rejected(client):
    r = client.post("/ingest", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))])
    assert r.status_code == 415


def test_query_validation(client):
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={"question": "q", "mode": "nope"}).status_code == 422
    assert client.post("/query", json={"question": "q", "top_k": 100}).status_code == 422
