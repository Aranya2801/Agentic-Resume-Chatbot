import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from src.api.main import app
    return TestClient(app)


def test_health(client):
    d = client.get("/health").json()
    assert d["status"] == "ok" and d["chunks"] > 5


def test_chat_and_session(client):
    r1 = client.post("/chat", json={"message": "What is Bangla-NER?"}).json()
    sid = r1["session_id"]
    r2 = client.post("/chat", json={"message": "what tech did it use?", "session_id": sid}).json()
    assert r2["session_id"] == sid and "spaCy" in r2["answer"]
    assert client.delete(f"/chat/{sid}").json() == {"ok": True}
    assert client.delete(f"/chat/{sid}").status_code == 404


def test_chat_validation(client):
    assert client.post("/chat", json={"message": ""}).status_code == 422


def test_stream(client):
    with client.stream("POST", "/chat/stream", json={"message": "Where did you study?"}) as resp:
        body = "".join(resp.iter_text())
    events = [b for b in body.split("\n\n") if b.strip()]
    assert events[0].startswith("event: session")
    last = events[-1]
    assert last.startswith("event: result")
    assert "Jadavpur" in json.loads(last.split("data: ", 1)[1])["answer"]


def test_match(client):
    d = client.post("/match", json={"job_description": "Requirements: Python, PyTorch, Rust"}).json()
    assert "rust" in d["missing"] and "python" in d["matched"]


def test_chunks(client):
    assert any(c["section"] == "education" for c in client.get("/resume/chunks").json())


def test_session_store_eviction():
    from src.api.main import SessionStore
    s = SessionStore(max_sessions=2, max_turns=1)
    for sid in "abc":
        s.add(sid, "q", "a")
    assert list(s.data) == ["b", "c"]
    s.add("c", "q2", "a2")
    assert s.get("c") == [("user", "q2"), ("assistant", "a2")]
