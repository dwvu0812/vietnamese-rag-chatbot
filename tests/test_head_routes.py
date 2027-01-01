"""HEAD on the read routes.

Current FastAPI/Starlette no longer auto-adds HEAD to @app.get routes,
so an uptime probe using HEAD got 405 on a healthy instance. /health
and /ready now declare GET+HEAD explicitly; HEAD must mirror GET's
status and headers with an empty body.
"""

from fastapi.testclient import TestClient

import main
from main import RetrievedChunk, app


class FakeProvider:
    name = "fake:test"

    def generate(self, system_prompt: str, question: str) -> str:
        return f"Tra loi gia cho: {question}"


class FakeRetriever:
    def __init__(self, chunks=None):
        self._chunks = chunks or []

    def available(self) -> bool:
        return bool(self._chunks)

    def retrieve(self, question: str):
        return self._chunks


def make_client(chunks=None):
    app.dependency_overrides[main.get_llm_provider] = lambda: FakeProvider()
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever(chunks)
    return TestClient(app)


def test_head_health_ok_empty_body():
    resp = make_client().head("/health")
    assert resp.status_code == 200
    assert resp.content == b""
    assert "X-Request-ID" in resp.headers


def test_head_ready_ok_empty_body():
    client = make_client(chunks=[RetrievedChunk("docs/a.md", 0, "hello")])
    resp = client.head("/ready")
    assert resp.status_code == 200
    assert resp.content == b""


def test_head_ready_degraded_still_200(monkeypatch):
    # Degraded is surfaced in the GET body, not the status code, so a
    # HEAD probe sees the same 200 a GET would -- never a 405.
    monkeypatch.setattr(main.settings, "openai_api_key", None)
    monkeypatch.setattr(main.settings, "gemini_api_key", None)
    resp = make_client().head("/ready")
    assert resp.status_code == 200
    assert resp.content == b""
