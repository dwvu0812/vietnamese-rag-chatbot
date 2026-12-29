"""Rate-limit tests: honest Retry-After and bounded limiter state.

The limiter used to answer every 429 with a flat ``Retry-After: 60`` and
kept one ``_rate_hits`` entry per IP ever seen. These tests pin the real
seconds-until-the-window-opens math (with an injected clock), stale-IP
pruning, per-IP isolation, and the end-to-end 429 (health stays unlimited).
"""

import pytest
from fastapi.testclient import TestClient

import main
from main import app


@pytest.fixture(autouse=True)
def clean_limiter(monkeypatch):
    main._rate_hits.clear()
    monkeypatch.setattr(main.settings, "rate_limit_per_minute", 3)
    yield
    main._rate_hits.clear()


def test_allows_up_to_limit_then_blocks():
    assert main._check_rate_limit("1.1.1.1", now=100.0) is None
    assert main._check_rate_limit("1.1.1.1", now=101.0) is None
    assert main._check_rate_limit("1.1.1.1", now=102.0) is None
    assert main._check_rate_limit("1.1.1.1", now=103.0) is not None


def test_retry_after_is_seconds_until_oldest_hit_expires():
    for t in (100.0, 110.0, 120.0):
        assert main._check_rate_limit("1.1.1.1", now=t) is None
    # Oldest hit (100) leaves the 60s window at 160; at 150.2 the real
    # wait is 9.8s -> ceil 10, not a flat 60.
    assert main._check_rate_limit("1.1.1.1", now=150.2) == 10
    # Just before expiry the wait floors at 1, never 0.
    assert main._check_rate_limit("1.1.1.1", now=159.9) == 1


def test_window_slides_and_stale_ips_are_pruned():
    for t in (100.0, 101.0, 102.0):
        main._check_rate_limit("1.1.1.1", now=t)
    main._check_rate_limit("2.2.2.2", now=100.0)
    # At 163 every 1.1.1.1 hit is outside the window: allowed again, and
    # 2.2.2.2 (idle since 100) is pruned instead of lingering forever.
    assert main._check_rate_limit("1.1.1.1", now=163.0) is None
    assert "2.2.2.2" not in main._rate_hits
    assert main._rate_hits["1.1.1.1"] == [163.0]


def test_limit_is_per_ip():
    for t in (100.0, 101.0, 102.0):
        main._check_rate_limit("1.1.1.1", now=t)
    assert main._check_rate_limit("1.1.1.1", now=103.0) is not None
    assert main._check_rate_limit("2.2.2.2", now=103.0) is None


class _FakeProvider:
    name = "fake:test"

    def generate(self, system_prompt: str, question: str) -> str:
        return f"Tra loi gia cho: {question}"


class _FakeRetriever:
    def available(self) -> bool:
        return False

    def retrieve(self, question: str):
        return []


def test_chat_429_carries_retry_after_and_health_is_unlimited():
    app.dependency_overrides[main.get_llm_provider] = lambda: _FakeProvider()
    app.dependency_overrides[main.get_retriever] = lambda: _FakeRetriever()
    try:
        client = TestClient(app)
        for _ in range(3):
            resp = client.post("/chat", json={"question": "RAG là gì?"})
            assert resp.status_code == 200
        resp = client.post("/chat", json={"question": "RAG là gì?"})
        assert resp.status_code == 429
        retry_after = int(resp.headers["Retry-After"])
        assert 1 <= retry_after <= 60
        assert f"{retry_after} seconds" in resp.json()["detail"]
        # The limiter guards chat only; health checks never 429.
        for _ in range(5):
            assert client.get("/health").status_code == 200
    finally:
        app.dependency_overrides.clear()


def _chat_client():
    app.dependency_overrides[main.get_llm_provider] = lambda: _FakeProvider()
    app.dependency_overrides[main.get_retriever] = lambda: _FakeRetriever()
    return TestClient(app)


def test_forwarded_for_ignored_by_default(monkeypatch):
    # Directly exposed, X-Forwarded-For is client-supplied text:
    # varying it must not mint a fresh bucket per request.
    monkeypatch.setattr(main.settings, "trust_proxy_headers", False)
    try:
        client = _chat_client()
        for i in range(3):
            resp = client.post(
                "/chat",
                json={"question": "RAG là gì?"},
                headers={"X-Forwarded-For": f"10.0.0.{i}"},
            )
            assert resp.status_code == 200
        resp = client.post(
            "/chat",
            json={"question": "RAG là gì?"},
            headers={"X-Forwarded-For": "10.0.0.99"},
        )
        assert resp.status_code == 429
    finally:
        app.dependency_overrides.clear()


def test_trusted_proxy_buckets_by_rightmost_forwarded_ip(monkeypatch):
    # Behind one proxy hop the TCP peer is the proxy, so without
    # this every user shared one bucket. The rightmost entry is the
    # address the proxy saw; a spoofed prefix left of it is ignored.
    monkeypatch.setattr(main.settings, "trust_proxy_headers", True)
    try:
        client = _chat_client()
        for i in range(3):
            resp = client.post(
                "/chat",
                json={"question": "RAG là gì?"},
                headers={"X-Forwarded-For": f"10.0.0.{i}, 203.0.113.7"},
            )
            assert resp.status_code == 200
        # Same real client, new spoofed prefix: still limited.
        resp = client.post(
            "/chat",
            json={"question": "RAG là gì?"},
            headers={"X-Forwarded-For": "10.9.9.9, 203.0.113.7"},
        )
        assert resp.status_code == 429
        # A different real client behind the same proxy is not.
        resp = client.post(
            "/chat",
            json={"question": "RAG là gì?"},
            headers={"X-Forwarded-For": "203.0.113.8"},
        )
        assert resp.status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_trusted_proxy_malformed_forwarded_falls_back_to_peer(monkeypatch):
    # Garbage in the header must not become its own bucket (that
    # would be a fresh allowance per distinct garbage string).
    monkeypatch.setattr(main.settings, "trust_proxy_headers", True)
    try:
        client = _chat_client()
        for i in range(3):
            resp = client.post(
                "/chat",
                json={"question": "RAG là gì?"},
                headers={"X-Forwarded-For": f"not-an-ip-{i}"},
            )
            assert resp.status_code == 200
        resp = client.post(
            "/chat",
            json={"question": "RAG là gì?"},
            headers={"X-Forwarded-For": "still-not-an-ip"},
        )
        assert resp.status_code == 429
    finally:
        app.dependency_overrides.clear()


def test_cors_preflight_does_not_consume_or_hit_the_limit():
    # The limiter wraps the CORS middleware, so preflights used to
    # count as hits: every browser chat cost two of the allowance,
    # and once limited, the preflight itself got a CORS-less 429
    # that browsers surface as a CORS error, hiding Retry-After.
    preflight = {
        "Origin": "http://localhost:3000",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    }
    try:
        client = _chat_client()
        for _ in range(5):
            resp = client.options("/chat", headers=preflight)
            assert resp.status_code == 200
        # Full allowance still available for real chats.
        for _ in range(3):
            resp = client.post("/chat", json={"question": "RAG là gì?"})
            assert resp.status_code == 200
        assert (
            client.post("/chat", json={"question": "RAG là gì?"}).status_code
            == 429
        )
        # Limited, but the preflight still passes with CORS headers,
        # so the browser lets the POST through to see the real 429.
        resp = client.options("/chat", headers=preflight)
        assert resp.status_code == 200
        assert resp.headers["access-control-allow-origin"] == (
            "http://localhost:3000"
        )
    finally:
        app.dependency_overrides.clear()


def test_non_post_chat_requests_do_not_consume_the_limit():
    # A GET on /chat is a 405 that never reaches the LLM; it must
    # not burn the allowance real questions need.
    try:
        client = _chat_client()
        for _ in range(5):
            assert client.get("/chat").status_code == 405
        for _ in range(3):
            resp = client.post("/chat", json={"question": "RAG là gì?"})
            assert resp.status_code == 200
    finally:
        app.dependency_overrides.clear()
