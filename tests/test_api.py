"""Tests for the RAG chatbot API.

Run:  pytest -q
No API key and no Chroma database are needed: the LLM provider and
the retriever are replaced with fakes via FastAPI dependency overrides.
"""

import uuid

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


def test_health_ok():
    client = make_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert "X-Request-ID" in resp.headers


def test_ready_reports_retrieval():
    client = make_client(chunks=[RetrievedChunk("docs/a.md", 0, "hello")])
    resp = client.get("/ready")
    assert resp.status_code == 200
    assert resp.json()["retrieval_available"] is True


def test_ready_ok_only_with_llm_and_retrieval(monkeypatch):
    monkeypatch.setattr(main.settings, "openai_api_key", "test-key")
    monkeypatch.setattr(main.settings, "gemini_api_key", None)
    client = make_client(chunks=[RetrievedChunk("docs/a.md", 0, "hello")])
    body = client.get("/ready").json()
    assert body["status"] == "ok"
    assert body["retrieval_available"] is True


def test_ready_degraded_when_retrieval_empty_despite_llm(monkeypatch):
    # An empty/broken store leaves /chat answering ungrounded, so a
    # configured key alone must not report ready.
    monkeypatch.setattr(main.settings, "openai_api_key", "test-key")
    monkeypatch.setattr(main.settings, "gemini_api_key", None)
    client = make_client()
    resp = client.get("/ready")
    assert resp.status_code == 200  # degraded is surfaced, not fatal
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["retrieval_available"] is False


def test_ready_degraded_without_llm_despite_retrieval(monkeypatch):
    monkeypatch.setattr(main.settings, "openai_api_key", None)
    monkeypatch.setattr(main.settings, "gemini_api_key", None)
    client = make_client(chunks=[RetrievedChunk("docs/a.md", 0, "hello")])
    body = client.get("/ready").json()
    assert body["status"] == "degraded"
    assert body["retrieval_available"] is True


def test_chat_empty_question_rejected():
    client = make_client()
    assert client.post("/chat", json={"question": ""}).status_code == 422
    assert client.post("/chat", json={"question": "   "}).status_code == 422
    assert client.post("/chat", json={}).status_code == 422


def test_chat_without_retrieval_returns_empty_citations():
    client = make_client()
    resp = client.post("/chat", json={"question": "RAG là gì?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["citations"] == []
    assert body["retrieved"] is False
    assert body["refused"] is False
    assert "RAG là gì?" in body["answer"]


def test_chat_with_retrieval_returns_real_citations():
    chunks = [RetrievedChunk("docs/gioi-thieu.md", 0, "RAG la Retrieval")]
    client = make_client(chunks=chunks)
    resp = client.post("/chat", json={"question": "RAG là gì?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["retrieved"] is True
    assert len(body["citations"]) == 1
    assert body["citations"][0]["source"] == "docs/gioi-thieu.md"
    assert body["citations"][0]["chunk"] == 0
    assert body["refused"] is False


class RefusingProvider:
    name = "fake:refusing"

    def generate(self, system_prompt: str, question: str) -> str:
        # The short form the live model produced in the 27 Nov eval.
        return "Không biết."


def test_chat_grounded_refusal_is_structured():
    # Chunks were retrieved but do not cover the question: the client
    # must see refused=true and no citations, without parsing text.
    chunks = [RetrievedChunk("docs/gioi-thieu.md", 0, "RAG la Retrieval")]
    app.dependency_overrides[main.get_llm_provider] = lambda: RefusingProvider()
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever(chunks)
    resp = TestClient(app).post(
        "/chat", json={"question": "Thủ đô của Pháp là gì?"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is True
    assert body["retrieved"] is True
    assert body["citations"] == []
    assert body["answer"] == main.UNKNOWN_ANSWER


def test_chat_invalid_body_without_key_returns_500():
    # FastAPI solves dependencies before validating the body, so with no
    # LLM key configured an invalid body still gets the 500 "no key" error
    # instead of 422. With a key set (the real case) it is 422 — see the
    # live-server check. This test pins the no-key behaviour.
    app.dependency_overrides.pop(main.get_llm_provider, None)
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever()
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post("/chat", json={"question": "   "})
    assert resp.status_code == 500


def test_chat_without_api_key_returns_500():
    # No provider override: the real dependency raises 500 when no key
    # is configured. (In CI there is no .env, so this is the real path.)
    app.dependency_overrides.pop(main.get_llm_provider, None)
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever()
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post("/chat", json={"question": "hello"})
    assert resp.status_code == 500


def test_chat_retrieval_end_to_end_with_chroma(tmp_path, monkeypatch):
    """Real Chroma retrieval path, with embeddings faked (no API key)."""
    import chromadb

    from main import ChromaRetriever, Settings

    monkeypatch.setattr(main, "embed_text", lambda text: [1.0, 0.0, 0.0])
    client = chromadb.PersistentClient(path=str(tmp_path))
    collection = client.get_or_create_collection("docs")
    collection.add(
        ids=["docs/gioi-thieu.md-0"],
        documents=["RAG la Retrieval-Augmented Generation"],
        metadatas=[{"source": "docs/gioi-thieu.md", "chunk_index": 0}],
        embeddings=[[1.0, 0.0, 0.0]],
    )
    retriever = ChromaRetriever(Settings(chroma_path=str(tmp_path)))
    app.dependency_overrides[main.get_llm_provider] = lambda: FakeProvider()
    app.dependency_overrides[main.get_retriever] = lambda: retriever
    resp = TestClient(app).post("/chat", json={"question": "RAG là gì?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["retrieved"] is True
    assert body["citations"][0]["source"] == "docs/gioi-thieu.md"


def test_ingest_chunking_needs_no_api_key():
    from ingest import chunk_documents

    chunks = chunk_documents([("docs/a.md", "x" * 1200)])
    assert len(chunks) > 1
    assert all(len(text) <= 500 for _, _, text in chunks)
    assert chunks[0][0] == "docs/a.md"


# --- SSE streaming (/chat/stream) -----------------------------------------

import json as _json


def _parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(
            line.split(": ", 1) for line in block.splitlines() if ": " in line
        )
        events.append((lines["event"], _json.loads(lines["data"])))
    return events


class StreamingProvider:
    name = "fake:streaming"

    def generate(self, system_prompt: str, question: str) -> str:
        return "RAG la Retrieval-Augmented Generation."

    def generate_stream(self, system_prompt: str, question: str):
        yield from ["RAG ", "la ", "Retrieval-Augmented ", "Generation."]


def test_chat_stream_tokens_then_done_with_citations():
    chunks = [RetrievedChunk("docs/gioi-thieu.md", 0, "RAG la Retrieval")]
    app.dependency_overrides[main.get_llm_provider] = lambda: StreamingProvider()
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever(chunks)
    resp = TestClient(app).post("/chat/stream", json={"question": "RAG là gì?"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(resp.text)
    tokens = [d["text"] for name, d in events if name == "token"]
    assert "".join(tokens) == "RAG la Retrieval-Augmented Generation."
    name, done = events[-1]
    assert name == "done"
    assert done["answer"] == "RAG la Retrieval-Augmented Generation."
    assert done["refused"] is False
    assert done["citations"][0]["source"] == "docs/gioi-thieu.md"
    assert done["ttft_ms"] is not None and done["ttft_ms"] >= 0
    assert done["stream_chunks"] == len(tokens)


class StreamingRefusingProvider:
    name = "fake:streaming-refusing"

    def generate(self, system_prompt: str, question: str) -> str:
        return "Không biết."

    def generate_stream(self, system_prompt: str, question: str):
        yield from ["Không ", "biết."]


def test_chat_stream_refusal_never_streams_tokens():
    # The sentinel is held while it could still become a refusal, so
    # the client never sees refusal text as tokens then a retraction.
    chunks = [RetrievedChunk("docs/gioi-thieu.md", 0, "RAG la Retrieval")]
    app.dependency_overrides[main.get_llm_provider] = (
        lambda: StreamingRefusingProvider()
    )
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever(chunks)
    resp = TestClient(app).post(
        "/chat/stream", json={"question": "Thủ đô của Pháp là gì?"}
    )
    events = _parse_sse(resp.text)
    assert [name for name, _ in events] == ["done"]
    done = events[0][1]
    assert done["refused"] is True
    assert done["citations"] == []
    assert done["answer"] == main.UNKNOWN_ANSWER
    assert done["ttft_ms"] is None
    assert done["stream_chunks"] == 0


def test_chat_stream_generate_only_provider_falls_back_to_word_chunks():
    # FakeProvider has no generate_stream: same SSE contract, word chunks.
    client = make_client()
    resp = client.post("/chat/stream", json={"question": "RAG là gì?"})
    events = _parse_sse(resp.text)
    tokens = [d["text"] for name, d in events if name == "token"]
    assert len(tokens) > 1
    assert "".join(tokens).strip() == "Tra loi gia cho: RAG là gì?"
    assert events[-1][0] == "done"
    assert events[-1][1]["retrieved"] is False


class ExplodingStreamProvider:
    name = "fake:exploding"

    def generate(self, system_prompt: str, question: str) -> str:
        return "never"

    def generate_stream(self, system_prompt: str, question: str):
        yield "Một phần "
        raise main.HTTPException(status_code=502, detail="LLM provider error: boom")


def test_chat_stream_mid_stream_failure_is_error_event():
    app.dependency_overrides[main.get_llm_provider] = (
        lambda: ExplodingStreamProvider()
    )
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever()
    resp = TestClient(app).post("/chat/stream", json={"question": "RAG là gì?"})
    assert resp.status_code == 200  # headers already sent
    events = _parse_sse(resp.text)
    assert events[0] == ("token", {"text": "Một phần "})
    assert events[-1][0] == "error"
    assert events[-1][1]["status"] == 502


def test_chat_stream_shares_rate_limit_with_chat(monkeypatch):
    monkeypatch.setattr(main.settings, "rate_limit_per_minute", 1)
    main._rate_hits.clear()
    client = make_client()
    assert client.post("/chat", json={"question": "RAG là gì?"}).status_code == 200
    resp = client.post("/chat/stream", json={"question": "RAG là gì?"})
    assert resp.status_code == 429
    main._rate_hits.clear()


# --- Multi-turn history ----------------------------------------------------

class CapturingProvider:
    name = "fake:capturing"

    def __init__(self):
        self.system_prompt = ""

    def generate(self, system_prompt: str, question: str) -> str:
        self.system_prompt = system_prompt
        return "Cau tra loi tiep theo."


class CapturingRetriever(FakeRetriever):
    def __init__(self, chunks=None):
        super().__init__(chunks)
        self.query = ""

    def retrieve(self, question: str):
        self.query = question
        return self._chunks


HISTORY = [
    {"role": "user", "content": "RAG là gì?"},
    {"role": "assistant", "content": "RAG là Retrieval-Augmented Generation."},
]


def test_chat_history_reaches_prompt_and_is_reported():
    provider = CapturingProvider()
    chunks = [RetrievedChunk("docs/gioi-thieu.md", 0, "RAG la Retrieval")]
    app.dependency_overrides[main.get_llm_provider] = lambda: provider
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever(chunks)
    resp = TestClient(app).post(
        "/chat", json={"question": "Nó có mấy bước?", "history": HISTORY}
    )
    assert resp.status_code == 200
    assert resp.json()["history_turns"] == 2
    assert "user: RAG là gì?" in provider.system_prompt
    # History is context, never a source: grounding rule stays first.
    assert "khong phai tai lieu" in provider.system_prompt


def test_chat_followup_retrieval_uses_prior_user_turns_only():
    retriever = CapturingRetriever()
    app.dependency_overrides[main.get_llm_provider] = lambda: FakeProvider()
    app.dependency_overrides[main.get_retriever] = lambda: retriever
    resp = TestClient(app).post(
        "/chat", json={"question": "Nó có mấy bước?", "history": HISTORY}
    )
    assert resp.status_code == 200
    # Topic comes from the prior user turn; assistant text must not
    # steer retrieval (a wrong earlier answer would self-confirm).
    assert "RAG là gì?" in retriever.query
    assert "Retrieval-Augmented" not in retriever.query
    assert retriever.query.endswith("Nó có mấy bước?")


def test_chat_history_is_bounded_and_validated():
    client = make_client()
    too_many = [{"role": "user", "content": "x"}] * 11
    assert client.post(
        "/chat", json={"question": "hi", "history": too_many}
    ).status_code == 422
    assert client.post(
        "/chat",
        json={"question": "hi", "history": [{"role": "system", "content": "x"}]},
    ).status_code == 422
    assert client.post(
        "/chat",
        json={"question": "hi", "history": [{"role": "user", "content": "  "}]},
    ).status_code == 422
    # No history at all still works and reports zero.
    resp = client.post("/chat", json={"question": "RAG là gì?"})
    assert resp.json()["history_turns"] == 0


def test_chat_stream_reports_history_turns():
    client = make_client()
    resp = client.post(
        "/chat/stream", json={"question": "Nó có mấy bước?", "history": HISTORY}
    )
    events = _parse_sse(resp.text)
    assert events[-1][0] == "done"
    assert events[-1][1]["history_turns"] == 2


def test_chat_unknown_field_rejected_not_silently_dropped():
    # A misspelled "histroy" used to be ignored (pydantic extra="ignore"
    # default): 200, answer built without the conversation, only
    # history_turns=0 hinted at it. Now it 422s naming the field.
    client = make_client()
    resp = client.post(
        "/chat", json={"question": "Nó có mấy bước?", "histroy": HISTORY}
    )
    assert resp.status_code == 422
    assert "histroy" in resp.text


def test_chat_stream_unknown_field_rejected():
    client = make_client()
    resp = client.post(
        "/chat/stream", json={"question": "RAG là gì?", "temperature": 0.2}
    )
    assert resp.status_code == 422
    assert "temperature" in resp.text


def test_chat_history_turn_unknown_field_rejected():
    # Same strictness inside a turn: an extra key (e.g. a client-side
    # "timestamp" the server never promised to keep) fails loudly
    # instead of being accepted and discarded.
    client = make_client()
    turn = {"role": "user", "content": "RAG là gì?", "timestamp": 123}
    resp = client.post(
        "/chat", json={"question": "Nó có mấy bước?", "history": [turn]}
    )
    assert resp.status_code == 422
    assert "timestamp" in resp.text


def test_request_id_valid_client_id_echoed():
    client = make_client()
    for raw, expected in [
        ("req-123", "req-123"),
        ("a" * 128, "a" * 128),  # boundary: exactly at the cap
        ("  padded-id  ", "padded-id"),
        ("svc.chat:eu-1_2", "svc.chat:eu-1_2"),
    ]:
        resp = client.get("/health", headers={"X-Request-ID": raw})
        assert resp.headers["X-Request-ID"] == expected


def test_request_id_overlong_replaced_with_uuid():
    client = make_client()
    for raw in ["a" * 129, "a" * 5000]:
        resp = client.get("/health", headers={"X-Request-ID": raw})
        echoed = resp.headers["X-Request-ID"]
        assert echoed != raw
        uuid.UUID(echoed)  # a generated UUID, not a truncated client id


def test_request_id_unsafe_replaced_with_uuid():
    client = make_client()
    for raw in ["has space", 'has"quote', "has/slash", "-leading-dash"]:
        resp = client.get("/health", headers={"X-Request-ID": raw})
        echoed = resp.headers["X-Request-ID"]
        assert echoed != raw
        uuid.UUID(echoed)


# --- Chat body size cap -------------------------------------------------
# The question/history caps run on parsed JSON; these pin the byte cap
# that runs before parsing, so an oversized body is 413, not buffered.


def test_chat_body_over_limit_is_413_on_both_paths():
    client = make_client()
    limit = main._chat_body_limit_bytes()
    for path in ("/chat", "/chat/stream"):
        resp = client.post(
            path,
            content=b"x" * (limit + 1),
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 413
        assert str(limit) in resp.json()["detail"]
        assert "X-Request-ID" in resp.headers


def test_body_limit_counts_streamed_bytes_without_content_length():
    """Chunked bodies carry no Content-Length to trust; the cap must
    count actual bytes and cut off mid-stream."""
    import asyncio

    limit = main._chat_body_limit_bytes()
    chunks = [b"x" * (limit // 2 + 1), b"y" * (limit // 2 + 1)]
    sent = []

    async def downstream(scope, receive, send):  # pragma: no cover
        raise AssertionError("oversized body must not reach the app")

    async def receive():
        if chunks:
            return {
                "type": "http.request",
                "body": chunks.pop(0),
                "more_body": bool(chunks),
            }
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/chat", "headers": []}
    asyncio.run(main.ChatBodySizeLimitMiddleware(downstream)(scope, receive, send))
    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 413


def test_body_limit_replays_under_limit_body_intact():
    import asyncio

    body = b'{"question": "RAG la gi?"}'
    seen = {}

    async def downstream(scope, receive, send):
        message = await receive()
        seen["body"] = message["body"]
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        seen.setdefault("sent", []).append(message)

    scope = {"type": "http", "method": "POST", "path": "/chat", "headers": []}
    asyncio.run(main.ChatBodySizeLimitMiddleware(downstream)(scope, receive, send))
    assert seen["body"] == body
    assert seen["sent"][0]["status"] == 200


def test_body_limit_covers_worst_case_legit_body(monkeypatch):
    """Question + full history, every turn at the operator cap and
    every char \\uXXXX-escaped, must stay under the byte cap — and
    raising MAX_QUESTION_LENGTH must raise the cap with it."""
    import json

    for cap in (2000, 100_000):
        monkeypatch.setattr(main.settings, "max_question_length", cap)
        worst = {
            "question": "ế" * cap,
            "history": [
                {"role": "user", "content": "ế" * cap}
                for _ in range(main.MAX_HISTORY_TURNS)
            ],
        }
        encoded = json.dumps(worst, ensure_ascii=True).encode()
        assert len(encoded) <= main._chat_body_limit_bytes()


def test_security_headers_on_health():
    client = make_client()
    resp = client.get("/health")
    assert resp.headers["Cache-Control"] == "no-store"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["Referrer-Policy"] == "no-referrer"


def test_security_headers_on_chat_answer():
    """Chat answers carry the user's question/history; they must
    never be stored by a browser or intermediary cache."""
    client = make_client(chunks=[RetrievedChunk("docs/a.md", 0, "hello")])
    resp = client.post("/chat", json={"question": "RAG là gì?"})
    assert resp.status_code == 200
    assert resp.headers["Cache-Control"] == "no-store"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"


def test_security_headers_on_413():
    """The body-cap 413 is raised by inner middleware; the security
    headers wrap it because that middleware is outermost."""
    client = make_client()
    limit = main._chat_body_limit_bytes()
    resp = client.post(
        "/chat",
        content=b"x" * (limit + 1),
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413
    assert resp.headers["Cache-Control"] == "no-store"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"


def test_security_headers_never_overwrite_downstream():
    import asyncio

    sent = []

    async def downstream(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"cache-control", b"public, max-age=60")],
            }
        )
        await send({"type": "http.response.body", "body": b"ok"})

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "GET", "path": "/health", "headers": []}
    asyncio.run(main.SecurityHeadersMiddleware(downstream)(scope, receive, send))
    headers = dict(sent[0]["headers"])
    assert headers[b"cache-control"] == b"public, max-age=60"
    assert headers[b"x-content-type-options"] == b"nosniff"
    assert headers[b"referrer-policy"] == b"no-referrer"

# --- Empty provider answers ------------------------------------------------


class EmptyProvider:
    name = "fake:empty"

    def generate(self, system_prompt: str, question: str) -> str:
        # What a Gemini safety-blocked candidate (no content parts)
        # and an empty OpenAI completion both collapse to.
        return ""


class WhitespaceProvider:
    name = "fake:whitespace"

    def generate(self, system_prompt: str, question: str) -> str:
        return "  \n  "


def test_chat_empty_provider_answer_is_502_not_cited_200():
    chunks = [RetrievedChunk("docs/gioi-thieu.md", 0, "RAG la Retrieval")]
    app.dependency_overrides[main.get_llm_provider] = lambda: EmptyProvider()
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever(chunks)
    resp = TestClient(app).post("/chat", json={"question": "RAG là gì?"})
    assert resp.status_code == 502
    assert "empty" in resp.json()["detail"]


def test_chat_whitespace_provider_answer_is_502():
    app.dependency_overrides[main.get_llm_provider] = (
        lambda: WhitespaceProvider()
    )
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever()
    resp = TestClient(app).post("/chat", json={"question": "RAG là gì?"})
    assert resp.status_code == 502
    assert "empty" in resp.json()["detail"]


class StreamingEmptyProvider:
    name = "fake:streaming-empty"

    def generate(self, system_prompt: str, question: str) -> str:
        return ""

    def generate_stream(self, system_prompt: str, question: str):
        yield "   "


def test_chat_stream_empty_answer_is_error_event_not_done():
    # With chunks retrieved the whitespace is held as a possible
    # refusal prefix, so nothing streams; the blank final answer
    # then arrives as the error event, never a done with answer="".
    chunks = [RetrievedChunk("docs/gioi-thieu.md", 0, "RAG la Retrieval")]
    app.dependency_overrides[main.get_llm_provider] = (
        lambda: StreamingEmptyProvider()
    )
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever(chunks)
    resp = TestClient(app).post("/chat/stream", json={"question": "RAG là gì?"})
    assert resp.status_code == 200  # headers already sent
    events = _parse_sse(resp.text)
    assert [name for name, _ in events] == ["error"]
    assert events[0][1]["status"] == 502
    assert "empty" in events[0][1]["detail"]
