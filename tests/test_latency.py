"""Latency-breakdown tests: retrieval vs generation, offline, no key.

The point of the fields is attribution — a slow answer should say
whether retrieval or the model ate the time. The fakes sleep known
amounts so each side of the split is checked against the side that
actually slept, not just that some number came back.
"""

import json
import time

from fastapi.testclient import TestClient

import main
from main import RetrievedChunk, app

CHUNKS = [RetrievedChunk("docs/gioi-thieu.md", 0, "RAG la Retrieval")]


class SlowRetriever:
    def available(self) -> bool:
        return True

    def retrieve(self, question: str):
        time.sleep(0.03)
        return CHUNKS


class SlowProvider:
    name = "fake:slow"

    def generate(self, system_prompt: str, question: str) -> str:
        time.sleep(0.05)
        return "Tra loi cham."


def make_client(provider=None, retriever=None):
    app.dependency_overrides[main.get_llm_provider] = lambda: (
        provider or SlowProvider()
    )
    app.dependency_overrides[main.get_retriever] = lambda: (
        retriever or SlowRetriever()
    )
    return TestClient(app)


def test_chat_reports_retrieval_and_generation_split():
    body = make_client().post("/chat", json={"question": "RAG là gì?"}).json()
    # Each side slept a known amount; allow timer slack, not reordering.
    assert body["retrieval_ms"] >= 25
    assert body["generation_ms"] >= 45
    assert body["generation_ms"] > body["retrieval_ms"]
    assert body["latency_ms"] == round(
        body["retrieval_ms"] + body["generation_ms"], 1
    )


class RefusingProvider:
    name = "fake:refusing"

    def generate(self, system_prompt: str, question: str) -> str:
        return "Không biết."


def test_chat_refusal_still_reports_latency():
    # A refusal is an answer the operator still pays latency for; the
    # timing fields must not vanish on the refused path.
    body = (
        make_client(provider=RefusingProvider())
        .post("/chat", json={"question": "Thủ đô của Pháp là gì?"})
        .json()
    )
    assert body["refused"] is True
    assert body["retrieval_ms"] >= 25
    assert body["generation_ms"] is not None
    assert body["latency_ms"] is not None


def test_chat_stream_done_carries_latency_breakdown():
    resp = make_client().post("/chat/stream", json={"question": "RAG là gì?"})
    assert resp.status_code == 200
    done = None
    for block in resp.text.split("\n\n"):
        if block.startswith("event: done"):
            done = json.loads(block.split("data: ", 1)[1])
    assert done is not None
    assert done["retrieval_ms"] >= 25
    # Generation span covers the whole (sleeping) generate() call, and
    # ttft cannot exceed it.
    assert done["generation_ms"] >= 45
    assert done["ttft_ms"] <= done["generation_ms"]
    assert done["latency_ms"] == round(
        done["retrieval_ms"] + done["generation_ms"], 1
    )
