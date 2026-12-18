"""Settings validation + MAX_QUESTION_LENGTH actually taking effect.

Regression: ChatRequest hardcoded max_length=2000, so raising
MAX_QUESTION_LENGTH above the default silently did nothing (the
request 422'd before _validate_question ran). The model now enforces
only an abuse ceiling; the operator cap lives in _validate_question.
"""

import pytest
from fastapi.testclient import TestClient

import main
from main import QUESTION_HARD_CEILING, Settings, app


class _FakeProvider:
    name = "fake:test"

    def generate(self, system_prompt: str, question: str) -> str:
        return "Tra loi gia."


class _FakeRetriever:
    def available(self) -> bool:
        return False

    def retrieve(self, question: str):
        return []


@pytest.fixture(autouse=True)
def _fakes_and_clean_limiter():
    app.dependency_overrides[main.get_llm_provider] = lambda: _FakeProvider()
    app.dependency_overrides[main.get_retriever] = lambda: _FakeRetriever()
    main._rate_hits.clear()
    yield
    app.dependency_overrides.clear()
    main._rate_hits.clear()


def _long_question(chars: int) -> str:
    filler = "RAG la gi, giai thich giup toi that chi tiet nhe. "
    return (filler * (chars // len(filler) + 1))[:chars].strip()


def test_raised_cap_allows_question_over_2000(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 5000)
    question = _long_question(2500)
    assert len(question) > 2000
    resp = TestClient(app).post("/chat", json={"question": question})
    assert resp.status_code == 200


def test_default_cap_rejects_over_2000_with_named_cap(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 2000)
    resp = TestClient(app).post(
        "/chat", json={"question": _long_question(2100)}
    )
    # 400 from the settings check naming the cap, not a bare 422.
    assert resp.status_code == 400
    assert "2000" in resp.json()["detail"]


def test_lowered_cap_rejects(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 10)
    resp = TestClient(app).post("/chat", json={"question": "RAG la gi vay?"})
    assert resp.status_code == 400
    assert "10" in resp.json()["detail"]


def test_env_var_parsed(monkeypatch):
    monkeypatch.setenv("MAX_QUESTION_LENGTH", "5000")
    assert Settings().max_question_length == 5000


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_question_length": 0},
        {"max_question_length": -1},
        {"max_question_length": QUESTION_HARD_CEILING + 1},
        {"rate_limit_per_minute": 0},
        {"llm_timeout_seconds": 0},
        {"retrieval_top_k": 0},
    ],
)
def test_invalid_settings_fail_at_startup(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_hard_ceiling_still_bounds_payload():
    with pytest.raises(ValueError):
        main.ChatRequest(question="x" * (QUESTION_HARD_CEILING + 1))
