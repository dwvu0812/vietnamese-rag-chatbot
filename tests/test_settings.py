"""Settings validation + MAX_QUESTION_LENGTH actually taking effect.

Regression: ChatRequest hardcoded max_length=2000, so raising
MAX_QUESTION_LENGTH above the default silently did nothing (the
request 422'd before _validate_question ran). The model now enforces
only an abuse ceiling; the operator cap lives in _validate_question.

HistoryTurn hardcoded max_length=4000 the same way: a question asked
under a cap raised past 4000 422'd when sent back as history, and a
lowered cap was bypassable via 10 x 4000 history chars into the
prompt. History turns now follow the same operator cap.
"""

import json
import math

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
        # float("nan") parses from the env and NaN comparisons are
        # always False, so a bare `<= 0` check let it boot; inf
        # silently removed the timeout bound.
        {"llm_timeout_seconds": math.nan},
        {"llm_timeout_seconds": math.inf},
        {"llm_timeout_seconds": -math.inf},
        {"retrieval_top_k": 0},
    ],
)
def test_invalid_settings_fail_at_startup(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_nan_timeout_env_fails_at_startup(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "nan")
    with pytest.raises(ValueError, match="LLM_TIMEOUT_SECONDS"):
        Settings()


def test_embedding_call_uses_operator_timeout(monkeypatch):
    # embed_text hardcoded timeout=60, so lowering
    # LLM_TIMEOUT_SECONDS still left retrieval waiting a full
    # minute on a hung Gemini embedding request.
    monkeypatch.setattr(main.settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(main.settings, "llm_timeout_seconds", 7.5)
    seen = {}

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps(
                {"embedding": {"values": [0.1, 0.2]}}
            ).encode("utf-8")

    def _fake_urlopen(req, timeout=None):
        seen["timeout"] = timeout
        return _FakeResponse()

    monkeypatch.setattr(main.urllib.request, "urlopen", _fake_urlopen)
    assert main.embed_text("RAG la gi?") == [0.1, 0.2]
    assert seen["timeout"] == 7.5


def test_hard_ceiling_still_bounds_payload():
    with pytest.raises(ValueError):
        main.ChatRequest(question="x" * (QUESTION_HARD_CEILING + 1))


def _history(chars: int) -> list[dict]:
    return [{"role": "user", "content": _long_question(chars)}]


def test_raised_cap_allows_history_turn_over_4000(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 5000)
    resp = TestClient(app).post(
        "/chat", json={"question": "Tiep di?", "history": _history(4500)}
    )
    assert resp.status_code == 200
    assert resp.json()["history_turns"] == 1


def test_default_cap_rejects_history_turn_over_2000(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 2000)
    resp = TestClient(app).post(
        "/chat", json={"question": "Tiep di?", "history": _history(2100)}
    )
    # 400 from the settings check naming the cap, not silent acceptance
    # (the old hardcoded 4000 let this into the prompt).
    assert resp.status_code == 400
    assert "2000" in resp.json()["detail"]


def test_lowered_cap_rejects_history_turn(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 10)
    resp = TestClient(app).post(
        "/chat",
        json={
            "question": "RAG?",
            "history": [{"role": "assistant", "content": "x" * 20}],
        },
    )
    assert resp.status_code == 400
    assert "10" in resp.json()["detail"]


def test_stream_rejects_history_turn_over_cap(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 2000)
    resp = TestClient(app).post(
        "/chat/stream",
        json={"question": "Tiep di?", "history": _history(2100)},
    )
    assert resp.status_code == 400
    assert "2000" in resp.json()["detail"]


def test_history_hard_ceiling_still_bounds_payload():
    with pytest.raises(ValueError):
        main.ChatRequest(
            question="hi",
            history=[
                {"role": "user", "content": "x" * (QUESTION_HARD_CEILING + 1)}
            ],
        )


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("RETRIEVAL_TOP_K", "abc"),
        ("MAX_QUESTION_LENGTH", ""),
        ("RATE_LIMIT_PER_MINUTE", "1.5"),
        ("LLM_TIMEOUT_SECONDS", "abc"),
    ],
)
def test_garbage_numeric_env_names_the_variable(monkeypatch, name, raw):
    # Bare int()/float() on the env raised "invalid literal for
    # int()" without saying which of the four knobs was mistyped.
    monkeypatch.setenv(name, raw)
    with pytest.raises(ValueError, match=name):
        Settings()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"retrieval_top_k": True},
        {"max_question_length": 2000.0},
        {"rate_limit_per_minute": "60"},
        {"llm_timeout_seconds": True},
        {"llm_timeout_seconds": "60"},
    ],
)
def test_wrong_type_settings_rejected(kwargs):
    # bool is an int subclass and float/str values slipped past
    # the range checks in __post_init__ when constructed directly.
    with pytest.raises(TypeError):
        Settings(**kwargs)


def test_numeric_env_vars_parsed(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_TOP_K", "5")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "30")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12.5")
    parsed = Settings()
    assert parsed.retrieval_top_k == 5
    assert parsed.rate_limit_per_minute == 30
    assert parsed.llm_timeout_seconds == 12.5


@pytest.mark.parametrize(
    "origin",
    [
        # Credentialed CORS: browsers reject "*" + credentials, so
        # this booted fine and broke the frontend silently.
        "*",
        "app.example.com",  # no scheme: never equals an Origin header
        "https://app.example.com/chat",  # path: Origin has none
        "https://user:pass@app.example.com",  # embedded credentials
        "https://*.example.com",  # wildcard host is not an origin
        "https://app.example.com:abc",  # non-numeric port
        "https://app.example.com:99999",  # port out of range
        "",
    ],
)
def test_invalid_cors_origin_fails_at_startup(origin):
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        Settings(cors_origins=[origin])


def test_cors_wildcard_env_fails_at_startup(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "*")
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        Settings()


def test_cors_trailing_slash_and_duplicates_normalized():
    # The harmless copy-from-browser-bar forms are fixed, not
    # rejected: one trailing slash, surrounding spaces, repeats.
    parsed = Settings(
        cors_origins=[
            "https://app.example.com/",
            " https://app.example.com ",
            "http://localhost:3000",
        ]
    )
    assert parsed.cors_origins == [
        "https://app.example.com",
        "http://localhost:3000",
    ]


def test_empty_cors_origins_allowed():
    # No CORS at all is a legitimate deployment (same-origin only).
    assert Settings(cors_origins=[]).cors_origins == []


@pytest.mark.parametrize("raw", ["true", "TRUE", "1", "yes", "on"])
def test_trust_proxy_headers_env_true(monkeypatch, raw):
    monkeypatch.setenv("TRUST_PROXY_HEADERS", raw)
    assert Settings().trust_proxy_headers is True


@pytest.mark.parametrize("raw", ["false", "0", "no", "off"])
def test_trust_proxy_headers_env_false(monkeypatch, raw):
    monkeypatch.setenv("TRUST_PROXY_HEADERS", raw)
    assert Settings().trust_proxy_headers is False


def test_trust_proxy_headers_default_off(monkeypatch):
    # XFF trust is opt-in: a directly exposed deploy must not
    # become spoofable because nobody set the knob.
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)
    assert Settings().trust_proxy_headers is False


def test_trust_proxy_headers_typo_fails_at_startup(monkeypatch):
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "ture")
    with pytest.raises(ValueError, match="TRUST_PROXY_HEADERS"):
        Settings()


def test_trust_proxy_headers_non_bool_rejected():
    with pytest.raises(TypeError, match="TRUST_PROXY_HEADERS"):
        Settings(trust_proxy_headers="yes")


@pytest.mark.parametrize(
    "raw,expected",
    [("debug", "DEBUG"), (" Warning ", "WARNING"), ("error", "ERROR")],
)
def test_log_level_normalized(raw, expected):
    # Case/space forms people actually type in .env files boot
    # instead of crashing on logging's bare "Unknown level".
    assert Settings(log_level=raw).log_level == expected


@pytest.mark.parametrize("raw", ["verbose", "", "WARN"])
def test_invalid_log_level_fails_at_startup_naming_knob(raw):
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        Settings(log_level=raw)


def test_invalid_log_level_env_fails_at_startup(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "verbose")
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        Settings()


def test_log_level_non_string_rejected():
    with pytest.raises(TypeError, match="LOG_LEVEL"):
        Settings(log_level=10)
