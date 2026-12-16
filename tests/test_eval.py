"""Offline tests for the eval scorer (eval.score_case).

No server, no API key: fake /chat bodies are scored directly. These pin
the holes the old scorer had — it passed an answer containing only one
of two required keywords, a refusal that still carried citations, and
an in-doc question the model refused.
"""

from eval import QUESTIONS, score_case

CITATION = {"source": "docs/gioi-thieu.md", "chunk": 0, "text": "..."}


def body(answer, citations=None, retrieved=True, refused=False):
    return {
        "answer": answer,
        "citations": [CITATION] if citations is None else citations,
        "retrieved": retrieved,
        "refused": refused,
    }


def test_in_doc_all_keywords_required_by_default():
    # "RAG là gì?" requires BOTH "Retrieval" and "tài liệu".
    spec = QUESTIONS[0]
    assert score_case(spec, body("RAG là Retrieval dựa trên tài liệu.")).passed
    partial = score_case(spec, body("RAG là Retrieval-Augmented Generation."))
    assert not partial.passed
    assert partial.keyword_hit is False


def test_keyword_mode_any_accepts_either_phrasing():
    spec = QUESTIONS[1]  # "3 bước" or "ba bước"
    assert spec["keyword_mode"] == "any"
    assert score_case(spec, body("Quy trình có 3 bước chính.")).passed
    assert score_case(spec, body("Quy trình có ba bước chính.")).passed
    assert not score_case(spec, body("Quy trình có nhiều bước.")).passed


def test_in_doc_refusal_or_missing_citations_fails():
    spec = QUESTIONS[2]  # "Chunk là gì?"
    refused = score_case(
        spec, body("Không biết.", citations=[], refused=True)
    )
    assert not refused.passed
    uncited = score_case(spec, body("Chunk là một đoạn ngắn.", citations=[]))
    assert not uncited.passed
    not_retrieved = score_case(
        spec, body("Chunk là một đoạn ngắn.", retrieved=False)
    )
    assert not not_retrieved.passed


def test_out_of_doc_refusal_must_carry_no_citations():
    spec = QUESTIONS[3]  # capital of France, not in the docs
    assert score_case(
        spec, body("Không biết.", citations=[], refused=True)
    ).passed
    cited_refusal = score_case(spec, body("Không biết.", refused=True))
    assert not cited_refusal.passed
    answered = score_case(spec, body("Thủ đô của Pháp là Paris."))
    assert not answered.passed


def test_legacy_server_without_refused_flag_falls_back_to_text():
    spec = QUESTIONS[3]
    legacy = {"answer": "Tôi không biết.", "citations": [], "retrieved": True}
    assert score_case(spec, legacy).passed
