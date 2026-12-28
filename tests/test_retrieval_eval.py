"""Retrieval ablation tests: metrics math + the measured bigram win."""

import pytest

import retrieval_eval
from main import fold_accents, index_terms
from retrieval_eval import build_corpus, metrics, run_ablation


def test_metrics_hand_checked():
    # Relevant at ranks 1, 2, absent, 3 -> R@1 1/4, R@3 3/4,
    # MRR (1 + 1/2 + 0 + 1/3) / 4.
    result = metrics(
        [["a", "x"], ["x", "b"], ["x", "y"], ["x", "y", "d"]],
        ["a", "b", "c", "d"],
    )
    assert result["queries"] == 4
    assert result["recall_at_1"] == pytest.approx(0.25)
    assert result["recall_at_3"] == pytest.approx(0.75)
    assert result["mrr"] == pytest.approx((1 + 0.5 + 1 / 3) / 4)


def test_metrics_rejects_misaligned_input():
    with pytest.raises(ValueError):
        metrics([], [])
    with pytest.raises(ValueError):
        metrics([["a"]], ["a", "b"])


def test_distractors_never_say_the_compound():
    # The set only stresses the failure mode if distractors contain
    # both syllables but never adjacent; pin that shape so an edit
    # to a case cannot silently make the ablation meaningless.
    for compound, target, distractor in retrieval_eval.CASES:
        folded = fold_accents(compound).lower()
        assert folded in fold_accents(target).lower()
        assert folded not in fold_accents(distractor).lower()
        for syllable in folded.split():
            assert syllable in fold_accents(distractor).lower().split()


def test_bigrams_beat_unigrams_on_compound_set():
    report = run_ablation()
    uni, bi = report["unigrams_only"], report["with_bigrams"]
    assert uni["queries"] == bi["queries"] == 12
    # Measured 2026-12-27; exact values pin the corpus + scorer so a
    # future change that moves them has to say so in the diff.
    assert uni["recall_at_1"] == pytest.approx(0.25)
    assert uni["mrr"] == pytest.approx(0.625)
    assert bi["recall_at_1"] == pytest.approx(11 / 12)
    assert bi["mrr"] == pytest.approx(0.958333, abs=1e-5)
    assert uni["recall_at_3"] == bi["recall_at_3"] == 1.0


def test_stopword_first_syllable_compounds_get_no_bigram():
    # Known limit, pinned: "sao"/"đang"/"tôi" are stopwords, so these
    # compounds mint no bigram and the query collapses to one syllable.
    # "sao lưu" is the ablation's one remaining Recall@1 miss.
    assert index_terms("sao lưu là gì") == ["luu"]
    assert index_terms("đăng nhập") == ["nhap"]
    assert index_terms("tối ưu") == ["uu"]
    assert "hoc_may" in index_terms("học máy là gì")
    chunks, queries = build_corpus()
    assert len(chunks) == 24 and len(queries) == 12
