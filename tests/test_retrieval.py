"""Hybrid retrieval tests: BM25 + RRF fusion, offline, no key needed."""

import main
from main import (
    BM25Index,
    ChromaRetriever,
    RetrievedChunk,
    Settings,
    fold_accents,
    index_terms,
    reciprocal_rank_fusion,
    tokenize,
)

CHUNKS = [
    RetrievedChunk("docs/rag.md", 0, "RAG kết hợp truy xuất tài liệu với mô hình ngôn ngữ."),
    RetrievedChunk("docs/bm25.md", 0, "BM25 xếp hạng tài liệu theo tần suất từ khóa."),
    RetrievedChunk("docs/cooking.md", 0, "Phở bò cần nước dùng trong và thịt bò tái."),
]


def test_fold_accents_handles_d_with_stroke():
    # NFKD alone does not decompose đ — the special case is the point.
    assert fold_accents("Đáp án tài liệu") == "Dap an tai lieu"


def test_tokenize_matches_diacritic_free_query():
    assert tokenize("tai lieu truy xuat") == tokenize("tài liệu truy xuất")
    assert "la" not in tokenize("RAG là gì")


def test_bm25_ranks_exact_term_first():
    ranked = BM25Index(CHUNKS).search("BM25 xếp hạng thế nào?", top_k=3)
    assert ranked[0].source == "docs/bm25.md"
    assert ranked[0].bm25_score > 0
    # No topical overlap -> no candidates, not noise.
    assert BM25Index(CHUNKS).search("thời tiết hôm nay", top_k=3) == []


def test_bm25_diacritic_free_query_finds_accented_doc():
    ranked = BM25Index(CHUNKS).search("pho bo nuoc dung", top_k=3)
    assert ranked[0].source == "docs/cooking.md"


def test_rrf_rewards_agreement_between_retrievers():
    a, b, c = CHUNKS
    fused = reciprocal_rank_fusion([[a, b], [b, c]])
    # b is #2 + #1, a is #1 only: agreement beats a single top rank.
    assert fused[("docs/bm25.md", 0)] > fused[("docs/rag.md", 0)]
    assert fused[("docs/rag.md", 0)] > fused[("docs/cooking.md", 0)]


class FakeCollection:
    def __init__(self, chunks):
        self._chunks = chunks

    def count(self):
        return len(self._chunks)

    def get(self, include=None):
        return {
            "documents": [c.text for c in self._chunks],
            "metadatas": [
                {"source": c.source, "chunk_index": c.chunk_index}
                for c in self._chunks
            ],
        }

    def query(self, query_embeddings, n_results, include=None):
        # Vector side ranks cooking first (paraphrase match), RAG second.
        picked = [self._chunks[2], self._chunks[0]][:n_results]
        return {
            "documents": [[c.text for c in picked]],
            "metadatas": [
                [
                    {"source": c.source, "chunk_index": c.chunk_index}
                    for c in picked
                ]
            ],
            "distances": [[0.1, 0.2][: len(picked)]],
        }


def make_retriever(monkeypatch, embed):
    monkeypatch.setattr(main, "embed_text", embed)
    retriever = ChromaRetriever(Settings(retrieval_top_k=2))
    retriever._collection = FakeCollection(CHUNKS)
    return retriever


def test_retrieve_fuses_vector_and_bm25(monkeypatch):
    retriever = make_retriever(monkeypatch, lambda q: [0.0])
    ranked = retriever.retrieve("truy xuất tài liệu RAG")
    # RAG chunk is vector #2 and BM25 #1 -> fused first, ahead of the
    # vector-only cooking chunk.
    assert ranked[0].source == "docs/rag.md"
    assert ranked[0].bm25_score > 0
    assert len(ranked) == 2


def test_retrieve_falls_back_to_bm25_without_embedding_key(monkeypatch):
    def no_key(q):
        raise RuntimeError("no embedding key configured")

    retriever = make_retriever(monkeypatch, no_key)
    ranked = retriever.retrieve("BM25 xep hang tai lieu")
    assert ranked[0].source == "docs/bm25.md"


def test_bm25_rebuilds_when_text_changes_at_same_chunk_count(monkeypatch):
    # Editing a doc and re-ingesting with --reset often keeps the exact
    # chunk count. A count-keyed cache served the old text until the
    # server restarted; the fingerprint must catch the edit.
    def no_key(q):
        raise RuntimeError("no embedding key configured")

    retriever = make_retriever(monkeypatch, no_key)
    assert retriever.retrieve("pho bo nuoc dung")[0].source == "docs/cooking.md"
    retriever._collection._chunks = [
        CHUNKS[0],
        CHUNKS[1],
        RetrievedChunk("docs/cooking.md", 0, "Banh mi pate trung op la."),
    ]
    assert retriever._collection.count() == len(CHUNKS)
    ranked = retriever.retrieve("banh mi pate")
    assert ranked and ranked[0].source == "docs/cooking.md"
    assert "Banh mi" in ranked[0].text
    # The old terms are gone too, not just shadowed by the new ones.
    assert retriever.retrieve("pho bo nuoc dung") == []


def test_bm25_index_reused_when_corpus_unchanged(monkeypatch):
    def no_key(q):
        raise RuntimeError("no embedding key configured")

    retriever = make_retriever(monkeypatch, no_key)
    retriever.retrieve("truy xuat tai lieu")
    first = retriever._bm25
    retriever.retrieve("xep hang tu khoa")
    # Same contents -> same index object, no re-tokenising per query.
    assert retriever._bm25 is first


PHRASE_CHUNKS = [
    RetrievedChunk(
        "docs/ml.md", 0, "Học máy là nhánh của trí tuệ nhân tạo hiện đại."
    ),
    RetrievedChunk(
        "docs/school.md",
        0,
        "Học sinh dùng máy tính để học bài mỗi ngày ở trường.",
    ),
    RetrievedChunk("docs/cooking.md", 0, "Phở bò cần nước dùng trong và thịt bò tái."),
]


def test_bm25_phrase_beats_scattered_syllables():
    # Vietnamese words are compounds of syllables: "học máy" is one
    # word, but syllable-only BM25 scored the school chunk higher
    # ("học" twice + "máy" once, never adjacent) than the chunk that
    # actually says "học máy". The bigram term must flip the ranking.
    ranked = BM25Index(PHRASE_CHUNKS).search("học máy là gì", top_k=3)
    assert ranked[0].source == "docs/ml.md"
    assert ranked[1].source == "docs/school.md"


def test_bm25_diacritic_free_phrase_query_matches():
    ranked = BM25Index(PHRASE_CHUNKS).search("hoc may", top_k=3)
    assert ranked[0].source == "docs/ml.md"


def test_bm25_stopword_first_compound_beats_scattered_syllables():
    # "sao lưu" (backup): folded "sao" is a stopword ("why"), so this
    # compound used to mint no bigram and the scattered chunk won on
    # repeated "sao chép" + "lưu trữ". The sao_luu term flips it.
    chunks = [
        RetrievedChunk(
            "docs/backup.md", 0,
            "Sao lưu định kỳ phòng khi mất tập tin quan trọng.",
        ),
        RetrievedChunk(
            "docs/copy.md", 0,
            "Sao chép văn bản, lưu trữ hồ sơ, sao chép thêm một bản.",
        ),
    ]
    ranked = BM25Index(chunks).search("sao lưu là gì", top_k=2)
    assert ranked[0].source == "docs/backup.md"


def test_index_terms_bigram_needs_true_adjacency():
    assert "hoc_may" in index_terms("học máy")
    # A stopword between the syllables means the phrase was not said.
    assert "hoc_may" not in index_terms("học và máy")
    # Unigrams are still there: a one-word query keeps working.
    assert index_terms("BM25") == ["bm25"]


def test_index_terms_bigram_never_spans_clause_boundary():
    # The token stream alone cannot see punctuation: "Học. Máy tính."
    # tokenizes like "học máy tính" and used to mint a "hoc_may" phrase
    # term the text never said. Sentence/clause breaks and newlines
    # (headings, list items) are boundaries; the true compound inside
    # one clause still mints.
    for text in (
        "Học. Máy tính để bàn.",
        "Học, máy tính và bàn phím",
        "Tiêu đề học\nMáy tính để bàn",
        "Học; máy tính; bàn phím",
        "Học: máy tính",
    ):
        assert "hoc_may" not in index_terms(text), text
    assert "may_tinh" in index_terms("Học. Máy tính để bàn.")
    assert "hoc_may" in index_terms("Học máy là nhánh AI.")


def test_bm25_boundary_repeat_does_not_beat_true_phrase():
    # A chunk repeating the boundary shape ("Học. Máy tính.") earned
    # the hoc_may bigram twice and outranked the chunk that actually
    # says the compound (0.931 vs 0.447 before the boundary fix).
    chunks = [
        RetrievedChunk(
            "docs/phrase.md", 0,
            "Học máy là nhánh của trí tuệ nhân tạo hiện đại trong hệ "
            "thống lớn của công ty phần mềm hôm nay.",
        ),
        RetrievedChunk(
            "docs/boundary.md", 0, "Học. Máy tính. Học. Máy tính."
        ),
    ]
    ranked = BM25Index(chunks).search("học máy là gì", top_k=2)
    assert ranked[0].source == "docs/phrase.md"


def test_bm25_single_word_query_still_ranks():
    ranked = BM25Index(CHUNKS).search("BM25", top_k=3)
    assert ranked[0].source == "docs/bm25.md"


def test_bm25_phrase_query_no_match_returns_nothing():
    # Neither syllable appears anywhere: no candidates, not noise.
    assert BM25Index(PHRASE_CHUNKS).search("thời tiết", top_k=3) == []


def test_tokenize_keeps_single_digit_drops_single_letter():
    # The digit separates "Bước 1" from "Bước 2"; a folded single
    # letter ("ở" -> "o") is a function syllable, not content.
    assert tokenize("bước 1 cài Python 3") == ["buoc", "1", "cai", "python", "3"]
    assert tokenize("ở nhà") == ["nha"]
    # The phrase bigram mints too, so the pair matches as a unit.
    assert "buoc_1" in index_terms("bước 1")
    assert "python_3" in index_terms("Python 3")


def test_bm25_single_digit_breaks_symmetric_tie():
    # Identical chunks but for the digit tied exactly (0.912 vs
    # 0.912) when the digit was dropped, so insertion order put the
    # wrong step first. The asked-for step must win outright.
    chunks = [
        RetrievedChunk(
            "docs/step2.md", 0, "Bước 2 trong quy trình cài đặt phần mềm."
        ),
        RetrievedChunk(
            "docs/step1.md", 0, "Bước 1 trong quy trình cài đặt phần mềm."
        ),
    ]
    ranked = BM25Index(chunks).search("bước 1 trong quy trình", top_k=2)
    assert ranked[0].source == "docs/step1.md"
    assert ranked[0].bm25_score > ranked[1].bm25_score


def test_bm25_version_digit_ranks_named_version_first():
    chunks = [
        RetrievedChunk(
            "docs/py2.md", 0, "Hướng dẫn cài Python 2 trên máy tính."
        ),
        RetrievedChunk(
            "docs/py3.md", 0, "Hướng dẫn cài Python 3 trên máy tính."
        ),
    ]
    ranked = BM25Index(chunks).search("cài Python 3", top_k=2)
    assert ranked[0].source == "docs/py3.md"
    assert ranked[0].bm25_score > ranked[1].bm25_score
