"""Offline retrieval ablation: syllable unigrams vs + compound bigrams.

The bigram terms in main.index_terms were justified by one measured
3-chunk example ("học máy" losing to scattered "học"/"máy"). One
example is an anecdote, not evidence the change helps in general --
and bigrams also lengthen every document, which BM25 length
normalisation could in principle punish. This harness measures the
trade on a labelled set built to stress exactly the failure mode:
for each Vietnamese compound query there is one chunk that actually
says the compound and one distractor where both syllables occur,
never adjacent, with the first syllable repeated -- the shape that
used to win. All 24 chunks share one corpus, so syllables also
interfere across topics the way they do in a real docs folder.

Metrics are Recall@1, Recall@3 and MRR over the single relevant
chunk per query, for BM25 with bigrams (shipped) and without
(use_bigrams=False). No embedding key, no network: BM25 only, which
is also the no-key degradation path in production.

Honest scope: 12 hand-built queries over a synthetic corpus measure
the mechanism, not retrieval quality on anyone's real documents.
A win here says bigrams fix the compound failure without collateral
damage on this set; it says nothing about paraphrase queries, which
are the vector side's job.

Measured 2026-12-27: unigrams Recall@1 0.250 / MRR 0.625, bigrams
0.917 / 0.958 (Recall@3 1.000 both -- the relevant chunk was never
lost, just outranked, which matters because only top-3 chunks reach
the prompt and rank 1 anchors the answer). The one remaining miss
was instructive: "sao lưu" (backup) got no bigram at all, because
"sao" is a stopword (it also means "why"), so the query collapsed
to the single syllable "luu" and the distractor still won.
"đăng nhập" and "tối ưu" have the same stopword-first-syllable
shape ("đang" = progressive marker, "tôi" = I) and survived only
because their second syllable is rare.

Measured 2026-12-28, after index_terms started minting a bigram
whenever the second syllable is a content word (the first may be a
stopword; content+stopword and stopword+stopword still mint
nothing): bigrams Recall@1 1.000 / MRR 1.000 on the same 12 queries,
unigrams unchanged. The cost is index size, not ranking damage on
this set: average indexed terms per chunk 17.5 -> 19.0, because
non-compound stopword-first pairs ("của hệ") are minted too and
rely on near-zero IDF to stay harmless. That trade is measured on
24 synthetic chunks; a real corpus with different stopword-pair
frequencies could price it differently.

Run: python retrieval_eval.py
"""

from __future__ import annotations

import json

from main import BM25Index, RetrievedChunk

# (compound query, chunk that says it, scattered-syllable distractor)
CASES: list[tuple[str, str, str]] = [
    (
        "học máy",
        "Học máy là nhánh của trí tuệ nhân tạo hiện đại.",
        "Học sinh dùng máy tính để học bài mỗi ngày ở trường.",
    ),
    (
        "truy xuất",
        "Truy xuất tài liệu là bước đầu tiên của hệ thống RAG.",
        "Truy tìm hồ sơ rồi xuất báo cáo, cuối tháng truy lại lần nữa.",
    ),
    (
        "dữ liệu",
        "Dữ liệu huấn luyện quyết định chất lượng hệ thống.",
        "Dữ trữ kho hàng, liệu cơm gắp mắm, dữ trữ thêm lần nữa.",
    ),
    (
        "bảo mật",
        "Bảo mật thông tin là yêu cầu bắt buộc của hệ thống.",
        "Bảo vệ kho hàng, mật ong để riêng, bảo vệ thêm cổng sau.",
    ),
    (
        "phân tích",
        "Phân tích số liệu giúp đội ngũ ra quyết định nhanh.",
        "Phân công việc, tích lũy kinh nghiệm, phân ca trực đêm.",
    ),
    (
        "dự báo",
        "Dự báo thời tiết ngày mai có mưa lớn ở Hà Nội.",
        "Dự trữ lương thực, báo cáo tuần này, dự trữ thêm nước sạch.",
    ),
    (
        "ngôn ngữ",
        "Ngôn ngữ tự nhiên khó xử lý hơn mã nguồn nhiều.",
        "Ngôn từ sắc bén, ngữ cảnh rõ ràng, ngôn từ cần thận trọng.",
    ),
    (
        "đăng nhập",
        "Đăng nhập hai lớp tăng an toàn cho tài khoản.",
        "Đăng ký lớp học mới, nhập học tháng chín, đăng ký sớm nhé.",
    ),
    (
        "sao lưu",
        "Sao lưu định kỳ phòng khi mất tập tin quan trọng.",
        "Sao chép văn bản, lưu trữ hồ sơ, sao chép thêm một bản.",
    ),
    (
        "kiểm thử",
        "Kiểm thử tự động bắt lỗi sớm trước khi phát hành.",
        "Kiểm tra kho hàng, thử nghiệm nhỏ, kiểm tra lại lần hai.",
    ),
    (
        "triển khai",
        "Triển khai ứng dụng lên đám mây trong một buổi chiều.",
        "Triển lãm tranh mở cửa, khai mạc sáng nay, triển lãm cả tuần.",
    ),
    (
        "tối ưu",
        "Tối ưu tốc độ tải trang chủ cho người dùng di động.",
        "Tối nay họp đội, ưu tiên việc gấp, tối mai gửi báo cáo.",
    ),
]


def build_corpus() -> tuple[list[RetrievedChunk], list[tuple[str, str]]]:
    """All cases in one corpus; returns (chunks, [(query, relevant_source)])."""
    chunks: list[RetrievedChunk] = []
    queries: list[tuple[str, str]] = []
    for i, (compound, target, distractor) in enumerate(CASES):
        chunks.append(RetrievedChunk(f"target-{i}.md", 0, target))
        chunks.append(RetrievedChunk(f"distractor-{i}.md", 0, distractor))
        queries.append((f"{compound} là gì", f"target-{i}.md"))
    return chunks, queries


def metrics(rankings: list[list[str]], relevant: list[str]) -> dict:
    """Recall@1, Recall@3, MRR for one relevant source per query."""
    if not rankings or len(rankings) != len(relevant):
        raise ValueError("rankings and relevant must be non-empty and aligned")
    recall_at_1 = recall_at_3 = reciprocal = 0.0
    for ranked, rel in zip(rankings, relevant):
        if ranked[:1] == [rel]:
            recall_at_1 += 1
        if rel in ranked[:3]:
            recall_at_3 += 1
        if rel in ranked:
            reciprocal += 1.0 / (ranked.index(rel) + 1)
    n = len(relevant)
    return {
        "queries": n,
        "recall_at_1": recall_at_1 / n,
        "recall_at_3": recall_at_3 / n,
        "mrr": reciprocal / n,
    }


def run_ablation(top_k: int = 5) -> dict:
    chunks, queries = build_corpus()
    relevant = [source for _, source in queries]
    report = {}
    for label, use_bigrams in (("unigrams_only", False), ("with_bigrams", True)):
        index = BM25Index(chunks, use_bigrams=use_bigrams)
        rankings = [
            [hit.source for hit in index.search(query, top_k=top_k)]
            for query, _ in queries
        ]
        report[label] = metrics(rankings, relevant)
    return report


def main() -> int:
    print(json.dumps(run_ablation(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
