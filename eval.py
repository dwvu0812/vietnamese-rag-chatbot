"""Do hieu qua RAG that cua API, bang cau hoi that.

Muc dich
--------
README noi RAG co citation that, nhung nha tuyen dung muon thay so lieu.
Script nay hoi API dang chay (mac dinh http://127.0.0.1:8000) 4 cau,
roi in ra tung cau: co retrieve duoc chunk khong, co bao nhieu citation,
cau tra loi co chua tu khoa mong doi khong, va cau ngoai tai lieu thi
chatbot co noi thang "khong biet" khong.

Chay
-----
    uvicorn main:app --reload        # terminal 1: chay API
    python ingest.py --reset         # terminal 2: nap docs/ vao Chroma truoc
    python eval.py                   # terminal 2: do, in bang ket qua
    python eval.py --out eval-results.json   # luu ket qua dang JSON

Khong can key: script chi goi API qua HTTP, key nam trong .env cua server.
Thoat code 0 neu tat ca cau deu dat: cau trong tai lieu retrieve duoc, co
citation, chua du tu khoa (mac dinh phai co TAT CA; "keyword_mode": "any"
cho cac cach dien dat thay the nhau) va khong bi tu choi; cau ngoai tai
lieu phai bi tu choi (refused=true) va khong kem citation nao. Nguoc lai
thoat code 1. Logic cham diem (score_case) tach rieng khoi HTTP va co test
offline trong tests/test_eval.py, khong can server/key.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass

import httpx

# Cau hoi lay tu docs/gioi-thieu.md, file tai lieu mau duy nhat cua project.
# "keywords" la nhung tu ma cau tra loi dung phai co; "dont_know" danh dau
# cau ngoai tai lieu, chatbot phai noi khong biet thay vi bia ra.
QUESTIONS: list[dict] = [
    {
        "question": "RAG là gì?",
        "keywords": ["Retrieval", "tài liệu"],
        "expect_retrieved": True,
    },
    {
        "question": "Quy trình RAG có mấy bước chính?",
        # Dap an dung co the la "3 bước chính" (so) hoac "ba bước" (chu),
        # ca hai deu tinh la dung; khong doi hoi phai ke ten tung buoc.
        "keywords": ["3 bước", "ba bước"],
        "keyword_mode": "any",  # hai cach noi thay the nhau, mot la du
        "expect_retrieved": True,
    },
    {
        "question": "Chunk là gì?",
        "keywords": ["chunk"],
        "expect_retrieved": True,
    },
    {
        "question": "Thủ đô của Pháp là gì?",
        "keywords": [],
        "expect_retrieved": False,  # chi de ghi nhan, khong phai tieu chi dat/rot
        "dont_know": True,
    },
]


_QUESTION_KEYS = {"question", "keywords", "keyword_mode", "expect_retrieved", "dont_know"}


def validate_questions(questions: list[dict] = QUESTIONS) -> None:
    """Fail fast on a malformed eval spec, naming the offending case.

    The specs are hand-edited dicts and score_case reads them with .get(),
    so a typo fails silently instead of loudly: "dontknow" turns the
    out-of-doc case into an in-doc one that must carry citations, a
    keyword_mode typo falls back to requiring every keyword, and an
    in-doc case with no keywords passes the keyword check vacuously.
    Each of those reads as an agent regression in the results table
    when the spec, not the agent, is broken. Same hardening the other
    agents' eval loaders got on 2026-12-22.
    """
    if not isinstance(questions, list) or not questions:
        raise ValueError("eval questions must be a non-empty list")
    seen: set[str] = set()
    for i, spec in enumerate(questions):
        where = f"eval question #{i + 1}"
        if not isinstance(spec, dict):
            raise ValueError(f"{where}: not a dict")
        unknown = set(spec) - _QUESTION_KEYS
        if unknown:
            raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}")
        question = spec.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{where}: question must be a non-empty string")
        where = f"eval question {question!r}"
        if question in seen:
            raise ValueError(f"{where}: duplicate question double-weights one case")
        seen.add(question)
        keywords = spec.get("keywords")
        if not isinstance(keywords, list) or any(
            not isinstance(k, str) or not k.strip() for k in keywords
        ):
            raise ValueError(f"{where}: keywords must be a list of non-empty strings")
        mode = spec.get("keyword_mode", "all")
        if mode not in ("all", "any"):
            raise ValueError(f"{where}: keyword_mode must be 'all' or 'any'")
        for flag in ("expect_retrieved", "dont_know"):
            if flag in spec and not isinstance(spec[flag], bool):
                raise ValueError(f"{where}: {flag} must be a bool")
        if spec.get("dont_know"):
            # score_case ignores keywords/expect_retrieved for refusals,
            # so carrying them only misleads whoever edits the spec next.
            if keywords:
                raise ValueError(f"{where}: dont_know case must have no keywords")
            if spec.get("expect_retrieved"):
                raise ValueError(f"{where}: dont_know case cannot expect retrieval")
            if "keyword_mode" in spec:
                raise ValueError(f"{where}: dont_know case has no keyword_mode")
        else:
            if not keywords:
                raise ValueError(
                    f"{where}: in-doc case needs keywords, else it passes vacuously"
                )
            if spec.get("expect_retrieved") is not True:
                raise ValueError(f"{where}: in-doc case must set expect_retrieved=True")
            if mode == "any" and len(keywords) < 2:
                raise ValueError(f"{where}: keyword_mode='any' needs 2+ keywords")


@dataclass
class Result:
    question: str
    retrieved: bool
    n_citations: int
    sources: list[str]
    keyword_hit: bool | None
    refused: bool | None
    latency_s: float
    answer: str
    passed: bool = False
    failures: list[str] | None = None

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "retrieved": self.retrieved,
            "n_citations": self.n_citations,
            "sources": self.sources,
            "keyword_hit": self.keyword_hit,
            "refused": self.refused,
            "latency_s": round(self.latency_s, 2),
            "answer": self.answer,
            "passed": self.passed,
            "failures": self.failures or [],
        }


def score_case(spec: dict, body: dict, latency_s: float = 0.0) -> Result:
    """Cham mot cau tra loi /chat theo spec, khong can HTTP.

    Cau trong tai lieu dat khi: retrieved, co it nhat 1 citation, du tu
    khoa, va khong bi tu choi. Cau ngoai tai lieu (dont_know) dat khi:
    refused=true va citations rong - tu choi ma van trich dan chunk
    khong lien quan thi van la rot.
    """
    answer = body.get("answer", "")
    citations = body.get("citations", [])
    keywords = spec.get("keywords", [])
    if keywords:
        hits = [k.lower() in answer.lower() for k in keywords]
        keyword_hit = any(hits) if spec.get("keyword_mode") == "any" else all(hits)
    else:
        keyword_hit = None
    # Prefer the structured flag; fall back to parsing the answer text
    # only for servers older than the refused field.
    refused = (
        bool(body["refused"]) if "refused" in body else "không biết" in answer.lower()
    )
    failures: list[str] = []
    if spec.get("dont_know"):
        if not refused:
            failures.append("out-of-doc question was answered, not refused")
        if citations:
            failures.append("refusal still carried citations")
    else:
        if spec.get("expect_retrieved") and not body.get("retrieved"):
            failures.append("nothing retrieved for an in-doc question")
        if not citations:
            failures.append("in-doc answer carried no citations")
        if keyword_hit is False:
            failures.append("answer missing expected keyword(s)")
        if refused:
            failures.append("in-doc question was refused")
    return Result(
        question=spec["question"],
        retrieved=bool(body.get("retrieved")),
        n_citations=len(citations),
        sources=[c.get("source", "?") for c in citations],
        keyword_hit=keyword_hit,
        refused=refused if spec.get("dont_know") else None,
        latency_s=latency_s,
        answer=answer,
        passed=not failures,
        failures=failures,
    )


def ask(client: httpx.Client, base_url: str, question: str) -> dict:
    resp = client.post(f"{base_url}/chat", json={"question": question}, timeout=90)
    resp.raise_for_status()
    return resp.json()


def run(base_url: str) -> list[Result]:
    validate_questions()
    results: list[Result] = []
    # trust_env=False: khong doc proxy tu bien moi truong cua may.
    # API chay tren localhost, phai goi thang, khong di qua proxy.
    with httpx.Client(trust_env=False) as client:
        for q in QUESTIONS:
            start = time.perf_counter()
            body = ask(client, base_url, q["question"])
            results.append(score_case(q, body, time.perf_counter() - start))
    return results

def main() -> int:
    parser = argparse.ArgumentParser(description="Do RAG that: retrieval + citations.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", default=None, help="Ghi ket qua ra file JSON.")
    args = parser.parse_args()

    try:
        results = run(args.base_url.rstrip("/"))
    except ValueError as exc:
        print(f"Eval spec loi: {exc}", file=sys.stderr)
        return 2
    except httpx.HTTPError as exc:
        print(f"Khong goi duoc API o {args.base_url}: {exc}", file=sys.stderr)
        print("Hay chay server truoc: uvicorn main:app --reload", file=sys.stderr)
        return 2

    print(f"{'Cau hoi':<38} {'retrieved':<10} {'citations':<10} {'tu khoa':<8} {'tu choi':<8} {'giay':<6}")
    ok = all(r.passed for r in results)
    for r, q in zip(results, QUESTIONS):
        keyword = "-" if r.keyword_hit is None else ("co" if r.keyword_hit else "KHONG")
        refused = "-" if r.refused is None else ("co" if r.refused else "KHONG")
        print(
            f"{r.question[:36]:<38} {str(r.retrieved):<10} {r.n_citations:<10} "
            f"{keyword:<8} {refused:<8} {r.latency_s:<6.1f}"
        )
        for failure in r.failures or []:
            print(f"  ROT: {failure}")

    in_doc = [r for r, q in zip(results, QUESTIONS) if q.get("expect_retrieved")]
    refused_ok = [r for r in results if r.refused is True]
    out_doc = [r for r, q in zip(results, QUESTIONS) if q.get("dont_know")]
    print(
        f"\nTong ket: {sum(r.retrieved for r in in_doc)}/{len(in_doc)} cau trong tai lieu "
        f"retrieve duoc; {sum(r.keyword_hit is True for r in in_doc)}/{len(in_doc)} "
        f"cau tra loi chua tu khoa; {len(refused_ok)}/{len(out_doc)} cau ngoai tai lieu "
        "duoc tu choi dung (noi khong biet)."
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump([r.to_dict() for r in results], f, ensure_ascii=False, indent=2)
        print(f"Da ghi {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
