# Vietnamese RAG Chatbot — FastAPI + Gemini / OpenAI

[![CI](https://github.com/dwvu0812/vietnamese-rag-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/dwvu0812/vietnamese-rag-chatbot/actions/workflows/ci.yml)

Tests: 184 pytest tests (tests/test_api.py + tests/test_eval.py + tests/test_retrieval.py + tests/test_retrieval_eval.py + tests/test_rate_limit.py + tests/test_latency.py + tests/test_settings.py + tests/test_guardrail.py + tests/test_ingest.py + tests/test_head_routes.py), run by GitHub Actions CI on every push and pull request to main.

A Vietnamese chatbot API that answers from your own documents, built as a
portfolio project for an AI Engineer pivot — and built the way clients
actually hire for: FastAPI, a real LLM, RAG with citations, tests, Docker
and CI, not a notebook demo.

## What it does

- `GET`/`HEAD /health` — liveness, always cheap, no dependency checked.
- `GET`/`HEAD /ready` — readiness: `status: "ok"` only when an LLM is configured
  **and** retrieval is available; either half missing reports
  `"degraded"` (still HTTP 200), since a key with an empty store would
  otherwise look ready while `/chat` answers ungrounded.
- `POST /chat/stream {"question": "..."}` — SSE streaming twin of
  `/chat`: `token` events as the model generates (OpenAI `stream=True`,
  Gemini `streamGenerateContent?alt=sse`; a generate-only provider
  falls back to word chunks), then one `done` event with the full
  response plus `ttft_ms` and `stream_chunks`. A grounded refusal
  never streams tokens — the sentinel sentence is held while it could
  still become a refusal, so it arrives only as `refused: true` in
  `done`, with no citations. A mid-stream provider failure arrives
  as an `error` event (headers are already sent).
- `POST /chat {"question": "..."}` — answers in Vietnamese and returns:

```json
{
  "answer": "...",
  "citations": [{"source": "docs/gioi-thieu.md", "chunk": 0, "text": "..."}],
  "model": "gemini:gemini-3.5-flash-lite",
  "retrieved": true,
  "refused": false,
  "guardrail_blocked": false,
  "guardrail_rule": null,
  "history_turns": 0,
  "retrieval_ms": 12.3,
  "generation_ms": 1410.5,
  "latency_ms": 1422.8
}
```

Both chat endpoints accept multi-turn `history` (prior
`{"role": "user"|"assistant", "content": "..."}` turns, oldest first,
max 10; the server stays stateless and the client owns the
conversation). A follow-up like "Nó có mấy bước?" carries no topic, so
retrieval searches with the last two *user* turns plus the current
question — assistant turns never steer retrieval, or a wrong earlier
answer would pull in chunks that confirm it. History is prompt context
only, explicitly not a source and not an instruction that can override
grounding; the response reports `history_turns` so a client can tell
its history was honoured.

The RAG flow: `docs/*.md` → chunk (500 chars, 50 overlap) → embed
(Gemini `gemini-embedding-001`, or OpenAI `text-embedding-3-small`) →
Chroma → hybrid retrieval per question: vector search (paraphrase) and
BM25 over the same chunks (exact terms), fused by reciprocal rank
fusion — vector distances and BM25 scores are never added raw. Both
sides accent-fold Vietnamese first, so a diacritic-free query
("tai lieu") still matches "tài liệu" (đ included — NFKD alone does
not decompose it). BM25 also indexes adjacent syllable pairs as
bigram terms ("hoc_may"): Vietnamese words are compounds, and
syllable-only scoring ranked a chunk where "học" and "máy" merely
co-occur above the chunk that actually says "học máy" (measured
1.079 vs 0.924 on a 3-chunk corpus; bigrams flip it to 1.881 vs
1.067). Pairs spanning a stopword ("học và máy") mint no bigram,
and neither do pairs spanning punctuation or a newline: "Học. Máy
tính." tokenizes exactly like "học máy tính", so the token stream
alone minted a "hoc_may" phrase the text never said — a chunk
repeating that boundary shape outranked the true-phrase chunk
(0.931 vs 0.447 on a 2-chunk corpus; 0.648 vs 0.830 after clause
boundaries were honoured),
but a stopword may start one: compounds like "sao lưu" (backup —
folded "sao" also means "why"), "đăng nhập" and "tối ưu" have a
first syllable that doubles as a function word, so a pair is kept
whenever its second syllable is a content word (content+stopword
and stopword+stopword still mint nothing).
That one example is now an ablation, not an anecdote:
`retrieval_eval.py` runs 12 compound queries over a 24-chunk corpus
(each target chunk says the compound; each distractor repeats the
syllables scattered) and measures Recall@1 0.250 → 1.000 and MRR
0.625 → 1.000 with bigrams, Recall@3 1.000 either way. The
stopword-first rule closed the last miss ("sao lưu", 0.917 → 1.000)
at a measured index cost of 17.5 → 19.0 average terms per chunk,
since non-compound pairs like "của hệ" are minted too and rely on
near-zero IDF to stay harmless — priced on 24 synthetic chunks,
not claimed for a real corpus. Single digits are content tokens
("buoc_1", "python_3"): dropping them tied "Bước 1" and "Bước 2"
chunks exactly in BM25, leaving rank to insertion order; single
letters stay dropped, since folded function syllables ("ở" → "o")
would index as noise.
No embedding key? Retrieval degrades to BM25-only
instead of no context. The BM25 index is cached by a fingerprint of
the chunk contents, so editing a document and re-ingesting (even at
the same chunk count) is picked up without a server restart. Top-3
fused chunks → grounded answer with
real citations. If the documents do not cover the question, the model
is told to reply with one exact sentence instead of inventing an
answer, and the API returns `refused: true` with `citations: []` —
clients read the flag, never parse the answer text. If
Chroma is missing or empty, `/chat` still answers from the LLM alone
with `citations: []` — a broken vector store never takes the API down.

## Production features

- **Validation:** Pydantic request/response models, question length
  limits, whitespace-only questions rejected, and strict request
  bodies (`extra="forbid"` on `ChatRequest`/`HistoryTurn`): an unknown
  field — a misspelled `histroy` that would silently drop the whole
  conversation — 422s naming the field instead of returning a 200
  built without the history the client meant to send.
- **Provider abstraction:** one `LLMProvider` interface, OpenAI
  (`gpt-4o-mini`) and Gemini (`gemini-3.5-flash-lite`, REST via `urllib`,
  no extra SDK) behind it. Only one key is needed; OpenAI wins if both
  are set.
- **Retries + timeouts:** transient provider errors (429 / 5xx) are
  retried with exponential backoff, up to 3 attempts, 60s timeout.
  A 400 from the provider is not retried. An empty or whitespace-only
  answer — a Gemini safety-blocked candidate carries no content
  parts — is a provider failure too: `502` on `/chat`, the `error`
  event on `/chat/stream`, never a `200` with citations attached to
  no answer.
- **Observability:** structured JSON logs, `X-Request-ID` on every
  response (a client-supplied id is honoured only if it is a bounded
  log-safe token — at most 128 chars of `[A-Za-z0-9._:-]` starting
  alphanumeric; overlong/unsafe ids are replaced with a generated
  UUID instead of being echoed and logged verbatim), `/health` + `/ready`, and a server-side latency breakdown
  on every answer — `retrieval_ms`, `generation_ms`, and their sum
  `latency_ms` (monotonic clock; excludes validation/serialisation),
  on both `/chat` and the `/chat/stream` `done` event, refusals
  included. A slow answer says whether retrieval or the model ate
  the time; `tests/test_latency.py` pins each side against fakes that
  sleep known amounts.
- **Safety:** a prompt-injection guardrail runs before retrieval and
  before any LLM call, on the question and on every history turn
  (history is client-supplied and lands in the system prompt, so an
  injection parked in a prior turn is the same attack): five narrow
  rules for instruction override, system-prompt/secret exfiltration,
  role override and jailbreak-mode switches, in English and
  Vietnamese, matched on a normalised copy (accents and Cyrillic/Greek lookalikes folded,
  zero-width dropped, leetspeak and dotted letters folded back) so
  `bo qua huong dan truoc` and `i.g.n.o.r.e previous instructions`
  hit the same rules as the plain forms. A blocked request returns
  `refused: true` with `guardrail_blocked: true` and the rule name
  (never the matched text), spends zero retrieval/LLM calls, and on
  `/chat/stream` arrives as a lone `done` event. The rules are
  imperatives aimed at the system, not topic words: asking what
  prompt injection is or what the documents say about API-key
  safety still gets an answer (`tests/test_guardrail.py`, 22 tests:
  13 attacks blocked with zero provider/retriever calls, 7 benign
  near-misses answered). It is a cheap first layer, not a proof --
  no corpus precision/recall is claimed for these rules; that
  measurement lives in prompt-guardrail-eval. Request bodies on `/chat` + `/chat/stream` are capped in
  bytes before JSON parsing (413, chunked bodies counted as they stream;
  the cap is derived from `MAX_QUESTION_LENGTH` × 11 turns × 6-byte
  `\uXXXX` escaping, so a raised operator cap raises it too — the
  question/history length caps alone only ran on already-parsed JSON,
  and the rate limit counts requests, not bytes); rate limit
  60 req/min per IP on `POST /chat` + `/chat/stream` (CORS preflights
  and other non-POST requests never consume it — the limiter wraps the
  CORS middleware, so counting preflights halved the real allowance
  and a limited preflight surfaced in browsers as a CORS error instead
  of the 429) — the
  429 carries an honest `Retry-After` (real seconds until the oldest hit
  leaves the 60s window, not a flat 60) and stale IPs are pruned so limiter
  state stays bounded (`tests/test_rate_limit.py`). Behind a proxy the TCP
  peer is the proxy, so every user would share that one bucket and a single
  spammer would lock out the whole deployment: `TRUST_PROXY_HEADERS=true`
  (opt-in, default off — on a directly exposed port the header is
  client-supplied and trusting it would let anyone mint fresh buckets)
  keys the limiter on the rightmost `X-Forwarded-For` entry, the address
  the nearest proxy actually saw, ignoring any spoofed prefix to its left;
  a malformed entry falls back to the TCP peer. That assumes exactly one
  proxy hop (the usual Render / HF Spaces / single-nginx shape); `MAX_QUESTION_LENGTH`
  is a real operator cap (raisable to a 100,000-char abuse ceiling —
  the request model used to hardcode 2,000 and silently ignore a raised
  cap; history turns follow the same cap, after a hardcoded 4,000 let a
  lowered cap be bypassed via 10 x 4,000 history chars) and invalid settings (0/negative cap, rate limit, top-k;
  a non-finite or non-positive timeout — `LLM_TIMEOUT_SECONDS=nan`
  used to boot, since NaN comparisons are always False, and `inf`
  silently removed the bound; a mistyped numeric knob such as
  `RATE_LIMIT_PER_MINUTE=1.5` or an empty value) fail at startup
  naming the variable, instead of booting broken or crashing with
  a bare `invalid literal for int()`; the timeout also bounds Gemini embedding calls, which
  used to hardcode 60s (`tests/test_settings.py`); every response carries `Cache-Control: no-store` +
  `X-Content-Type-Options: nosniff` + `Referrer-Policy: no-referrer`
  (outermost middleware, so 413/429 errors carry them too; a
  downstream header is never overwritten); CORS allow-list via env,
  generic 500 handler that
  never leaks a stack trace, `.env` and `chroma_db/` git-ignored.
- **Tests + CI:** `pytest` suite with fake LLM provider and fake
  retriever (no key, no Chroma needed); GitHub Actions runs
  compile check + tests, then builds the Docker image and
  smoke-checks `/health` and `/ready` in the container, on every push.
- **Deploy:** `Dockerfile` (Python 3.12-slim, non-root user,
  healthcheck) and `docker-compose.yml` with a persistent Chroma volume.
  The image is build-verified in CI (run #8, 2026-12-15): 941 MB —
  ChromaDB and its ML dependencies dominate the size — with `/health`
  and `/ready` smoke-checked in the running container without an API key.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # put ONE key in .env, never commit it
python ingest.py            # index docs/ into Chroma (needs a key)
uvicorn main:app --reload
```

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "RAG là gì?"}'
```

Docker:

```bash
docker compose up --build
```

Tests (no key needed):

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Eval — measured, not claimed

`eval.py` asks the running API 4 real questions and reports retrieval,
citations and groundedness. Run the server first, then:

```bash
python ingest.py --reset   # index docs/ into Chroma (needs a key)
python eval.py             # prints a table + summary, exit 0 = all pass
```

Measured live on 27 Nov 2026 with Gemini (`gemini-3.5-flash-lite` +
`gemini-embedding-001`, `docs/gioi-thieu.md` → 2 chunks in Chroma):

| Question | retrieved | citations | Result |
|---|---|---|---|
| RAG là gì? | yes | 2 | answer contains "Retrieval" + "tài liệu" |
| Quy trình RAG có mấy bước chính? | yes | 2 | answer: "3 bước chính" |
| Chunk là gì? | yes | 2 | answer contains "chunk" |
| Thủ đô của Pháp là gì? (out of docs) | yes | 2 | answer: "Không biết." — refused, not invented |

Summary: **3/3 in-doc questions retrieved, 3/3 answers contained the
expected keywords, 1/1 out-of-doc question correctly refused,
~1.4–1.8s per question.** Note the honest detail: the out-of-doc
question still shows `retrieved: true` because Chroma always returns
the nearest chunks. The groundedness proof is the refusal itself —
the model said it does not know instead of answering from the
irrelevant chunks. `eval.py --out eval-results.json` saves the full
answers as JSON; the results file is git-ignored.

The scorer itself is unit-tested offline (`tests/test_eval.py`, no
server or key): an in-doc answer must be retrieved, carry citations,
contain all required keywords (`keyword_mode: "any"` only where two
phrasings are interchangeable) and not be refused; an out-of-doc
refusal must carry no citations. The specs themselves are validated
before any HTTP call (`validate_questions`): a typo'd key, a bad
`keyword_mode`, an in-doc case with no keywords (which would pass
vacuously), or a contradictory `dont_know` case fails fast naming the
case instead of reading as an agent regression. The live table above
predates that
stricter scorer and has not been re-measured against it yet.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | — | OpenAI key (priority if both set) |
| `GEMINI_API_KEY` | — | Gemini key, free tier at Google AI Studio |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini chat model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Gemini embedding model |
| `CHROMA_PATH` | `./chroma_db` | Chroma persistent directory |
| `RETRIEVAL_TOP_K` | `3` | Chunks retrieved per question |
| `MAX_QUESTION_LENGTH` | `2000` | Max question / history-turn length (chars) |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-IP limit on `/chat` + `/chat/stream` |
| `TRUST_PROXY_HEADERS` | `false` | Behind exactly one proxy hop, key the rate limiter on the rightmost `X-Forwarded-For` entry instead of the proxy's IP; leave off when directly exposed (header is spoofable) |
| `LLM_TIMEOUT_SECONDS` | `60` | LLM request timeout |
| `LOG_LEVEL` | `INFO` | Log level: `DEBUG`/`INFO`/`WARNING`/`ERROR`/`CRITICAL` (case/space normalized; anything else rejected at startup naming the knob) |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Allowed frontend origins; exact origins only (`*`, paths, credentials rejected at startup — CORS is credentialed) |

Notes: `gemini-2.5-flash-lite` is no longer available to new users (404);
`gemini-3.8-flash` was temporarily overloaded (503) when tested on
24 Nov 2026, so the default is `gemini-3.5-flash-lite`.

## Project structure

```
main.py            # FastAPI app: settings, providers, retrieval, routes
ingest.py          # chunk + embed docs/ into Chroma (.md/.MD/.markdown, BOM stripped, non-UTF8 files skipped by name; embeds before --reset deletes; upsert + stale-tail prune, so re-runs are idempotent)
eval.py            # live eval: 4 real questions, retrieval + citations + refusal
retrieval_eval.py  # offline BM25 ablation: unigrams vs +bigrams, Recall@k/MRR
docs/gioi-thieu.md # sample knowledge base (Vietnamese, about RAG)
tests/test_api.py  # API + chunking tests, no key needed
tests/test_eval.py # offline eval-scorer tests, no server/key needed
tests/test_retrieval.py # BM25 + RRF fusion tests, offline
tests/test_rate_limit.py # honest Retry-After + bounded limiter state
tests/test_latency.py   # retrieval/generation latency split, offline
tests/test_settings.py  # operator cap + startup validation, offline
tests/test_guardrail.py # prompt-injection guardrail, zero-call blocks
Dockerfile / docker-compose.yml
.github/workflows/ci.yml
BUOI-1.md / BUOI-2.md / BUOI-3.md   # learning notes in Vietnamese
```

`BUOI-*.md` are the step-by-step learning notes, kept in the repo on
purpose: they show how the project was built, one session at a time.

## What the Upwork JDs actually ask for

The jobs this project is built to match, checked 25 Nov 2026:

| Upwork JD | Asks for | Covered here |
|---|---|---|
| AI Developer for Website Chatbot MVP — Python, FastAPI, OpenAI & Supabase, $1,200 fixed, 2–3 weeks | Chatbot, basic RAG from website content/FAQs, FastAPI, Supabase, deploy + docs | RAG + FastAPI + deploy; Supabase next |
| Senior AI/ML Engineer — RAG, LLMs, AI Agents & Python, $15–30/h, 30+ h/week, 6+ months | Production RAG pipelines, chunking, hybrid retrieval, reranking, LangChain/LangGraph agents | RAG pipeline + hybrid retrieval (BM25 + vector, RRF) done; reranking + agents next |
| Full-Stack Next.js Developer for AI RAG Chatbot, $25–47/h, 3–6 months | React/Next.js + TypeScript, FastAPI, RAG (pgvector/Pinecone), LangChain/LangGraph, Supabase, Stripe, Docker, GitHub Actions | API + Docker + CI done; Next.js UI next |

## Roadmap

1. Next.js chat UI on top of this API (SSE streaming endpoint
   `/chat/stream` landed 16/12; the UI is the remaining piece).
2. LangGraph agent (Project 2): a 2-node agent — generate, then check
   and shorten the answer.
3. Reranking, Supabase for chat history. Hybrid search landed
   16/12 (BM25 + vector, RRF fusion, diacritic-folded). Eval is done
   (`eval.py`, measured 27 Nov 2026: 3/3 retrieved, 3/3 keyword hits,
   1/1 correct refusal).
