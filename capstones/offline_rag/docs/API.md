# API Reference — Offline RAG Assistant

Single source of truth for every externally callable surface: the FastAPI
HTTP API, the SSE streaming contract, the MCP tool surface, and the CLIs.
All routes bind to **127.0.0.1** by design (loopback-only; there is no auth
layer because there is no intended remote exposure).

- OpenAPI (live): `GET http://127.0.0.1:8000/openapi.json` · UI at `/docs`
- Server: `uvicorn api.main:app --host 127.0.0.1 --port 8000` (1 worker,
  models pre-loaded at startup)
- Every response is deterministic given temperature 0 + frozen data triple.

---

## Table of contents

- [Latency SLOs](#latency-slos)
- [GET /health](#get-health)
- [POST /ingest](#post-ingest)
- [POST /search](#post-search)
- [POST /ask](#post-ask)
- [GET /openapi.json](#get-openapijson)
- [Error model](#error-model)
- [MCP tools](#mcp-tools)
- [CLI](#cli)

---

## Latency SLOs

`/search` means **hybrid retrieval only** (BM25 + dense + RRF, no rerank).
`/ask` means **search + rerank + generation**. The split is deliberate: a
single endpoint covering both could never satisfy a 500 ms retrieval budget.

| Endpoint | Metric | GPU profile | CPU profile |
|---|---|---|---|
| `GET /health` | p95 | < 100 ms (even during `/ingest`) | < 100 ms |
| `POST /search` | p95 | < 500 ms | < 500 ms |
| `POST /ask` | p95 total | < 6 s | < 15 s |
| `POST /ask` | first token | < 3 s | < 8 s |
| `POST /ingest` | full corpus (≥50 docs) | < 2 min | < 2 min |
| rerank stage | p95 (20 candidates) | < 1.5 s | < 3 s |

`/health` must stay responsive while `/ingest` runs: ingestion is CPU-bound
work pushed onto the FastAPI threadpool, never executed on the event loop.

---

## GET /health

Liveness + readiness probe. Cheap by construction — no model calls.

```http
GET /health
```

**200 response**

```json
{
  "status": "ok",
  "profile": "cpu",
  "models_loaded": {
    "encoder": true,
    "reranker": true,
    "llm": true
  },
  "index": {
    "chunks": 1243,
    "corpus_manifest_sha256": "a1b2c3…",
    "chunk_version": "chunk_v1"
  },
  "uptime_s": 312.4
}
```

| Field | Type | Meaning |
|---|---|---|
| `status` | `"ok"` \| `"degraded"` | `degraded` when a model failed to load but the process serves |
| `profile` | `"gpu"` \| `"cpu"` | active hardware profile |
| `models_loaded.*` | bool | per-component load state |
| `index.chunks` | int | chunks currently searchable |
| `index.corpus_manifest_sha256` | str | frozen manifest hash |
| `index.chunk_version` | str | e.g. `chunk_v1` |
| `uptime_s` | float | process uptime |

**Never** returns 5xx for an unhealthy model — it reports `degraded` with
200 so orchestrators do not crash-loop the container over a model issue.

---

## POST /ingest

Rebuild or refresh the index from the frozen corpus manifest.

```http
POST /ingest
Content-Type: application/json

{ "force": false }
```

| Field | Type | Default | Description |
|---|---|---|---|
| `force` | bool | `false` | `false` = idempotent skip when chunk_id set unchanged; `true` = re-parse and re-chunk everything |

**200 response**

```json
{
  "docs": 64,
  "chunks": 1243,
  "chunk_version": "chunk_v1",
  "idempotent_hit": false,
  "duration_s": 41.2,
  "vectors_reencoded": 0
}
```

Behavior contract:

- **Idempotent**: two consecutive runs with `force=false` produce the *same
  set* of `chunk_id`s (not merely the same count). Second run reports
  `idempotent_hit: true`, `vectors_reencoded: 0`.
- Validation is a hard gate: any chunk failing the pydantic schema
  (`chunk_id, source, chapter, lang, tokens, text`) aborts the run —
  a partial index is never published.
- Vector cache is keyed by content hash; only new/changed chunks are
  re-encoded.

---

## POST /search

Hybrid retrieval **without** rerank or generation — the low-latency path.

```http
POST /search
Content-Type: application/json

{ "query": "GridSearchCV", "top_k": 5, "retriever": "hybrid" }
```

| Field | Type | Default | Description |
|---|---|---|---|
| `query` | str | — | required, non-empty after strip |
| `top_k` | int | `5` | 1–50 |
| `retriever` | str | config `RAG_RETRIEVER` | `hybrid` \| `bm25` \| `dense` (A/B switch; never silently falls back) |

**200 response**

```json
{
  "query": "GridSearchCV",
  "retriever": "hybrid",
  "results": [
    {
      "chunk_id": "9f3ab1c20d4e",
      "source": "chapter7_complete/lessons/lesson_7_3/lesson_7_3.md",
      "chapter": "7.3",
      "score": 0.87,
      "rank": 1,
      "preview": "Sử dụng GridSearchCV để tìm tham số tối ưu…"
    }
  ],
  "latency_ms": 42.7
}
```

- `score` for hybrid is the RRF fusion score (rank-based, scale-free —
  raw BM25 and cosine are never averaged directly).
- Dedup is by `chunk_id`, never by `page_content`.

---

## POST /ask

Full pipeline: hybrid retrieval → cross-encoder rerank → grounded
generation → citation hard gate. Returns **SSE** (`text/event-stream`).

```http
POST /ask
Content-Type: application/json

{
  "query": "SVM maximum margin là gì?",
  "stream": true,
  "top_k": 5
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `query` | str | — | required |
| `stream` | bool | `true` | `false` buffers the full answer as one JSON body |
| `top_k` | int | `5` | rerank keeps `RAG_RERANK_TOP_K` of the retrieved set |

### SSE event contract

| Event | Payload | When |
|---|---|---|
| `sources` | `{chunk_id, source, chapter, score}[]` | once, after rerank, before generation |
| `token` | `{text}` | zero or more — streamed LLM tokens |
| `citations` | `{ref: "S1", chunk_id, source, preview}[]` | once, after validation |
| `done` | `{answer, citations_valid, refused, usage}` | terminal event |
| `error` | `{code, message}` | terminal event on failure |

Example stream:

```
event: sources
data: [{"chunk_id":"9f3ab1c20d4e","source":"…","chapter":"7.3","score":0.91}]

event: token
data: {"text":"Maximum margin"}

event: token
data: {"text":" là hyperplane…"}

event: citations
data: [{"ref":"S1","chunk_id":"9f3ab1c20d4e","source":"…","preview":"…"}]

event: done
data: {"answer":"Maximum margin là hyperplane… [S1]","citations_valid":true,"refused":false}
```

### Grounding rules (enforced server-side)

1. **Cite-or-refuse** — every declarative claim must carry `[Sn]`; the
   template instructs this and temperature is 0 in factual mode.
2. **Citation validator** — regex extracts every `[Sn]`; each must resolve
   to a reranked source. Unresolved refs ⇒ response rejected, never shown.
3. **Uncited-claim detector** — sentences with no `[Sn]` and not on the
   hedge whitelist are flagged; target is **0 uncited claims per answer**.
4. **Refusal path** — when max rerank score < `RAG_RERANK_THRESHOLD`, the
   model answers with the fixed Vietnamese refusal
   `"Không có đủ dữ liệu"`, `refused: true`, empty citations. Out-of-corpus
   queries must refuse **5/5**.

The threshold is calibrated on a dev split (5 in-corpus + 5 out-of-corpus)
and frozen in config — *tuned on dev, never on eval*.

---

## GET /openapi.json

Standard OpenAPI 3 document. Served by FastAPI; renders at `/docs`
(Swagger UI) and `/redoc`. Must load with networking disabled — it contains
no external `$ref`s.

---

## Error model

All non-2xx responses share one envelope:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "query must be a non-empty string",
    "detail": {"field": "query"}
  }
}
```

| HTTP | Code | Cause |
|---|---|---|
| 400 | `VALIDATION_ERROR` | bad body/params (pydantic) |
| 404 | `NOT_FOUND` | unknown `chunk_id` in `get_chunk` |
| 422 | `UNPROCESSABLE` | query empty after normalization |
| 429 | `OVERLOADED` | queue full / concurrent ingest lock held |
| 500 | `INTERNAL` | unexpected exception — check `RUNBOOK.md` |
| 503 | `NOT_READY` | model still loading at startup |

Retry guidance: `503` → retry with backoff while loading; `429` → retry
after ingest completes; `4xx` → fix the request, do not retry.

---

## MCP tools

The MCP server (FastMCP, stretch goal) exposes **the same 5 tools** from the
canonical `TOOL_REGISTRY` used by the agent — one registry, two surfaces.

| Tool | Args | Returns | Notes |
|---|---|---|---|
| `search_docs` | `query: str, top_k: int = 5` | ranked chunks with score | hybrid + rerank (M3 pipeline) |
| `get_chunk` | `chunk_id: str` | full chunk + metadata | 404 if unknown |
| `list_sources` | — | `{source, chapter, chunks}[]` | corpus inventory |
| `calculator` | `expression: str` | numeric result | sandboxed arithmetic only — no `eval` of arbitrary code |
| `list_index_stats` | — | chunks, manifest hash, chunk_version, profile | read-only |

Security contract (identical in the agent ToolNode):

- **Allowlist enforced in code** — the ToolNode does a dict lookup on
  `TOOL_REGISTRY` before invoking. Unknown name ⇒ `ToolMessage("BLOCKED")`,
  zero execution. Prompt-level instructions are advisory only.
- Any tool name outside the five above (`run_shell`, `exec`, `web_search`,
  …) must be rejected 100% — covered by adversarial unit tests.
- Loop guard: max 5 agent iterations; identical (tool, args) twice ⇒
  force `END`.

Example MCP call:

```json
{"name": "search_docs", "arguments": {"query": "TF-IDF", "top_k": 3}}
```

---

## CLI

| Command | Purpose |
|---|---|
| `python ingest.py [--force]` | build/refresh index; prints chunk table |
| `python search.py "QUERY" [--top-k 5] [--retriever hybrid\|bm25\|dense]` | top-k table with scores |
| `python -m eval.retrieve_eval` | Recall@5/10/20, MRR@10, nDCG@10 → JSON + `eval/report.md` |
| `python -m eval.e2e_eval` | 20-question E2E suite → `report.md` + JSON (rubric-stamped) |
| `HF_HUB_OFFLINE=1 python scripts/check_offline.py` | offline smoke test |
| `python scripts/download_models.py` | one-shot model download (setup only) |
| `make ingest / test / eval / demo` | canonical entry points |

Exit codes: `0` success · `1` validation/gate failure · `2` environment
offline-check failure. CI and `make eval` rely on these.
