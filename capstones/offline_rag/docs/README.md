# Offline RAG Assistant — Documentation

**Fully offline Retrieval-Augmented Generation assistant** over a local corpus
(AIBook markdown chapters + Hands-On LLM chapter 8 documents). No API keys,
no network calls at runtime, runs on a Quadro T1200 4GB (GPU profile) or
CPU-only (fallback profile).

> **Offline is an exit criterion from day 0**, not a nice-to-have: every model,
> tokenizer, and dictionary is pre-downloaded, and `HF_HUB_OFFLINE=1` is
> enforced during smoke tests.

---

## Table of contents

- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Quickstart](#quickstart)
- [Configuration (environment variables)](#configuration-environment-variables)
- [Data freeze policy](#data-freeze-policy)
- [Milestone overview](#milestone-overview)
- [Further documentation](#further-documentation)

---

## Architecture

```mermaid
flowchart TB
    subgraph Offline data plane
        CORPUS["Corpus<br/>AIBook markdown + handsonllm docs<br/>(corpus_manifest.txt, sha256-frozen)"]
        MANIFEST["corpus_manifest.txt<br/>include/exclude + sha256"]
    end

    subgraph Ingestion["Ingestion (M1)"]
        LOADER["Loader: markdown / CSV parser"]
        CHUNKER["Chunker chunk_v1<br/>RecursiveCharacterTextSplitter<br/>tiktoken ~400–500 tok, 15–20% overlap"]
        VALIDATOR["Pydantic schema gate<br/>{chunk_id, source, chapter, lang, tokens, text}"]
        CHUNKS[("chunks.jsonl<br/>chunk_id = sha256(src+content)[:12]")]
        CORPUS --> LOADER --> CHUNKER --> VALIDATOR --> CHUNKS
        MANIFEST -.-> LOADER
    end

    subgraph Retrieval["Retrieval (M1–M2)"]
        BM25["BM25Retriever<br/>underthesea vi tokenizer<br/>fallback: lowercase+bigram"]
        DENSE["Dense retriever<br/>multilingual-e5-small<br/>query:/passage: prefix + L2 norm<br/>FAISS IndexFlatIP"]
        CACHE[("Vector cache<br/>embeddings/*/vectors.npy<br/>keyed by content hash")]
        RRF["Hybrid fusion<br/>RRF k=60, dedup by chunk_id"]
        BM25 --> RRF
        DENSE --> RRF
        CACHE -.-> DENSE
        CHUNKS --> BM25
        CHUNKS --> DENSE
    end

    subgraph Rerank["Rerank (M3)"]
        RERANKER["Cross-encoder<br/>BAAI/bge-reranker-v2-m3<br/>top-20 → top-5<br/>score threshold = no-evidence"]
        RRF --> RERANKER
    end

    subgraph Generation["Grounded generation (M3)"]
        PROMPT["prompt.py<br/>grounded [S1..Sn] template<br/>cite-every-claim, temp=0<br/>refusal: 'Không có đủ dữ liệu'"]
        LLM["llama.cpp GGUF<br/>Qwen2.5-1.5B-Instruct Q4_K_M<br/>n_gpu_layers knob (0 = CPU)"]
        CITE["citations.py<br/>1. regex [Sn] resolve validator<br/>2. uncited-claim detector<br/>HARD GATE before display"]
        RERANKER --> PROMPT --> LLM --> CITE
    end

    subgraph Agent["ReAct agent (M4)"]
        GRAPH["LangGraph StateGraph<br/>START → llm_call → should_continue<br/>→ tool_node → loop → END<br/>max 5 iterations + loop detection"]
        REGISTRY["TOOL_REGISTRY allowlist<br/>enforced in ToolNode code<br/>search_docs · get_chunk<br/>list_sources · calculator<br/>list_index_stats"]
        GRAPH --> REGISTRY
        CITE -.->|"search_docs"| GRAPH
    end

    subgraph Serving["Serving (M5)"]
        API["FastAPI 127.0.0.1 · uvicorn 1 worker<br/>POST /ingest · POST /search · POST /ask (SSE)<br/>GET /health · GET /openapi.json"]
        MCP["MCP server (FastMCP, stretch)<br/>same 5 tools"]
        UI["Gradio chat UI<br/>source cards"]
        API --> GRAPH
        MCP --> REGISTRY
        API --> UI
    end

    subgraph Eval["Evaluation"]
        RE["retrieve_eval.py<br/>Recall@5/10/20 · MRR@10 · nDCG@10<br/>qrels_retrieval.json only"]
        GE["generation_eval<br/>gold keywords + citation resolve<br/>refusal set separate"]
        E2E["e2e_eval.py<br/>20 fixed questions, deterministic rubric"]
        RERANKER -.-> RE
        CITE -.-> GE
        API -.-> E2E
    end

    style CORPUS fill:#e8f4e8
    style CHUNKS fill:#e8f4e8
    style CACHE fill:#e8f4e8
```

### Design principles

1. **Offline guarantee** — pre-download all models in M0, then run with
   `HF_HUB_OFFLINE=1`; `scripts/check_offline.py` asserts zero network
   sockets before any pipeline work starts.
2. **Dual hardware profile** — every latency/VRAM criterion has a GPU *and*
   a CPU branch (`nvidia-smi` may fail; CPU profile is a valid exit path).
3. **Frozen data triple** — `corpus_manifest.txt` + `chunk_v1` + qrels
   hashes; all metrics M2–M5 are only comparable while these are unchanged.
4. **Hard gates over spot-checks** — citation validator, uncited-claim
   detector, tool allowlist in code, and golden rubrics are automated.
5. **One config source** — `config.py` (pydantic-settings) is the single
   place for paths, model names, RRF k, thresholds, and profile selection.

---

## Repository layout

```
capstones/offline_rag/
├── docs/                    # ← this directory
│   ├── README.md            # architecture + setup (this file)
│   ├── API.md               # HTTP, MCP, and CLI reference
│   ├── RUNBOOK.md           # operations, troubleshooting, common issues
│   ├── POSTMORTEM_TEMPLATE.md
│   ├── validate_docs.py     # docs completeness checker
│   ├── tests/               # unit tests for the checker
│   └── requirements.txt
├── api/                     # FastAPI app, MCP server, Gradio UI
├── core/                    # config, ingestion, retrieval, rerank, gen, agent
├── eval/                    # retrieval / generation / e2e evaluation
├── docker/                  # containerization
├── k8s/                     # (optional) manifests
├── data/                    # corpus_manifest.txt, chunks.jsonl, qrels, refusal set
├── embeddings/              # vector cache (npy + content-hash map)
├── models/                  # pre-downloaded HF + GGUF weights
├── scripts/                 # download_models.py, check_offline.py, demo.sh
├── config.py                # single pydantic-settings config
├── Makefile                 # make ingest / test / eval / demo
├── requirements.txt         # pinned runtime dependencies
└── pyproject.toml           # black + ruff configuration
```

> Component ownership: `docs/` is maintained by the **rag_docs** component.
> Endpoints and tools below follow the frozen capstone plan
> (`capstone_plans/offline_rag_assistant.md`); if implementation drifts,
> update `API.md` in the same PR as the code change.

---

## Setup

### Prerequisites

| Requirement | Minimum | Notes |
|---|---|---|
| Python | 3.10+ | 3.11 recommended |
| Disk free | ≥ 5 GB | models ≈ 1.5 GB total; disk has been ~98% full — check first |
| RAM | ≥ 8 GB | real OOMs here are usually RAM, not VRAM |
| GPU (optional) | NVIDIA, any VRAM | Quadro T1200 4GB profile; CPU profile is fully supported |
| Network | only during setup | runtime is airplane-mode clean |

### Step 1 — Create the environment

```bash
cd capstones/offline_rag
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2 — Pre-download models (once, while online)

```bash
# verify free disk first
df -h .

python scripts/download_models.py
# installs into ./models/:
#   intfloat/multilingual-e5-small          (~120 MB)
#   BAAI/bge-reranker-v2-m3                 (~110 MB)
#   Qwen2.5-1.5B-Instruct GGUF Q4_K_M       (~1.1 GB)
#   fallback: Phi-3-mini GGUF
```

Also pre-cache the Vietnamese tokenizer data (first run of `underthesea`
downloads a dictionary — this would fail in airplane mode later):

```bash
python -c "from underthesea import word_tokenize; print(word_tokenize('kiểm thử', format='text'))"
```

### Step 3 — Offline smoke test

```bash
HF_HUB_OFFLINE=1 python scripts/check_offline.py
```

Expected: a table of `model path | size | loaded OK | offline OK`, exit code
0, and **zero network sockets** opened during the run. Re-running must not
re-download anything.

### Step 4 — Hardware profile

```bash
nvidia-smi || echo "GPU unavailable -> CPU profile"
```

The detected profile (`gpu` or `cpu`) is written into `config.py` together
with its latency targets (see [API.md — Latency SLOs](API.md#latency-slos)).
A failing `nvidia-smi` is a known state on this machine — it does **not**
block any milestone.

### Step 5 — Ingest the corpus

```bash
make ingest          # == python ingest.py
```

Produces `data/chunks.jsonl` (idempotent — re-running yields the *same set*
of `chunk_id`s, not merely the same count).

### Step 6 — Run tests

```bash
make test            # == pytest -q   (fully offline)
```

### Step 7 — Start the API

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
# or: make serve
```

Open `http://127.0.0.1:8000/docs` for the interactive OpenAPI UI.

---

## Quickstart

```bash
# 1. Lexical-only search (no ML models)
python search.py "overfitting"

# 2. Hybrid retrieval endpoint (BM25 + dense + RRF, no rerank)
curl -s http://127.0.0.1:8000/search -H 'Content-Type: application/json' \
  -d '{"query": "GridSearchCV", "top_k": 5}'

# 3. Full grounded answer (rerank + generate + citation gate), SSE stream
curl -N http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"query": "SVM maximum margin là gì?"}'

# 4. Health (must stay < 100 ms even while /ingest is running)
curl -s http://127.0.0.1:8000/health

# 5. Reproduce every headline number offline
make eval
```

---

## Configuration (environment variables)

All runtime knobs resolve through `config.py` (pydantic-settings). The table
below lists the environment variables that override defaults — nothing else
should be configured ad hoc.

| Variable | Default | Purpose |
|---|---|---|
| `RAG_PROFILE` | auto (`gpu`/`cpu`) | Hardware profile driving latency targets |
| `RAG_DATA_DIR` | `./data` | Corpus, chunks, qrels location |
| `RAG_MODELS_DIR` | `./models` | Pre-downloaded model weights |
| `RAG_EMBEDDINGS_DIR` | `./embeddings` | Vector cache directory |
| `RAG_CHUNK_SIZE` | `450` | Tokens per chunk (`chunk_v1`) |
| `RAG_CHUNK_OVERLAP` | `0.18` | Overlap ratio (15–20%) |
| `RAG_RRF_K` | `60` | RRF fusion constant (sweep {20,60,120} in contingency) |
| `RAG_RETRIEVER` | `hybrid` | `hybrid` \| `bm25` \| `dense` (A/B switch) |
| `RAG_RERANK_TOP_K` | `5` | Candidates kept after cross-encoder |
| `RAG_RERANK_THRESHOLD` | calibrated | Below → "no evidence" path |
| `RAG_MAX_AGENT_ITERATIONS` | `5` | Hard cap on ReAct loop |
| `RAG_HOST` | `127.0.0.1` | Bind address (loopback only by design) |
| `RAG_PORT` | `8000` | API port |
| `RAG_LLM_GPU_LAYERS` | auto | `n_gpu_layers` for llama.cpp; `0` = CPU |
| `HF_HOME` | `./models/hf` | HuggingFace cache root (local) |
| `HF_HUB_OFFLINE` | `1` in prod | Refuse any hub network access |
| `TRANSFORMERS_OFFLINE` | `1` in prod | Same, for transformers loader |

Set them in `.env` (loaded automatically) or inline:

```bash
HF_HUB_OFFLINE=1 RAG_PROFILE=cpu make eval
```

---

## Data freeze policy

Three artifacts are **frozen** from M0–M1 onward. Every metric reported from
M2–M5 must reference their hashes (the eval reporter stamps them into
`eval/report.md`):

1. **`data/corpus_manifest.txt`** — include/exclude list + sha256 per file.
2. **`chunk_v1`** — chunker version + the resulting `chunk_id` set
   (`chunk_id = sha256(source + content)[:12]`).
3. **`data/qrels_retrieval.json` + `data/refusal_set.json`** — frozen hashes.

Rules:

- Changing chunking ⇒ bump `chunk_v1 → chunk_v2` **deliberately**, re-ingest,
  and re-validate every qrel. Silent re-chunking invalidates all vectors and
  makes cross-milestone numbers incomparable.
- Retrieval metrics run **only** on `qrels_retrieval.json`.
  `refusal_set.json` (5 out-of-corpus queries) **never** enters Recall/nDCG.
- Gold annotations (generation keywords, E2E rubric) are written **before**
  running the eval — no tuning on the eval set.

---

## Milestone overview

| # | Goal | Key gate | Est. |
|---|---|---|---|
| M0 | Offline bootstrap, model download, manifest freeze | `check_offline.py` green with `HF_HUB_OFFLINE=1` | 0.5–1 day |
| M1 | Ingestion + BM25 baseline + qrels | idempotent re-ingest, Recall@5 = 1.0 on 5 exact-phrase queries | 6–8 days |
| M2 | Dense + hybrid (RRF) + eval harness | hybrid Recall@10 ≥ best-single + 0.05 **and** ≥60% per-query wins | 8–11 days |
| M3 | Cross-encoder rerank + grounded generation | nDCG@10 +0.05, 0 uncited claims, 5/5 refusals | 10–13 days |
| M4 | ReAct agent + tool allowlist (in code) | 3/3 adversarial tools blocked, 0 infinite loops | 5–7 days |
| M5 | FastAPI/MCP + E2E eval + capstone | ≥16/20 E2E correct-with-citation, airplane-mode green | 5–7 days |

Each milestone carries a contingency ladder (fixed time-boxed diagnosis →
documented "failed-but-analyzed" outcome) so a single metric on n=15–20
never deadlocks the project.

---

## Further documentation

| Document | Contents |
|---|---|
| [API.md](API.md) | HTTP endpoints, SSE contract, MCP tools, CLI, latency SLOs |
| [RUNBOOK.md](RUNBOOK.md) | Day-2 operations, common issues, troubleshooting matrix |
| [POSTMORTEM_TEMPLATE.md](POSTMORTEM_TEMPLATE.md) | Blameless postmortem fill-in template |
| `../capstone_plans/offline_rag_assistant.md` | Authoritative milestone plan (source of truth) |

### Docs validation

The docs set is machine-checked for completeness (required files, required
sections, link targets):

```bash
pip install -r docs/requirements.txt
python docs/validate_docs.py          # exit 0 = complete
pytest docs/tests -q                  # unit tests for the checker
```
