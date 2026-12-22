# Runbook — Offline RAG Assistant

Operations guide for running, diagnosing, and recovering the system.
Severity guide used below: **P1** = demo/eval blocked, **P2** = degraded
but usable, **P3** = cosmetic.

---

## Table of contents

- [Daily checklist](#daily-checklist)
- [Service lifecycle](#service-lifecycle)
- [Common issues & troubleshooting](#common-issues--troubleshooting)
- [Health & metric commands](#health--metric-commands)
- [Recovery procedures](#recovery-procedures)
- [Escalation / when to write a postmortem](#escalation--when-to-write-a-postmortem)

---

## Daily checklist

Before a demo or eval run (~2 minutes, fully offline after M0):

```bash
# 1. disk headroom — models need ≥5 GB, disk has been ~98% full before
df -h .

# 2. offline guarantee still green
HF_HUB_OFFLINE=1 python scripts/check_offline.py

# 3. profile known
nvidia-smi && echo gpu || echo cpu     # CPU is a valid profile

# 4. index consistent with frozen manifest
python -m eval.retrieve_eval --check-manifest

# 5. service up
curl -s http://127.0.0.1:8000/health | python -m json.tool
```

If any step fails → use the troubleshooting matrix below.

---

## Service lifecycle

```bash
# start (models pre-load; single worker)
uvicorn api.main:app --host 127.0.0.1 --port 8000

# graceful stop
kill -TERM <pid>          # SIGTERM: finishes in-flight request, flushes cache

# hard stop (last resort)
kill -9 <pid>
```

- **1 uvicorn worker only** — models are loaded once in-process; multiple
  workers multiply VRAM/RAM and guarantee OOM on a 4 GB GPU.
- Startup order: config → models → vector cache → BM25 index → app ready
  (`503 NOT_READY` until then).
- Do not run `/ingest` concurrently with a second ingest — an in-process
  lock returns `429 OVERLOADED`.

---

## Common issues & troubleshooting

### Installation & models

| # | Symptom | Cause | Fix | Sev |
|---|---|---|---|---|
| I1 | `llama-cpp-python` build runs for hours or fails | compiling from source, missing BLAS toolchain | **try prebuilt wheel first**: `pip install llama-cpp-python --prefer-binary`; only fall back to source with `CMAKE_ARGS="-DGGML_BLAS=ON"` | P1 |
| I2 | `check_offline.py` opens a socket / hangs on load | model not pre-downloaded, or `HF_HUB_OFFLINE` unset | run `python scripts/download_models.py` while online; export `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`; confirm `HF_HOME` points at `./models/hf` | P1 |
| I3 | second run re-downloads | cache path differs from download path | make download and runtime use the same `HF_HOME`; assert `idempotent_hit` in logs | P1 |
| I4 | disk full during download | machine near capacity (known ~98% full) | `df -h`; free ≥5 GB (old eval reports, `__pycache__`, `*.zip` are safe to drop); never delete `models/` mid-download — delete the partial dir and restart | P1 |
| I5 | `underthesea` fails offline on first tokenize | pyvi dictionary never pre-cached | while online: `python -c "from underthesea import word_tokenize; word_tokenize('kiểm thử', format='text')"` — do this in M0, not M1 | P2 |
| I6 | version churn breaks LangGraph/LangChain code | unpinned deps | all pins live in `requirements.txt` (frozen in M0); never `pip install -U` mid-milestone; upgrade only with a deliberate pin-bump PR | P2 |

### Hardware & memory

| # | Symptom | Cause | Fix | Sev |
|---|---|---|---|---|
| H1 | `CUDA out of memory` / process killed mid-demo | encoder + reranker + LLM resident together | scheduling rule: **reranker on CPU, only the GGUF LLM on GPU**; verify with `nvidia-smi` before each demo; check `free -h` — real OOMs are often RAM, not VRAM | P1 |
| H2 | `nvidia-smi` fails (known on this machine) | driver/GPU not exposed | set `RAG_PROFILE=cpu`; CPU latency targets in API.md are valid exit criteria — no milestone is blocked | P2 |
| H3 | `/ask` p95 over budget | profile mismatch or cold cache | confirm `profile` in `/health`; second run should be cache-hit (`vectors_reencoded: 0`); if GPU but slow, check `n_gpu_layers` actually > 0 in logs | P2 |
| H4 | machine freezes under load | RAM exhaustion during ingest | stop other services; run ingest alone; reduce parallel encode batch (`RAG_ENCODE_BATCH`) | P2 |

### Ingestion & data

| # | Symptom | Cause | Fix | Sev |
|---|---|---|---|---|
| D1 | re-run produces different `chunk_id` set | chunker changed silently, or non-deterministic split | only `chunk_v1` → `chunk_v2` bumps are allowed, with qrels re-validation; check `chunk_version` in `/health` | P1 |
| D2 | pydantic validation aborts ingest | chunk missing `source`/`chapter`/`lang` | fix loader mapping; hard gate is intentional — a partial index is never published | P1 |
| D3 | citation broken downstream | chunk metadata missing | same as D2; metadata completeness is asserted in `test_metadata_schema` | P1 |
| D4 | dedup merged two different chunks | dedup by `page_content` (known LangChain sample bug) | dedup by `chunk_id` only | P2 |
| D5 | Recall/nDCG numbers moved for no reason | corpus manifest or qrels edited | freeze violation — restore from git; every eval report stamps manifest/qrels/chunk hashes, diff them first | P1 |

### Retrieval quality

| # | Symptom | Cause | Fix | Sev |
|---|---|---|---|---|
| R1 | Vietnamese queries return garbage | BM25 whitespace tokenization, or English-only encoder | confirm underthesea tokenizer active; run the **5-query Vietnamese gate** (≥4/5 gold in top-3) after any encoder change | P1 |
| R2 | hybrid worse than BM25 alone | scale mismatch (raw BM25 vs cosine) or missing L2 norm | never average raw scores — use RRF (k=60); verify e5 gets `query:`/`passage:` prefixes and L2-normalization before `IndexFlatIP` | P1 |
| R3 | dense branch adds nothing | encoder mismatch at this corpus scale | run the contingency ladder (1 day): sweep RRF k ∈ {20,60,120} → audit VN/paraphrase coverage → try second encoder → document "dense adds little here" with per-query win/loss as a **valid negative result** | P3 |
| R4 | code identifiers (`GridSearchCV`) missed | tokenizer eats identifiers | fallback lowercase+bigram path for code tokens (decision logged in `baseline.md`) | P2 |
| R5 | metric looks impossible (P@5 = 1.0) | wrong metric signature | use Recall@5 with phrase queries that fit in one chunk; verify phrase exists via `grep` before asserting | P2 |

### Generation & citations

| # | Symptom | Cause | Fix | Sev |
|---|---|---|---|---|
| G1 | fluent answer with no `[Sn]` | prompt missing cite-or-refuse rule, or temp > 0 | enforce template in `prompt.py`, `temperature=0` in factual mode; uncited-claim detector must flag it | P1 |
| G2 | `[S9]` shown but not in sources | validator lets unresolved refs through | hard gate before display — if seen, the validator regex is broken; check `citations.py` first | P1 |
| G3 | out-of-corpus question answered confidently | refusal path missing or threshold too low | recalibrate `RAG_RERANK_THRESHOLD` on the dev split (5 in + 5 out), freeze in config; target 5/5 refusals | P1 |
| G4 | Vietnamese refusal never fires / English answers | English-only reranker or model | default reranker is `bge-reranker-v2-m3` (multilingual); ms-marco is ablation-only; Qwen GGUF is primary for VN, Phi-3 is English fallback | P2 |
| G5 | eval says correct but answer wrong | citation resolves while content is wrong | rubric requires citation resolve **and** ≥k gold keywords — if keywords missing, the rubric JSON is stale; fix annotations, not the score | P2 |

### Agent & tools

| # | Symptom | Cause | Fix | Sev |
|---|---|---|---|---|
| A1 | agent loops forever | no iteration cap on 1.5B model | `RAG_MAX_AGENT_ITERATIONS=5` + duplicate (tool,args) ⇒ force END; both enforced in code | P1 |
| A2 | `run_shell` / `exec` executed | allowlist only in prompt | **must** be dict lookup in ToolNode; adversarial tests 3/3 must stay green | P1 |
| A3 | tool-call JSON invalid ≥2/10 | weak 1.5B JSON generation | grammar/JSON-constrained decoding + 3 few-shot examples; gate ≥9/10; after 1 day debugging → downgrade to 2-hop-only multi-hop (documented, not a stall) | P2 |
| A4 | valid tool blocked | allowlist too tight | twin-test rule: every block test has a corresponding allow test (5 valid tools must still invoke) | P2 |

### Serving

| # | Symptom | Cause | Fix | Sev |
|---|---|---|---|---|
| S1 | event loop stalls during ingest | sync embedding inside async endpoint | move CPU-bound work to threadpool (`run_in_executor` / `run_in_threadpool`); `/health` must stay <100 ms under ingest load | P1 |
| S2 | `/search` slow because rerank runs | endpoint contract violation | `/search` is hybrid-only by design; rerank lives in `/ask` only | P1 |
| S3 | port already in use | stale uvicorn | `lsof -i :8000` then `kill -TERM`; never run two servers — single-worker policy | P3 |
| S4 | OpenAPI fails offline | external `$ref`/CDN asset | keep spec self-contained; verify with network disabled as part of the demo checklist | P2 |

---

## Health & metric commands

```bash
# process / service
curl -s localhost:8000/health | python -m json.tool
ps aux | grep -E 'uvicorn|ingest' | grep -v grep

# hardware
nvidia-smi                        # GPU profile; failure => CPU profile
free -h                           # RAM — check before blaming VRAM
df -h .                           # disk headroom

# logs (structured; search by stage)
journalctl -u offline-rag --since "1 hour ago"   # if systemd-managed
tail -f logs/app.log | grep -E 'stage=|ERROR|OOM|BLOCKED'

# offline proof
HF_HUB_OFFLINE=1 python scripts/check_offline.py

# headline numbers (reproducible, offline)
make eval                         # retrieval + generation + e2e, stamps hashes

# targeted latency probe
python - <<'PY'
import time, requests
q = {"query": "overfitting", "top_k": 5}
t = time.perf_counter()
requests.post("http://127.0.0.1:8000/search", json=q, timeout=30)
print(f"search: {(time.perf_counter()-t)*1000:.1f} ms")
PY
```

Interpretation:

- `models_loaded.*: false` → startup problem, see I2/H1; expect `503` on `/ask`.
- `vectors_reencoded > 0` on a no-change re-ingest → D1 freeze violation.
- `BLOCKED:` lines in logs are **expected** during jailbreak tests — not errors.

---

## Recovery procedures

### R-1: Cold start from scratch (models intact)

```bash
pip install -r requirements.txt
HF_HUB_OFFLINE=1 python scripts/check_offline.py
make ingest && make test
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### R-2: Index corrupted / inconsistent

```bash
rm -f data/chunks.jsonl
rm -rf embeddings/          # vector cache only; safe to delete
make ingest                 # idempotent rebuild from frozen manifest
make test                   # test_qrels_valid must pass
```

Never edit `chunks.jsonl` by hand — it is generated output.

### R-3: Models lost or partial

```bash
df -h .                     # need ≥5 GB
python scripts/download_models.py
HF_HUB_OFFLINE=1 python scripts/check_offline.py
```

### R-4: Dependency breakage after accidental upgrade

```bash
git checkout requirements.txt
rm -rf .venv && python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test
```

### R-5: Eval numbers changed unexpectedly

1. Diff the stamped hashes in `eval/report.md` against the previous run:
   `corpus_manifest` / `chunk_version` / `qrels` / seed.
2. Any hash change → the freeze broke; restore from git before trusting
   the numbers.
3. Hashes identical → real regression; bisect the last code change and
   open a postmortem if a gate flipped.

### R-6: Demo-day rollback

Releases are git commits, not config twiddling:

```bash
git log --oneline -5
git checkout <last-green-sha>
pip install -r requirements.txt && make test && make demo
```

---

## Escalation / when to write a postmortem

Write a postmortem (template: [POSTMORTEM_TEMPLATE.md](POSTMORTEM_TEMPLATE.md)) when:

- **Any P1** reached a demo, eval, or user-visible answer.
- A frozen artifact (manifest / chunk_v1 / qrels) changed unintentionally.
- A hard gate was bypassed (citation validator, allowlist, refusal).
- The same P2 recurs 3+ times.

Blameless by default: the postmortem documents *system* causes and action
items with owners and dates — not individual fault. File it under
`docs/postmortems/YYYY-MM-DD-slug.md`.
