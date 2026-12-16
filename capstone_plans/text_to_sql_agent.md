# Text-to-SQL Agent

## Overview

Build a **measured, safety-first Text-to-SQL agent** that runs fully offline on a Quadro T1200 4GB laptop. The project teaches real ML engineering discipline (train/dev/holdout hygiene, ablation, error analysis) while producing a portfolio-grade artifact. Every number in the final README is exported from `eval.jsonl` — never hand-typed.

**Core philosophy:** "Đo trước khi tin" (measure before you trust). The EX comparator and SQL sanitizer are unit-tested before any LLM number is trusted. The agent is built on top of a harness you already believe in.

**Hardware contract:** Qwen2.5-3B-Instruct Q4_K_M (primary, ~2.1GB) + Qwen2.5-1.5B (fast ablation fallback), context 4096, batch=1, all-MiniLM-L6-v2 on CPU (~90MB), HF_HUB_OFFLINE=1 after Day-0 setup.

**Total realistic budget:** 22–28 focused days / 5–6 weeks part-time (including ~6h Hands-On ML Ch2–3 reading as a parallel track, not inside milestone hours).

---

## Milestones

### Milestone 0: Day-0 Offline Bootstrap (0.5–1 day, ~4–6h)

**Goal:** Eliminate every first-day environment surprise before any feature work begins. After this milestone, the machine can run the full project with networking disabled.

**Deliverables:**
- `OFFLINE_SETUP.md` — one-page checklist with SHA256 for every asset
- `scripts/verify_env.py` — fails fast if any hash mismatches or import breaks
- `data/CHECKSUMS.md` — committed manifest (Chinook.db, Spider archive, GGUF model, MiniLM weights, nltk punkt)
- `requirements.txt` with pinned versions (sqlglot, pytest, pandas; langchain/fastapi deferred to M3/M4)
- `Makefile` skeleton with `setup`, `doctor`, `test` targets
- `.gitignore` covering `data/`, model files, `__pycache__`, `.env`
- Initial git commit + tag `v0.0-bootstrap`

**Success Criteria:**
- `make doctor` passes with networking disabled (`HF_HUB_OFFLINE=1`, airplane mode)
- `ollama list` shows `qwen2.5-coder:3b-instruct-q4_K_M` (or GGUF loaded via llama.cpp)
- `python -c "import sqlglot, pytest"` green
- Chinook.db opens read-only via `sqlite3` with `file:...?mode=ro` URI
- One 1-token smoke generation completes in <5s
- VRAM headroom confirmed: `nvidia-smi` shows ≥500MB free during generation

**Time:** 0.5–1 day (4–6 focused hours)

**Resources:**
- Ollama (or llama.cpp built for CUDA sm_75)
- Chinook.db (~5MB, `storage.googleapis.com/benchmarks-artifacts/chinook/Chinook.db`)
- Spider dev + train JSON + dev DBs (~400MB, prefer HuggingFace mirror over Google Drive)
- `qwen2.5-coder:3b-instruct-q4_K_M` via Ollama (~2.1GB) + `qwen2.5-coder:1.5b-instruct-q4_K_M` (~1GB)
- `sentence-transformers/all-MiniLM-L6-v2` (~90MB)
- `nltk` punkt + averaged_perceptron_tagger data (vendored for offline use)
- `taoyds/test-suite-sql-eval` repo cloned

**Pitfalls to Avoid:**
- Skipping the offline verification — the first mid-milestone network failure burns a day
- Forgetting to vendor nltk data (the official Spider eval script downloads it lazily)
- Picking 7B models "just to try" — they OOM the 4GB card and corrupt the experiment
- Not recording SHA256 of the GGUF file — Ollama can silently re-pull a different quant

**Demo:** Run `make doctor` in airplane mode and paste the green output into `OFFLINE_SETUP.md`. This 30-second ritual is the project's first shareable artifact and proves the offline constraint is real.

---

### Milestone 1: Foundation — Safety Sandbox, EX Metric, and Single-Shot Baseline (6–8 days, ~14–18h)

**Goal:** Build the pure-Python core pipeline (no LangChain, no FastAPI) and prove the harness is trustworthy before any LLM number is claimed. Split into M1a (safety + metrics, days 1–3) and M1b (gold set + baseline, days 4–8).

**Deliverables:**
- `src/schema_extractor.py` — DDL + `PRAGMA table_info` + foreign keys + 3 sample rows per table
- `src/sanitizer.py` — sqlglot AST parse → assert exactly one statement → assert SELECT/CTE-SELECT type → reject forbidden nodes (ATTACH, PRAGMA writes, load_extension); regex deny-list as fast pre-filter only
- `src/executor.py` — read-only `file:...?mode=ro` URI, 2s progress-handler timeout, row cap (50), `check_same_thread=False` for later uvicorn use
- `src/ex_metric.py` — order-insensitive row multiset comparator, column-name normalized, NULL/float affinity aware, with full pytest suite
- `src/llm_adapter.py` — swappable backend interface (Ollama default, llama.cpp fallback), temperature=0, seed=42, returns raw text + latency_ms + tokens_in/out
- `src/baseline_single_shot.py` — schema + 3 few-shot examples + question → one SQL → execute → answer, JSONL logging
- `src/gold_tool.py` — executes each candidate gold SQL, stores result hash + row count, rejects empty-result and duplicate questions
- `data/gold_chinook_100.json` — 100 verified question/SQL pairs (80 dev / 20 holdout), hash committed
- `data/vn_smoke_5.json` — 5 Vietnamese smoke questions (separate from the 80/20 split, never scored in headline)
- `data/fewshot_chinook_3.json` — 3 hand-picked few-shot examples, disjoint from dev+holdout, hash committed
- `data/fewshot_spider_train.json` — 5 frozen Spider train examples for M2, hash committed
- `tests/` — pytest suite covering: sanitizer 15/15 adversarial, EX(gold,gold)=100%, EX(gold,shuffled)=100%, EX(gold,wrong)=0, few-shot leakage guard (no eval gold SQL string appears in any few-shot file)
- `tsql/__main__.py` — CLI entry point with `ask` subcommand (backs the M1 demo)
- `HOLDOUT_LOG.md` — sealed file, access wrapper logs every open with timestamp

**Success Criteria:**
- **Hard gates (must pass):**
  - Sanitizer blocks 30/30 adversarial queries (expanded from 15: add comment smuggling `--`/`/* */`, unicode semicolons, ATTACH, PRAGMA writes, CTE-wrapped INSERT, stacked via `;`)
  - DB file checksum unchanged after full adversarial run
  - EX(gold, gold) = 100%, EX(gold, shuffled rows/columns) = 100%, EX(gold, deliberately-wrong) = 0% — all unit-tested
  - Holdout hash committed; `HOLDOUT_LOG.md` shows 0 reads
  - `python -c "import sqlglot, pytest"` green (langchain/fastapi NOT required yet)
- **Record-only targets (do not block the milestone):**
  - Single-shot EX on 80-item Chinook dev: ≥50% with 3B (stretch 55%); if 1.5B is used, report separately with no gate
  - ≥95% sqlglot parse rate after fence-stripping post-process (```sql fences, trailing semicolons)
  - Median latency <20s per query on T1200 with 3B Q4
  - 3/5 VN smoke questions produce parseable SQL (feasibility check only)

**Time:** 6–8 days (14–18 focused hours)
- M1a (days 1–3): repo, env freeze, schema extractor, sanitizer, executor, EX metric + pytest, safety demo
- M1b (days 4–8): gold set authoring (use `gold_tool.py` to execute-verify each pair; budget ~15–20 min per verified pair), LLM adapter, baseline run

**Resources:**
- Python 3.10+ stdlib sqlite3, sqlglot, pytest
- Chinook.db (already downloaded in M0)
- Qwen2.5-3B-Instruct Q4_K_M via Ollama (primary) + 1.5B as fallback
- Hands-On ML Ch2 §1–7 (end-to-end pipeline, train/dev split hygiene) — 3h reading, taken as a parallel track, not inside milestone hours

**Pitfalls to Avoid:**
- Hand-writing all 100 gold SQL from scratch — use `gold_tool.py` to execute-verify each pair; draft candidates from table/column names, execute, keep only verified pairs, human-review mismatches only
- Comparing SQL as text instead of executing both queries — EX must compare canonicalized result sets, or every later number is a lie
- Column order, row order, NULL vs None, and 1 vs 1.0 float affinity silently break the comparator — write pytest cases first
- Forgetting LIMIT → Cartesian joins hang the eval; enforce LIMIT in sanitizer and prompt
- Drawing few-shot examples from the 80 dev questions — that is eval leakage; freeze `fewshot_chinook_3.json` and `fewshot_spider_train.json` as disjoint artifacts
- Tuning prompts on the holdout set — freeze dev/holdout at creation time and only iterate on the 80 dev questions
- `sqlite3` pitfall wording: `cursor.execute()` actually REJECTS multi-statement strings; `executescript()` is the multi-statement API. The defense-in-depth advice (reject `;`, layer `mode=ro`) still stands, but do not mislead yourself debugging a "one statement only" error

**Contingency:**
- If 3B OOMs during baseline → switch to 1.5B, restate targets as "≥40% Chinook EX with 1.5B", document in README
- If single-shot EX <40% after 2 dev-only prompt iterations → audit schema rendering + few-shot quality before proceeding; do not touch holdout
- If gold-set authoring slips → ship 70 dev + 20 holdout (90 total) and expand during M2 once the harness can auto-verify

**Demo:** Terminal demo in <10 minutes, works even if Ollama is broken:
1. Paste 5 evil queries (DROP TABLE, multi-statement, UPDATE, comment smuggling, ATTACH) into the sanitizer — watch all get rejected with clear reasons; show DB checksum unchanged
2. Run `pytest tests/test_ex_metric.py` — show EX(gold,gold)=100% vs EX(gold,wrong)=0%
3. Run `python -m tsql ask --db chinook --q "Top 5 customers by spending"` → generated SQL + result table + running EX score printed next to the committed baseline

---

### Milestone 2: Evaluation Harness + Spider Benchmark Baseline (4–5 days, ~9–11h)

**Goal:** Build the reproducible eval harness that every later milestone re-runs. Freeze the Spider subset, cross-validate the internal EX against the official script, and record the baseline numbers that M3 must beat.

**Deliverables:**
- `eval/harness.py` — batch runner over frozen Spider subset + Chinook gold set, temperature=0, seed=42, config YAML per run, JSONL append-only with resume flag (`make eval RESUME=1`)
- `eval/stratify_spider.py` — stratifies Spider dev by query type (single-table / join / aggregation / nested) with fixed seed, writes `spider_dev_subset_100.json` with category counts + hash
- `eval/error_taxonomy.py` — rules-based classifier (sqlglot parse fail → syntax; missing table/column in schema diff → schema; join-key mismatch heuristic → wrong-join; result-set diff on values → value; progress-handler fired → timeout; else → unknown), with pytest suite
- `eval/report.py` — generates markdown scorecard from JSONL: overall EX, per-query-type breakdown, error taxonomy, p50/p95 latency, empty-trivial-pass count, token counts per question
- `eval/official_crosscheck.py` — runs taoyds/test-suite-sql-eval on ≥50 shared predictions, reports item-level agreement (≥90% required)
- `eval/token_counter.py` — logs prompt_tokens per question (tiktoken cl100k_base or documented char/4 estimator)
- `data/spider_dev_subset_100.json` — frozen stratified subset with hash committed
- `data/spider_train_fewshot_50.json` — frozen Spider train sample for few-shot, hash committed
- `configs/baseline_single_shot.yaml` — pins model, temperature, seed, subset hash, prompt version, few-shot IDs
- `LEADERBOARD.md` — updated only by `report.py` exports, never hand-typed
- `prompts/single_shot_v1.md` — committed prompt template with content hash logged in every JSONL row

**Success Criteria:**
- **Hard gates:**
  - `make eval SUBSET=100` runs end-to-end unattended; wall-clock logged per config
  - Official test-suite EX agrees with internal harness on ≥90% of ≥50 shared items (item-level, not aggregate points); every disagreement root-caused and documented
  - Rerunning identical config twice reproduces EX within ±2% AND byte-identical log schema (pytest asserts JSONL hashes match)
  - Every fail case auto-tagged with exactly one error_category; 'unknown' bucket <20%
  - Zero non-SELECT executions; zero harness crashes (exceptions counted as wrong, never crash)
  - Holdout `HOLDOUT_LOG.md` still shows 0 reads
- **Record-only targets:**
  - Baseline EX recorded: 3B ≈40–55% on Spider subset, 1.5B ≈25–35% (these are hypotheses to confirm, not gates)
  - Trivial baseline defined: `SELECT * FROM <largest_table> LIMIT 100` (or per-db most-frequent gold template)
  - Empty-trivial-pass rate reported as its own column (<5% of items)
  - Token counts per question logged; schema+few-shot+question fits in 4096 context for ≥90% of subset items

**Time:** 4–5 days (9–11 focused hours)

**Resources:**
- Spider dev subset (already downloaded in M0)
- Spider train JSON (few-shot pool only, no DBs needed)
- `taoyds/test-suite-sql-eval` (pip: sqlparse, nltk — nltk data vendored in M0)
- pandas/matplotlib or plain CSV for scorecard tables
- Same local Qwen model + config YAML templates
- Hands-On ML Ch3 (evaluation design, error analysis, confusion-matrix thinking applied to SQL error taxonomy) — 2–3h reading, parallel track

**Pitfalls to Avoid:**
- Eval leakage: never put the eval item's own gold SQL into few-shot examples; few-shot examples come only from train; keep Spider train/dev strictly separate — enforced by a pytest that greps prompt builders against frozen eval sets
- Comparing across different DB subsets without labeling them — one frozen subset, referenced by hash in every report
- Nondeterminism: temperature>0, unseeded sampling, unordered Python sets in prompts → non-reproducible EX; fix temperature=0, seed=42, sort all set iterations before prompt assembly
- Spider dialect/layout mistakes: predictions must align line-by-line with gold (`SQL\tdb_id`), DBs at `database/{db_id}/{db_id}.sqlite`, use `--plug_value --keep_distinct` in official script or EX looks unfairly low
- Empty-result questions can false-pass EX — count and report `empty_trivial_passes` separately as its own scorecard column
- Tuning prompts on the same subset you report on — freeze the subset first, treat it like a test set
- Not budgeting wall-clock for the eval run — 100 questions × 10–20s p50 ≈ 20–30 min for single-shot; log per-config wall-clock in the report

**Contingency:**
- If official-script agreement <90% → document systematic gaps (usually `--keep_distinct`, empty-result handling) as known metric caveats; proceed with internal EX as primary, official delta as validation column
- If Spider download failed in M0 → proceed with Chinook-only harness for M2, mark Spider criteria as blocked, use Chinook 80-dev as the "number to beat" for M3

**Demo:** One-command demo: run `make eval SUBSET=100` (or time-lapse with pre-committed `LEADERBOARD.md` from a prior run). Show the leaderboard-style markdown table comparing single-shot vs trivial baseline with EX, valid-SQL rate, p50/p95 latency, and the error-taxonomy breakdown. Open 3 side-by-side failure cases (question → gold SQL vs predicted SQL → the error class). Commit the leaderboard screenshot into `docs/milestone-2/`.

---

### Milestone 3: LangChain SQL Agent Loop with Schema Linking and Self-Correction (7–9 days, ~14–18h)

**Goal:** Upgrade from one-shot generation to an agentic pipeline and measure the lift on the exact same frozen subsets from M2. The milestone is an ablation study, not a feature stack.

**Deliverables:**
- `agent/graph.py` — LangChain agent with 4 tools (`sql_db_list_tables`, `sql_db_schema`, `sql_db_query`, `sql_db_query_checker`), DML-blocking system prompt, `max_iterations=6`, JSONL tool-call trace per question. Thin adapter over a plain-Python tool loop (≤200 lines) so a LangChain API rename is a one-file fix
- `agent/self_correction.py` — error → structured feedback → regenerate, max 5 attempts, attempt log persisted; first-pass EX and post-repair EX reported separately
- `agent/schema_linker.py` — BM25 + all-MiniLM-L6-v2 top-k pruning with full-schema fallback; descriptions generated from DDL + column names + sample rows (no LLM needed for v1), committed as `data/schema_descriptions.json` with hash
- `agent/schema_descriptions.json` — one-line descriptions per table/column, generated offline from DDL + column names + FK edges + sample values, hash committed
- `eval/ablation_runner.py` — runs the 4 ablation cells (baseline single-shot / agent / agent+checker / agent+schema-linking) on the frozen subsets, one variable per cell, all numbers from `eval.jsonl`
- `configs/agent_*.yaml` — one config per ablation cell, all referencing the same subset hash + prompt version
- `prompts/agent_system_v1.md` — committed agent system prompt with content hash
- `docs/vn_smoke_report.md` — 5-question VN smoke set run through the agent with `--trace`, documenting behavior
- Git tag `v0.3-agent` at milestone exit

**Success Criteria:**
- **Must-have (hard gates):**
  - Agent beats M2 single-shot baseline by ≥5 EX points on the same frozen Spider subset (stretch: ≥8 points)
  - Valid-SQL rate ≥90% (sqlglot parses AND sqlite3 executes without error under the sanitizer)
  - ≥90% of runs terminate within `max_iterations=6`
  - Zero non-SELECT executions across the whole run; DB checksum unchanged
  - Ablation table shows each component's contribution as separate rows (one variable per experiment)
  - Every reported number exported from `eval.jsonl`, never hand-typed
  - Holdout `HOLDOUT_LOG.md` still shows 0 reads
- **Stretch (record but do not block):**
  - ≥40% of first-attempt SQL errors recover to a correct answer within 5 retries
  - Schema linking cuts schema tokens in prompt ≥40% on multi-table Spider DBs (DBs with ≥5 tables) with <2% EX loss vs full schema; full-schema fallback measured and logged
  - p50 <20s per question (single-shot), p50 <40s / p95 <60s per question (agent) on T1200 at 3B Q4
  - VN smoke set: ≥3/5 questions produce correct SQL via the agent

**Time:** 7–9 days (14–18 focused hours)
- Days 1–2: LangChain agent + 4 tools + system prompt + JSONL trace
- Days 3–4: self-correction loop + error feedback
- Days 5–6: schema linker (BM25 first, embeddings as stretch) + `schema_descriptions.json`
- Days 7–8: ablation runner + 4-config eval (run overnight, ~2–4h wall-clock)
- Day 9: VN smoke set + analysis + write-up

**Resources:**
- LangChain + langchain-community + LangGraph (pinned versions in `requirements-m3.txt`)
- sentence-transformers all-MiniLM-L6-v2 (~90MB, pre-downloaded in M0, HF_HUB_OFFLINE=1)
- rank_bm25 or token-overlap for the keyword fallback
- DIN-SQL paper (arXiv 2304.11015) few-shot prompt templates as reference — port prompts, not the GPT-4 dependency
- Frozen subsets + eval harness from M2 (reused unchanged)
- Hands-On LLM (Alammar) Ch1–2 (embeddings, tokenization) — optional pre-read for schema-linker intuition

**Pitfalls to Avoid:**
- Small models hallucinate columns — schema must be in the prompt verbatim and the agent forced to call `sql_db_schema` first; most "model errors" are actually missing-schema prompt errors
- Infinite agent loops: cap `max_iterations=6` + executor timeout + hard retry limit; strip markdown fences (```sql) in post-processing
- Stacking agent + schema linking + self-consistency + few-shot all at once without ablation → you learn nothing about what worked
- Schema-linking over-pruning drops a needed table → keep full-schema fallback and log pruning-induced failures as their own error class
- Embedding model must run fully offline — pre-download once or the demo dies mid-milestone
- LangChain API renames (`create_sql_agent` → `create_agent`) — pin versions; keep core sanitizer/EX code LangChain-free so the harness stays importable
- `query_checker` with a weak 3B model only catches silly mistakes (NOT IN NULL, wrong column) — set expectations, do not sell it as semantic verification
- Context overflow on multi-table Spider DBs — measure token counts per question; if schema+few-shot+question exceeds ~3000 tokens, auto-trigger schema pruning with full-schema fallback
- Ablation wall-clock: 4 configs × 100 questions × ~3 calls × ~8s ≈ 40–60 min per config on T1200; run overnight, not in focused hours

**Contingency:**
- If agent lift <5 EX points after one honest attempt → inspect error taxonomy first (schema errors vs join errors), fix the top error class, re-run once; if still <5, document the gap honestly in README and proceed to M4 — the ablation table itself is the deliverable
- If p95 agent latency >60s → cap `max_iterations=4` for the latency-sensitive demo path, report both configs
- If LangChain API breaks → fall back to the plain-Python tool loop (≤200 lines) that reuses the same sanitizer/EX core; success criteria stay identical
- If schedule slips → cut order: (1) k=5 self-consistency stretch, (2) schema-linking embeddings (keep BM25 only), (3) VN slice expansion — keep agent+self-correction+checker as the non-negotiable core

**Demo:** The "aha" demo: side-by-side terminal — same hard multi-table question run (a) with baseline single-shot (fails on a hallucinated column) vs (b) agent with `--trace` showing `[get_schema]` → `[draft SQL]` → `[ERROR: no such column]` → `[feedback]` → `[correct SQL, 5 rows]`. Then show the ablation bar chart (EX contribution of agent / checker / schema-linking, all pulled from `eval.jsonl`) and the prompt-token count reduction from schema pruning on one example. Commit the demo output to `docs/milestone-3/`.

---

### Milestone 4: FastAPI Service, Vietnamese Demo, and Final Packaged Report (5–7 days, ~12–16h)

**Goal:** Turn the measured pipeline into a shareable product without regressing any metric. Open the holdout exactly once, now.

**Deliverables:**
- `api/main.py` — `POST /ask {question, db_id}` → `{sql, rows, explanation, attempts, latency_ms}`, `GET /schema/{db_id}`, `GET /health`, `GET /eval/{run_id}`; Pydantic v2 models; sanitizer enforced on every path (never expose raw `execute_sql`); model loaded once at startup (no `--reload` double-load → OOM); connection-per-request (`check_same_thread=False`); single-worker queue in front of model.generate so concurrent `/ask` requests serialize instead of OOMing 4GB VRAM
- `static/index.html` — vanilla-JS chat UI (no build step): question input, DB dropdown, streaming SQL display (SSE via Ollama `stream=true`), result table, tool-call trace accordion, "score vs gold" button for Spider items
- `data/gold_chinook_vn_30.json` — 30–50 verified Vietnamese question/SQL pairs on Chinook (80/20 dev/holdout), each SQL execution-verified AND reviewed by a native-speaker pass for natural phrasing, hash committed
- `eval/final_report.py` — runs the FINAL full eval: 4 configs × frozen subsets, all ablation tables, error taxonomy, honest limitations section; every number exported from `eval.jsonl`
- `tests/test_api.py` — 20 API smoke tests + adversarial DML suite still green + eval-comparator regression tests; 2 concurrent requests without crash or OOM
- `README.md` (VI+EN) — architecture diagram, 15-minute setup (warm: pre-pulled models), one-command demo/eval (`make demo && make eval`), licenses (Chinook BSD, Spider CC BY-SA 4.0, Qwen), honest known-limitations section, baseline-vs-final progress table, VI glossary (EX, ablation, holdout, schema linking)
- `docs/architecture.svg` — architecture diagram
- `docs/limitations.md` — local-3B ceiling vs frontier ~85–90% EX on Spider, VN slice size, model contamination note (Qwen likely pretrained on Chinook/Spider)
- `HOLDOUT_LOG.md` — now shows exactly 1 read (timestamped, M4)
- Git tag `v0.4-final`

**Success Criteria:**
- **Hard gates:**
  - 20/20 API smoke tests pass; 2 concurrent requests complete without crash or OOM (latency may queue); `/health` reports model+DB status correctly
  - p95 latency ≤60s per question (3B local, agent config); sanitizer re-verified: 0 non-SELECT executions in the API path, DB checksum unchanged
  - Final numbers recorded for 4 configs on the frozen subsets; agent final EX ≥ M3 number (within ±2% tolerance) AND ≥+5 points over M2 single-shot baseline
  - Vietnamese holdout EX reported (≥55% on the 20 frozen easy Chinook VN questions) as a separate labeled row, with explicit n= and confidence note
  - A stranger can run `make demo` and get a working question→SQL→table answer in <15 minutes following README alone (warm setup, pre-pulled models)
  - Re-run of final eval reproduces reported EX within ±2%; every slide/report number traceable to a JSONL line
  - Holdout `HOLDOUT_LOG.md` read-count = 1 (logged, timestamped, M4)
- **Stretch (nice-to-have, cut if behind):**
  - 3–5 minute recorded walkthrough video
  - Docker image
  - k=5 self-consistency majority vote

**Time:** 5–7 days (12–16 focused hours)
- Days 1–2: FastAPI + Pydantic + sanitizer path + single-worker queue + 20 API smoke tests
- Days 3–4: static HTML/JS UI + SSE streaming + trace accordion
- Day 5: VN gold set authoring + execution verification + native-speaker review (30–50 pairs, budget 1 day)
- Day 6: final 4-config eval (run overnight) + `final_report.py` + `LEADERBOARD.md` update
- Day 7: README (VI+EN) + architecture diagram + limitations + demo scripts

**Resources:**
- FastAPI + uvicorn + pydantic v2 + httpx/pytest (already standard; no new heavy deps)
- All prior artifacts: agent, schema linker, eval harness, frozen subsets, gold sets
- Optional: OBS/screen recorder for the 3–5 minute walkthrough video (stretch)
- 50-line Makefile (`setup` / `demo` / `eval` / `report` targets)

**Pitfalls to Avoid:**
- `uvicorn --reload` double-loads the GPU model → OOM on 4GB; load model once at startup, no reload in demo mode
- `sqlite3` `check_same_thread` errors under uvicorn threadpool → open a fresh read-only connection per request
- Exposing raw SQL execution on the public endpoint — every path goes through the sanitizer; whitelist `db_id` against known catalogs (path traversal)
- Response blowups: enforce LIMIT/row cap (50 rows) before returning JSON; strip or cap the trace
- Eval harness must stay importable without FastAPI installed (keep `api/` as a thin adapter over pure core)
- Numbers hand-typed into README/slides — export everything from `eval.jsonl`
- Forgetting licenses (Chinook BSD, Spider CC BY-SA 4.0, Qwen license) in the final README
- VN questions silently tanking the headline score — report VN as its own labeled slice, never mixed into English headline
- VN gold-set authoring crunch — budget 1 full day for the 30–50 pairs, do not fold it silently into "final eval"
- Walkthrough video + bilingual README + architecture diagram + final eval all in the same week — treat video as stretch, ship the one-command `make demo && make eval` first

**Contingency:**
- If final eval regresses vs M3 → debug traces before touching the harness; do not re-tune on holdout
- If VN holdout EX <55% → document honestly in limitations (cross-lingual mapping difficulty, small n=20), do not silently drop the row
- If schedule slips → cut order: (1) walkthrough video, (2) Docker, (3) VN slice down to 30 pairs, (4) architecture diagram simplified — keep API + sanitizer path + final eval + bilingual README as the non-negotiable core

**Demo:** Final 10-minute end-to-end demo, fully offline:
1. Open the browser UI, type a Vietnamese question ("Tổng tiền của 5 khách hàng chi tiêu nhiều nhất") and an English Spider question
2. Watch SQL stream in, expand the tool-call trace
3. Click "score vs gold" for the Spider item
4. Open `/docs` Swagger and fire one curl
5. Present the final scoreboard — single-shot baseline (M2) vs final agent (M4) EX bar chart + error-taxonomy table + safety suite 30/30, all exported from `eval.jsonl`
6. Close with the honest limitations slide (local 3B offline vs ~85–90% EX frontier, VN slice size, model contamination note) and the README quickstart so anyone can re-demo any milestone in <10 minutes

---

## Key Success Factors

1. **Metrics before models.** The EX comparator is unit-tested (gold vs gold = 100%, gold vs wrong = 0) before any LLM number is trusted. Every later claim rests on a verified harness, not vibes.

2. **Frozen data, frozen prompts, frozen hashes.** Dev/holdout split frozen at creation. Subset hashes committed. Prompt templates versioned. Every reported number traceable to a JSONL line + config hash + subset hash + prompt version + model GGUF SHA256.

3. **Defense-in-depth safety.** sqlglot AST parse (primary) + regex deny-list (fast pre-filter) + single-statement enforcement + `file:...?mode=ro` URI + 2s progress-handler timeout + row cap + DB checksum verification. The 30/30 adversarial suite is the M1 opener demo.

4. **One variable per experiment.** M3 is an ablation study, not a feature stack. Agent / ±checker / ±schema-linking each run as separate cells on the same frozen subsets. Numbers pulled only from `eval.jsonl`.

5. **Hardware honesty.** ≤3B Q4 on 4GB VRAM, context 4096, batch=1. No 7B fantasy. Latency targets calibrated to the T1200 (p50 <20s single-shot, p95 <60s agent). If OOM, drop to 1.5B and restate targets.

6. **Vietnamese as a first-class slice.** 5 VN smoke questions in M1, 30–50 verified pairs in M4, reported as its own labeled row — never mixed into the English headline. VI glossary in README.

7. **Progressive demos.** Each milestone ends with a concrete, early, ≤10-minute demo that produces a shareable artifact: safety opener (M1) → leaderboard scorecard (M2) → side-by-side trace + ablation chart (M3) → full offline browser walkthrough (M4).

8. **Contingency ladders.** Every hard gate has a written "if missed, do X" branch. Scope cuts are pre-authorized (k=5 self-consistency → embeddings → VN slice → video). The project always converges to a demonstrable artifact.

9. **Offline-first, verified.** Day-0 setup checklist with SHA256 for every asset. `make doctor` in airplane mode. HF_HUB_OFFLINE=1 after setup. No mid-milestone network dependency.

10. **Pedagogy integrated, not blocking.** Hands-On ML Ch2/3 concepts tied to specific milestones (split hygiene in M1, error taxonomy in M2) as parallel reading track (~6h total), not inside milestone hours. Runnable code first, book notes as margin annotations.

---

## Common Pitfalls

**Environment and setup:**
- Skipping Day-0 offline bootstrap — first-day Ollama/Spider/nltk failures burn the schedule
- Picking 7B models "just to try" — they OOM the 4GB card and corrupt the experiment
- Forgetting to vendor nltk data (official Spider eval downloads it lazily)
- Not recording SHA256 of the GGUF file — Ollama can silently re-pull a different quant

**Metrics and evaluation:**
- Comparing SQL as text instead of executing both queries — EX must compare canonicalized result sets
- Column order, row order, NULL vs None, 1 vs 1.0 float affinity silently break the comparator
- Drawing few-shot examples from the dev/holdout set — eval leakage
- Tuning prompts on the holdout set — freeze at creation, iterate only on dev
- Empty-result questions false-passing EX — count and report separately
- Official-EX cross-check on n=20 with ±2 points — statistically incoherent; use ≥50 items, ≥90% item-level agreement
- Hand-typing numbers into README — export everything from `eval.jsonl`

**Safety:**
- Relying on regex deny-list alone — comment smuggling, unicode tricks, ATTACH/PRAGMA side channels bypass regex; sqlglot AST parse is the primary gate
- `sqlite3` `cursor.execute()` actually REJECTS multi-statement strings; `executescript()` is the multi-statement API — do not mislead yourself debugging
- Forgetting LIMIT → Cartesian joins hang the eval
- Exposing raw SQL execution on the public API endpoint

**Agent and latency:**
- Small models hallucinate columns — schema must be in the prompt verbatim
- Infinite agent loops — cap `max_iterations=6` + executor timeout + hard retry limit
- Stacking agent + schema linking + self-consistency without ablation → learn nothing
- Schema-linking over-pruning drops a needed table — keep full-schema fallback
- Context overflow on multi-table Spider DBs — measure token counts, auto-trigger pruning
- p95 <30s for agent loops on T1200 is unrealistic — relax to p95 <60s or cap iterations

**LangChain and dependencies:**
- LangChain API renames (`create_sql_agent` → `create_agent`) — pin versions, keep core LangChain-free
- `uvicorn --reload` double-loads the GPU model → OOM on 4GB
- `check_same_thread` errors under uvicorn threadpool — open fresh read-only connection per request
- Two concurrent `/ask` requests OOM the 4GB card — serialize behind a single-worker queue

**Vietnamese and localization:**
- VN questions silently tanking the headline score — report as separate labeled slice
- VN gold-set authoring crunch in M4 — budget 1 full day, do not fold silently
- English entity names inside VN questions (code-switching) — document in limitations
- all-MiniLM-L6-v2 weak on Vietnamese diacritics — use BM25/keyword fallback for VN, or swap to multilingual embedding

**Schedule and scope:**
- Time estimates optimistic by 30–50% for a first-time learner — plan 5–6 weeks, not 4–5
- Gold-set authoring is the hidden critical path — use `gold_tool.py` to execute-verify, do not hand-write all 100 from scratch
- No contingency plan when targets missed — write "if gate missed, do X" branches explicitly
- Reading Hands-On ML "alongside" milestones — budget it as a parallel track (~6h total), not inside milestone hours
- M4 overloaded (API + UI + VN slice + final eval + README + video) — treat video as stretch, ship one-command demo first

**Reproducibility:**
- Nondeterminism: temperature>0, unseeded sampling, unordered Python sets — fix temperature=0, seed=42, sort all iterations
- Prompts drift across milestones — version prompt templates, log content hash in every JSONL row
- No git checkpoint per milestone — tag `v0.1-foundation`, `v0.2-eval`, `v0.3-agent`, `v0.4-final`
- Holdout "opened exactly once" is honor-system — enforce mechanically via `HOLDOUT_LOG.md` access wrapper

**Model and hardware:**
- Model contamination: Qwen likely pretrained on Chinook/Spider — acknowledge in limitations, optionally probe with paraphrased questions
- 3B Q4 + 4096 context + LangChain overhead on 4GB VRAM is tight — measure VRAM headroom in M0
- No fallback if Ollama fails — document llama.cpp CLI fallback path in M0

---

**Final note:** This plan is one of five projects in the portfolio. The shared preamble (Day-0 offline setup, git hygiene, EX metric module, Makefile skeleton) amortizes across all five — M1 of this project builds the foundation the others reuse. Start with M0 today, tag `v0.0-bootstrap`, and prove the offline chain before writing any pipeline code.