# Toxic/Spam Detector with Drift Monitor

## Overview

Xây một hệ thống spam classifier cổ điển (TF-IDF + LogisticRegression) trên CPU, kèm MLOps tracking (MLflow), drift monitor tự viết PSI (điểm khác biệt chính), FastAPI serving, và CI/CD gate — thành một portfolio project hoàn chỉnh chứng minh: *"hệ thống tự biết khi nào nó không còn đáng tin."*

**Dataset:** SMS Spam Collection (UCI, ~5.574 tin, ~750KB) — tải 1 lần, offline hoàn toàn sau đó.
**Phần cứng:** Quadro T1200 4GB — không dùng GPU, không cài torch/transformers.
**Learner:** chưa từng đọc Geron — đọc sách xen kẽ theo milestone, không phải prerequisite cứng.
**Nguyên tắc xuyên suốt:** mọi số liệu tự chạy xác minh (sklearn/pytest), không copy số; val để tune, test chỉ đụng 1 lần mỗi milestone.

**Lịch trình trung thực:** ~55–65 giờ tổng (milestone + đọc sách + buffer) → **6–7 tuần part-time ở 1.5h/ngày**, hoặc 4–5 tuần nếu cam kết ~2.5–3h/ngày. M3 là milestone khó nhất — được bảo vệ (không gánh milestone khác song song).

---

## Milestones

### Milestone 1: Scaffold repo + Dataset pipeline + Baseline classifier

**Goal:** Nền móng offline: repo sạch, dữ liệu deterministic, baseline F1-spam ≥ 0.93, và tự chứng minh được leakage bằng experiment.

**Deliverables:**
- Repo skeleton: `src/data`, `src/features`, `src/models`, `src/serving`, `src/drift`, `tests/`, `notebooks/`, `Makefile` (targets: `data` / `train` / `test`), `requirements.txt` **pin exact versions** + Python 3.11 (`.python-version`), `.gitignore` chặn `data/raw/`, `data/processed/`, `mlruns/`, `mlflow.db`
- **Day-0 checklist** (½ ngày): Python 3.11 venv, Docker `docker run hello-world`, git, ~2GB disk trống, port 5000/8000 còn trống
- `scripts/download_data.py`: idempotent, SHA256 checksum, cache vào `data/raw/`
- `src/data/make_dataset.py`: normalize → **dedupe TRƯỚC split** (key gồm text-normalized + label, resolve conflict-label) → **sort ổn định theo id/text** → stratified 70/15/15 seed=42 → ghi CSV (checksum theo **nội dung sorted rows**, không hash byte parquet)
- `data/data-card.md`: source, license, label counts (~13% spam), **vai trò val split** (val = tuning/calibration; test = evaluate 1 lần/milestone)
- `src/features/extract.py`: module **dùng chung** — `msg_length`, `n_urls`, `n_digits`, `uppercase_ratio` (thuần, không state) — sẽ được M2/M3/M4 import
- `src/models/train.py`: `Pipeline(TfidfVectorizer(word 1-2g + char_wb 3-5g, max_features≈20k) → LogisticRegression(class_weight='balanced'))`; in `classification_report` + confusion matrix PNG; seed toàn cục 42
- **Leakage A/B experiment** (notebook riêng):
  - (a) Vocabulary leakage: fit TF-IDF ngoài Pipeline → ghi delta F1 (kỳ vọng +0.01–0.03)
  - (b) Full leakage: fit cả Pipeline trên toàn data → F1 ≥ 0.99
  - (c) Honest pipeline → F1 chuẩn
- Tests pytest: 0 row trùng (exact + normalized) giữa mọi cặp split; round-trip pickle pipeline; `pre-commit` (ruff)
- EDA notebook: imbalance ~13%, length distribution, top spam keywords

**Success Criteria:**
- `make data` chạy 2 lần (xoá `data/processed` rồi regenerate) → checksum **nội dung** khớp (không chỉ cache-hit)
- **F1-spam ≥ 0.93** trên test; **macro-F1 ≥ 0.90**; in rõ baseline: all-ham có spam-F1 = 0 (accuracy ~87% là bẫy) — in cả dummy baseline vào report
- 0 row trùng giữa train/val/test (assert pytest, cả exact lẫn normalized)
- Notebook Restart & Run All sạch; `pytest` xanh; `ruff` + pre-commit pass
- Leakage demo: `F1(full-leak) ≥ 0.99` **và** `F1(full-leak) − F1(honest) ≥ 0.03`; vocabulary-leakage delta ghi nhận thực tế (≥ 0.01) — không hardcode kỳ vọng cho biến thể (a)
- Protocol ghi vào README/data-card: *"val tune, test touch 1 lần"*

**Time:** ~10–12 giờ (~1.5–2 ngày scaffold+data, 3–4 ngày baseline+leakage+EDA; đọc Geron Ch2+Ch3 xen kẽ 3–4 giờ)

**Resources:**
- SMS Spam Collection (UCI id=228, ~750KB, tải 1 lần)
- scikit-learn, pandas, pyarrow, numpy, jupyter, ruff, pytest, pre-commit
- Geron Hands-On ML 3rd **Ch2** (end-to-end pipeline) + **Ch3** (metrics, imbalance) — đọc song song; nếu chưa từng đọc thì Ch2+Ch3 có thể mất 4–6h (budget thật, không phải 2h)
- Optional VLSP 2018: **quyết định ngay** — hoặc commit sẵn 20–50 tin vào `tests/fixtures/vlsp_sample/` (tải 1 lần, không Kaggle trong CI) cho OOD eval ở M3/M5, hoặc ghi rõ "out of scope" — **không để treo**

**Pitfalls to Avoid:**
- Leakage: fit vectorizer ngoài pipeline → mọi preprocessing phải trong Pipeline, chỉ fit trên train
- Dedupe SAU split → metric inflated; phải dedupe trước (và sort ổn định trước split để deterministic)
- Nhìn accuracy thay F1 khi imbalance 9:1 → luôn in classification_report, theo dõi F1-spam + macro-F1
- Hash byte parquet (metadata pyarrow không deterministic) → checksum nội dung sorted CSV
- Commit `data/raw/` vào git → .gitignore ngay
- Cài torch/transformers "phòng hờ" → không
- Không pin Python 3.11 → sklearn/mlflow/pydantic nhạy minor version

**Demo:** Chạy `make data && make train` trước mặt viewer → label distribution + classification_report (F1-spam ≥ 0.93) + confusion matrix PNG; paste 5 tin cầm tay ("Free iPhone now!!! " → SPAM, tin thường → HAM); hiện bảng A/B leakage (honest vs full-leak, delta ≥ 0.03); kết thúc bằng proof "xoá processed → re-run → cùng checksum". Artifact: notebook EDA + 2 PNG metric. **Checkpoint sớm (ngày 2):** demo `make data` chạy 2 lần checksum khớp + data-card, chưa cần model.

---

### Milestone 2: MLflow tracking + Model Registry + Isolation Forest + reference stats

**Goal:** Biến train script thành MLOps thật; chọn champion trên **val**; xuất joblib + reference_stats làm bàn đạp cho M3.

**Deliverables:**
- `make mlflow`: `mlflow server --backend-store-uri sqlite:///mlflow.db --artifact-root ./mlruns` (offline local); `mlflow.set_tracking_uri()` **absolute URI**
- `train.py` tích hợp MLflow: `mlflow.autolog()` + log_params tường minh (C, ngram, max_features, class_weight), metrics (f1_spam, macro_f1, precision, recall, roc_auc, **brier_score**), confusion matrix PNG artifact, `mlflow.sklearn.log_model(..., registered_model_name='toxic-spam-clf', signature=infer_signature, input_example)`
- **Experiment matrix cố định (≥6 runs, fair comparison — cùng seed, cùng val split):** word-only vs word+char × C ∈ {0.1, 1, 10} + LinearSVC challenger + CalibratedClassifierCV variant
- Champion = **val F1-spam cao nhất**; test chỉ evaluate 1 lần qua `evaluate.py`
- Alias `production` qua `MlflowClient.set_registered_model_alias` (KHÔNG dùng stage deprecated)
- `make export-model`: joblib export **full Pipeline** + IsolationForest + `model_meta.json` (model_version, run_id, git SHA) vào `models/` — artifact chính COPY vào Docker image ở M4
- `src/models/train_isolation.py`: IsolationForest(n_estimators=200, contamination='auto', random_state=42) fit trên **clean-only** — **ưu tiên fit trên 4 numeric features `src/features/extract.py`** (msg_length, n_urls, n_digits, uppercase_ratio) + prob; nếu recall不够 thì thêm TruncatedSVD-50d làm fallback (ghi rõ)
- **Anomaly generator cố định** (`scripts/gen_anomalies.py`, seed=42, commit spec): 200 mẫu chia **easy** (ALL-CAPS, URL-dense) + **hard** (spam giả ham, leet-subtle); tách 100 dev / 100 holdout — chỉ chấm holdout
- `src/drift/stats.py` (**deliverable của M2, không phải M3**): capture `reference_stats.json` lúc train — schema: `model_version`, `run_id`, frozen quantile bin edges (10 bins) cho numeric features + prob histogram + top-30 TF-IDF feature presence edges; log làm MLflow artifact
- `src/models/score_window.py` + `make window`: batch predict trên test/val split → ghi `data/windows/predictions.jsonl` **cùng schema M4 sẽ dùng** `{ts, request_id, text_hash, prob_spam, pred, features:{...}, anomaly_score, model_version}` — nguồn window cho M3, không phụ thuộc M4
- `evaluate.py`: load `models:/toxic-spam-clf@production` trong process mới → verify metrics ±0.5% so với run gốc
- `docs/model-card.md`: metrics, intended use, limitations

**Success Criteria:**
- MLflow UI hiện ≥6 runs với bảng params/metrics đầy đủ
- Champion (val-selected) đạt **F1-spam ≥ 0.95** trên test (tự chạy xác minh; baseline M1 ≥ 0.93 là bar thấp hơn — ghi rõ progression)
- Load `models:/toxic-spam-clf@production` trong Python process mới → metrics khớp ≤0.5%
- Chạy lại `train.py` tự tạo run mới (autolog) — không click tay
- IsolationForest: **holdout** 100 anomaly — recall easy ≥ 0.85, recall hard ≥ 0.40 (hoặc tổng ≥ 0.60 nếu đạt), FPR trên clean-holdout ≤ 10% (ngưỡng = percentile 95 của clean decision_function); unit test `decision_function < 0 ⇔ predict == -1`
- Calibration: Brier score được log vào MLflow; nếu dùng CalibratedClassifierCV phải beat uncalibrated (hoặc ghi rõ tại sao không)
- `reference_stats.json` tồn tại, có `model_version + run_id`, log làm artifact
- `make window` sinh predictions.jsonl ≥ 500 rows, schema đúng

**Time:** ~10–12 giờ (8–10h code + 2h đọc Geron Ch7 + Ch9 §Anomaly Detection — **KHÔNG phải Ch19**)

**Resources:**
- Dataset M1 đã processed; MLflow ≥ 2.9 (alias API); scikit-learn, joblib
- Geron **Ch7** (ensembles) + **Ch9 lesson anomaly/IsolationForest** (verify TOC edition thật trước khi đọc; repo AIBook có `chapter9_17`)
- sklearn IsolationForest docs + Liu et al. 2008 (paper)

**Pitfalls to Avoid:**
- Quên `mlflow.set_tracking_uri()` absolute → runs rải rác
- Log model không có signature/input_example → train/serve skew
- Dùng deprecated `transition_model_version_stage` → aliases
- Commit `mlruns/` vào git → .gitignore
- 2 trainer đồng thời trên SQLite → concurrent-write error
- Fit IsolationForest trên tập gồm spam → mất ý nghĩa novelty; phải clean-only
- Fit IF trên 20k TF-IDF sparse thô → yếu; dùng engineered features
- Chọn champion trên **test** → peeking; val mới để tune
- Quên export joblib → M4 vấp

**Demo:** Mở MLflow UI (localhost:5000) → sort theo f1_spam, mở best run (params + metrics + confusion matrix artifact) → tab Registered Models: version + alias `production` → paste 1 dòng load `models:/...@production` predict thành công. Kèm bảng: 8 tin spam chưa từng thấy → IsolationForest flag ≥ 6/8 easy; 8 tin sạch → ≤ 1 flag. **Checkpoint sớm:** 1 MLflow run đầu tiên log thành công trước khi làm đủ 6 experiments.

---

### Milestone 3: Drift Monitor — PSI/KL tự cài + simulator (core differentiator)

**Goal:** Milestone khó nhất, được bảo vệ. Tự viết PSI đúng kỹ thuật, có window source tự chứa, demo money-shot, và chứng minh giới hạn (concept drift).

**Đọc trước (2–3h, external — Geron KHÔNG dạy PSI):**
- Evidently docs (Data Drift / PSI) + 1 bài PSI primer
- Geron Ch2 lesson monitoring (AIBook `chapter2_complete/lessons/lesson_2_6`) — mindset, **không** Ch19 (Ch19 = TF Serving/TFX, không liên quan sklearn)

**Deliverables:**
- `src/drift/metrics.py`: PSI = Σ(p−q)·ln(p/q), JS/KL bằng numpy (~40 dòng) — **frozen bin edges từ reference (quantile 10 bins), clip out-of-range vào edge bins, ε=1e-6 smoothing; KHÔNG bao giờ re-bin mỗi window**
- `src/drift/check.py` CLI:
  - Đọc window (predictions.jsonl từ `make window` hoặc serving log) → `drift_report.json` `{psi_per_feature, max_psi, is_alert, top_drifted_features, model_version}`
  - Exit code: 0 = OK, 1 = fail; **min-window guard n ≥ 500** (exit 2 nếu insufficient)
  - Ngưỡng: **warn ≥ 0.1 (in warning, chưa exit 1), fail ≥ 0.25 (exit 1 ngay window đầu)** — single-window cho fail để demo 1 lệnh chạy được; "2 consecutive breach" chỉ là hardening tùy chọn ghi trong docs, KHÔNG áp cho fail tier
  - Assert/so `window.model_version == reference.model_version` (hoặc warn)
- `src/drift/simulate_shift.py`: 3 shift **đổi tên nhất quán**:
  1. **covariate** (emoji/URL/Vietnamese spam mới)
  2. **prior** (spam 13% → 30%)
  3. **adversarial-covariate** ('fr33 m0ney', homoglyph) — KHÔNG gọi là concept drift
  - Seed cố định, deterministic; commit fixture window
- **Negative test concept drift:** flip labels giữ nguyên feature distribution → PSI < 0.1, exit 0 — chứng minh giới hạn
- `src/drift/stats.py` đã có ở M2; M3 chỉ consume + plot
- Matplotlib overlay: ref vs current histogram per-feature; PSI bar chart PNG
- Unit tests: PSI fixture tính tay ≤ 1e-6; PSI(x,x) < 0.01; zero-bin → KL finite (ε smoothing)
- `make clean-windows`: bootstrap 50 window sạch n=1000 từ test split (seed cố định) để đo false alarm
- `make drift` target
- Doc: `docs/psi-thresholds.md` — bảng PSI = 0.02 (clean), 0.15 (mild), 0.41 (30% shift) với **số tự chạy**; giải thích WHY (log-ratio tích lũy)
- Optional cross-check: 1 window chạy song song evidently → sai số PSI ≤ 0.01

**Success Criteria:**
- Unit test PSI so với tính tay ≤ 1e-6; PSI(giống nhau) < 0.01; KL/JS finite trên zero-count
- Covariate shift 30% (URL/emoji) → **PSI(n_urls) > 0.25**, `check.py` exit 1 (tự chạy xác nhận)
- Prior shift 13%→30% trên prob histogram → max_psi > 0.1 (warn tier) — ghi rõ bar khác covariate
- Clean: exit 0, PSI < 0.1; **0–1 false alarm trên 50 clean windows** (không nói "<5% của 20" — 20 mẫu quá yếu)
- 3/3 injected shift detect trong ≤ 1 window (fail tier) **hoặc** ≤ 2 window (nếu bật hardening)
- Negative test: label-flip → PSI < 0.1, exit 0
- Window 10k rows xử lý < 5 giây (benchmark trên synthetic batch)
- Report liệt kê top feature drift xếp theo PSI

**Time:** ~14–16 giờ (~1.5 tuần ở 1.5h/ngày — **tuần được bảo vệ**, không gánh milestone khác)

**Resources:**
- `predictions.jsonl` / windows từ M2 (`make window` — nguồn chính, KHÔNG phụ thuộc M4)
- `reference_stats.json` từ M2
- numpy/pandas/matplotlib; evidently chỉ optional cross-check sau khi tự cài xong
- Evidently docs + PSI primer (thay Geron Ch19)

**Pitfalls to Avoid:**
- Re-bin mỗi window — lỗi PSI #1 → freeze edges từ reference
- Equal-width bins trên feature skew → dùng quantile bins
- Window n < 500 → PSI nhiễu → enforce min window
- KL không smoothing khi p=0 → inf; luôn ε=1e-6
- Tính PSI trên TF-IDF sparse 20k chiều → chỉ so feature aggregated + score histogram
- Nhầm covariate vs concept drift → negative test + nói rõ giới hạn trong demo
- Hardcode ngưỡng không giải thích → `docs/psi-thresholds.md` với số tự chạy

**Demo (money-shot, quay lại cho portfolio):** 2 lệnh terminal —
(a) `python -m src.drift.check --window clean` → `PSI=0.02 OK` (xanh)
(b) `python -m src.drift.simulate_shift && python -m src.drift.check --window drifted` → `max_psi=0.41 ALERT (top: n_urls)` (đỏ) + histogram overlay PNG
Kèm negative demo: label-flip window → PSI < 0.1 (giới hạn PSI). Giải thích tay: vì sao phân phối URL lệch → PSI tích lũy vượt 0.25. **Checkpoint sớm:** sau khi xong `metrics.py`, demo PSI(x,x)≈0 + 1 fixture tính tay trước khi làm simulator/CLI.

---

### Milestone 4: FastAPI inference service + Docker packaging

**Goal:** Model thành sản phẩm thật; log predictions cùng schema để M3/M5 dùng; offline-first.

**Deliverables:**
- `src/serving/app.py`: FastAPI —
  - lifespan load **một lần**: joblib export từ `models/` (COPY vào image, offline chính) + optional MLflow URI override qua env
  - Bundle **cả classifier Pipeline lẫn IsolationForest** (anomaly_score có ngay từ M4 — M5 chỉ tune threshold)
  - Pydantic v2, cap 5k chars; endpoints `GET /health`, `GET /model-info` (version, metrics, run_id), `POST /predict` → `{label, probability, anomaly_score, model_version}`
  - Append-only `logs/predictions.jsonl` cùng schema M2 (`request_id`, `ts`, `text_hash`, features, prob, anomaly_score, model_version, latency_ms) — **design rotation ngay từ đây** (daily, keep last 7 ngày, treat-as-cache)
- `src/features/extract.py` dùng lại cho feature parity train/serve/drift
- `tests/test_api.py` ≥ 10 test: contract, happy path, empty, 1000-char abuse → 422, emoji, **round-trip: probability train-time == serve-time ≤ 1e-9 cùng artifact/môi trường** (cross-process/container: ≤ 1e-6 hoặc label+|Δp| ≤ 1e-6), feature parity test (cùng text → cùng feature vector ở train-stats / serve / check)
- Dockerfile `python:3.11-slim` multi-stage, layer order: base → COPY requirements → pip install → COPY code; `USER non-root`; exec-form CMD; pin base image digest nếu muốn reproducible
- **Serving requirements tách riêng** (`requirements-serving.txt`: fastapi, uvicorn, pydantic, scikit-learn, joblib — KHÔNG mlflow/matplotlib/jupyter) để image < 400MB
- `.dockerignore`; `docker-compose.yml` (api + mlflow, volumes mlruns/data, healthcheck)
- Benchmark script: p95 latency single (text ≤ 500 chars, CPU)

**Success Criteria:**
- `docker compose up` → `POST /predict` JSON schema-valid, **p95 < 100ms** (single request, CPU)
- Round-trip: train-time vs serve-time cùng artifact → ≤ 1e-9; cross-env documented tolerance
- `docker run --network none` chạy được sau build (offline proof)
- pytest ≥ 10 xanh; `/docs` Swagger mở được; input rác → 422
- Image < 400MB; SIGTERM graceful shutdown
- `predictions.jsonl` có dòng với `model_version` (audit được)
- Feature parity test xanh (train-stats == serve == check)

**Time:** ~10–12 giờ (+ 0.5–1 ngày contingency nếu lần đầu dùng Docker)

**Resources:**
- Joblib export + model_meta từ M2; FastAPI + uvicorn + pydantic≥2.7, httpx
- Docker Engine; pytest, ruff
- Geron Ch2 deployment section (skim 1 giờ)

**Pitfalls to Avoid:**
- Load model MỖI request → load 1 lần trong lifespan
- Model path relative trong container → COPY export vào image hoặc mount volume
- Không cap độ dài input → cap 5k chars
- COPY code TRƯỚC pip install → thứ tự base → requirements → pip → code
- Deprecated tiangolo base image → tự build từ python:3.11-slim
- Quên log model_version → không audit được
- Vectorizer không pickle cùng model → log cả Pipeline
- Chạy root → USER non-root
- MLflow trong image → phình size; serving deps tách riêng
- Quên bundle IsolationForest → /predict lỗi anomaly_score

**Demo:** 2 terminal song song — trái: uvicorn + `/docs` Swagger "Try it out" với 3 tin (spam/ham/lạ) hiện JSON đầy đủ; phải: curl POST /predict 3 lệnh + `docker compose ps` xanh. Kèm `docker images` size + benchmark p95. Artifact: curl response mẫu + Swagger screenshot.

---

### Milestone 5: CI/CD gate + E2E demo tổng + README

**Goal:** Đóng vòng lặp production; chống test theater; mọi số README reproduce được.

**Deliverables:**
- `.github/workflows/ci.yml` (cache pip theo requirements hash; Docker layer cache GHA):
  - job1: ruff + pytest (fixtures 20–50 rows + **reference_stats fixture + clean/shifted window fixtures commit sẵn**, KHÔNG download/train full trong CI)
  - job2: docker build + container smoke POST (nguồn model: **train mini từ fixture 20–50 rows trong CI step** hoặc commit `tests/fixtures/model.joblib` nhỏ — chọn 1, ghi rõ)
  - job3: drift canary — chạy check trên **shifted fixture** mong đợi exit ≠ 0; viết step kiểu `if python -m src.drift.check --window shifted; then echo 'gate did not fire'; exit 1; fi` để **expected-fail = job xanh** (không phải red giả)
- `tests/fixtures/`: reference_stats.json + clean_window.jsonl (≥500) + shifted_window.jsonl + anomaly holdout
- Makefile đầy đủ: `data/train/serve/drift/test/demo/verify/windows/export`
- `make retrain`: đọc `drift_report.json` → max_psi ≥ 0.25 → train lại → **recapture reference_stats.json (bins mới) + log artifact của version mới** → set alias production → v2 (event-file pattern)
- Quality gate trước khi flip alias: model mới phải ≥ champion F1 trên holdout − 0.005, nếu không abort giữ v1
- `make demo` E2E: train → register → serve → inject drift → ALERT → retrain → alias v2 (retrain data: original + labeled shifted batch từ simulate_shift; README ghi rõ production thật cần label stream — ngoài scope)
- `make verify` / `make report`: regenerate mọi số trong README → fail nếu lệch (machine-check "mọi số liệu tự chạy")
- README tiếng Việt: architecture ASCII, quickstart 5 lệnh, badges CI, mọi metric kèm cách reproduce, **Lessons learned + Known limitations** (PSI không bắt concept drift, threshold heuristic, không auth/rate-limit, F1 trên 5.5k tin SMS, concept drift cần labels), rollback snippet (alias về version cũ)
- Optional VLSP OOD smoke: 20–50 tin Việt qua model → F1 drop ghi vào README limitations (đóng hook M1 nếu đã wire)
- Pre-commit (ruff) đã có từ M1 — giữ

**Success Criteria:**
- CI xanh trên PR sạch < 10 phút (kèm pip + Docker cache; ghi "cold build có thể lâu hơn")
- **Chủ động đốt 1 PR lỗi (failing test) + verify CI đỏ** trước demo; shifted canary fail gate đúng (job3 pass vì expected-fail được assert đúng)
- `make demo` từ clone sạch: có thể warm < 10 phút / cold < 15–20 phút — ghi rõ warm/cold; in PASS
- E2E: train → MLflow log → register → serve → inject drift → ALERT → retrain → **reference_stats mới** → alias production trỏ v2 → clean window vs reference MỚI PSI < 0.1
- Người lạ clone + quickstart chạy được trong 15 phút
- `nvidia-smi` sạch (0 tiến trình ML dùng GPU)
- Mọi số trong README sinh ra bởi script

**Time:** ~12–14 giờ + 1–2 ngày buffer + portfolio write-up

**Resources:**
- Toàn bộ artifact M1–M4; GitHub Actions (hoặc local `act` offline); Docker
- Geron Ch2 checklist (finish chapter)

**Pitfalls to Avoid:**
- CI download dataset mỗi lần → commit fixtures
- Không cache pip/Docker → slow/flaky; key theo requirements hash
- Test theater: canary phải dùng shifted fixture mong đợi FAIL gate
- CI train full dataset → tách pytest khỏi train script
- Canary fail vì wrong reason (window guard n≥500 vs fixture 20 rows) → fixture window ≥ 500 rows hoặc config min-window override; assert exit code **và** max_psi trong report
- Quên retrain recapture reference_stats → so với bins cũ → false alarm vĩnh viễn
- Log predictions.jsonl unbounded → rotate từ M4
- Overfit 5k tin rồi tự hào F1=0.97 → ghi giới hạn trong README
- Demo live CI red/green phụ thuộc network → pre-record screenshot sequence làm fallback

**Demo (capstone 10 phút):** (1) Mở PR → CI checks xanh live; (2) Đẩy commit test fail → CI đỏ → fix → xanh (screenshot sequence); (3) `make demo` live: train → MLflow run mới → curl /predict → inject shift → terminal đỏ `PSI=0.41 ALERT` → retrain → alias v2 + reference mới; (4) README tour + bảng lessons learned với từng con số reproduce bằng `make verify`. Portfolio: README với 4–5 GIF/screenshot + video 3 phút quickstart.

---

## Key Success Factors

1. **Lịch trình hours-first:** ~55–65h → 6–7 tuần @ 1.5h/day (hoặc 4–5 tuần @ 2.5–3h/day). Không tin con số "4-5 tuần @ 1.5h" — arithmetics sai. Buffer +20% cho M2 và M4.
2. **Protocol dữ liệu bất biến từ M1:** val = tune/calibration/threshold; test = evaluate 1 lần/milestone; seed 42 toàn cục; Python 3.11 + pin exact versions ở mọi môi trường (venv, Docker, CI).
3. **Contract dữ liệu xuyên milestone:** `src/features/extract.py` dùng chung; `reference_stats.json` mang `model_version + run_id`; `predictions.jsonl` schema cố định sinh từ M2 (`make window`), M4 chỉ append cùng format; retrain luôn recapture reference.
4. **Self-verification là gate, không phải slogan:** `make verify` regenerate mọi số README; PSI unit test tính tay; evaluate.py reload registry ±0.5%; round-trip equality; CI canary expected-fail được assert đúng; chủ động đốt 1 PR đỏ.
5. **Đọc sách đúng chương + nguồn thật:** M1 = Geron Ch2+Ch3; M2 = Ch7 + Ch9 anomaly (verify TOC); M3 = Evidently/PSI primer (Geron không dạy PSI — nói thẳng); M4/M5 = Ch2 deploy/checklist. Budget đọc thật (4–6h cho Ch2+Ch3 với người mới).
6. **M3 là tuần được bảo vệ:** window source từ M2 (`make window`), không chờ M4; fail tier single-window để demo 1 lệnh; negative test concept-drift là teaching moment.
7. **Scope discipline:** không torch/transformers, không auth/rate-limit (ghi known limitation), Streamlit/evindently cross-check là optional, VLSP hoặc wire cụ thể hoặc cắt hẳn.

---

## Common Pitfalls

| # | Bẫy | Cách tránh |
|---|-----|-----------|
| 1 | Fit TF-IDF ngoài Pipeline / dedupe sau split | Mọi preprocessing trong Pipeline; dedupe + sort trước split |
| 2 | Nhìn accuracy khi imbalance 9:1 | Theo F1-spam + macro-F1; in dummy baseline |
| 3 | Chọn hyperparam trên test | Val để tune; test 1 lần/milestone |
| 4 | Re-bin PSI mỗi window | Freeze quantile edges từ reference; clip + ε=1e-6 |
| 5 | Ngưỡng PSI hardcode không giải thích | `docs/psi-thresholds.md` với số tự chạy |
| 6 | M3 chờ predictions.jsonl từ M4 | `make window` batch-score từ M2 |
| 7 | reference_stats không version theo model | Mang `model_version+run_id`; retrain recapture |
| 8 | Deprecated MLflow stage | Aliases (`production`) |
| 9 | Load model mỗi request | Lifespan singleton; joblib COPY vào image |
| 10 | Dockerfile COPY sai thứ tự / root / deps thừa | base→requirements→pip→code; non-root; serving deps tách |
| 11 | CI download dataset / canary xanh giả | Commit fixtures; shifted fixture expected-fail assert đúng |
| 12 | IsolationForest trên 20k sparse + anomaly dễ bịa | Fit engineered features; generator seed + holdout + tier easy/hard |
| 13 | Round-trip 1e-9 cross-environment flaky | Cùng artifact/env ≤ 1e-9; cross-env tolerance nới |
| 14 | Byte-identical parquet | Checksum nội dung sorted CSV |
| 15 | Goner Ch19 sai cho monitoring/anomaly | Ch7+Ch9; M3 dùng Evidently/PSI primer |
| 16 | Hook VLSP/tiếng Việt treo | Wire OOD eval hoặc cắt khỏi resources |
| 17 | predictions.jsonl unbounded | Rotate daily keep 7 ngày từ M4 |
| 18 | Timeline "4-5 tuần @1.5h" sai | Hours-first: 6–7 tuần @1.5h |