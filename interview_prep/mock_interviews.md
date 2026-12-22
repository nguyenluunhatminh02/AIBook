# Mock Interview Scripts — 3 kịch bản phỏng vấn 45 phút

> **Mục tiêu:** Diễn tập full 45 phút cho 3 role: **Junior AI Engineer**, **Mid-level LLM Engineer**, **Mid-level MLOps Engineer**.
> Mỗi kịch bản gồm: Opening → Technical deep-dive → System design → Behavioral → Candidate questions.
> Ngôn ngữ: tiếng Việt (full diacritics), technical terms giữ bằng English.
>
> **Liên quan:**
> - Bank câu hỏi chi tiết: [`../ai_engineer_interview/`](../ai_engineer_interview/) — 116 câu có điểm mong đợi + dấu hiệu đỏ
> - Series AIBook: chương 2–16 (ML/DL core), 19 (deploy at scale), 20–28 (SQL, Docker, MLflow, eval, security, agents, observability, prompt, quantization)

---

## 📋 Bảng điều hướng nhanh

| Kịch bản | Level | Focus chính | Đi tới |
|---|---|---|---|
| [Script A](#script-a--junior-ai-engineer-45-phút) | Junior | ML fundamentals, coding, learning mindset | [↓](#script-a--junior-ai-engineer-45-phút) |
| [Script B](#script-b--mid-level-llm-engineer-45-phút) | Mid | LLM/RAG, prompt, eval, agentic | [↓](#script-b--mid-level-llm-engineer-45-phút) |
| [Script C](#script-c--mid-level-mlops-engineer-45-phút) | Mid | Serving, CI/CD, drift, observability | [↓](#script-c--mid-level-mlops-engineer-45-phút) |

### Cấu trúc chung mỗi script (45 phút)

| Block | Thời lượng | Mục đích |
|---|---|---|
| 1. Opening | 5 phút | Warm-up, motivation, kỳ vọng role |
| 2. Technical deep-dive | 15 phút | Kiểm chứng depth theo role |
| 3. System design | 10 phút | Tư duy thiết kế end-to-end |
| 4. Behavioral | 10 phút | STAR, ownership, collaboration |
| 5. Candidate questions | 5 phút | Ứng viên hỏi lại |

### Cách dùng khi diễn tập

1. **1 người phỏng vấn (interviewer), 1 người ứng viên (candidate)** — đổi vai sau mỗi lần.
2. **Bấm timer** theo từng block; interviewer bám sát mốc thời gian.
3. Interviewer chọn **1 câu chính** mỗi block + **1–2 follow-up**; không đọc hết danh sách.
4. Sau buổi: chấm theo rubric cuối file; ghi lại 2–3 gap cần ôn tiếp.

---

## Script A — Junior AI Engineer (45 phút)

**Vị trí mẫu:** Junior AI Engineer / Junior ML Engineer (0–2 năm)
**Đánh giá:** Nền tảng vững, code Python được, biết đặt câu hỏi đúng, tinh thần học hỏi.
**Tài liệu ôn:** `ai_engineer_interview/01_ml_fundamentals.md`, `03_statistics_probability.md`, `07_coding_algorithms.md` · AIBook: Chapter 2 (End-to-End ML), 3 (Classification), 4 (Training Models), 6 (Decision Trees), 7 (Ensembles)

### Block 1 — Opening (5 phút)

**Interviewer:**
1. Giới thiệu ngắn về team và vị trí (1 phút).
2. *"Kể 1 project ML/AI bạn đã làm — từ dữ liệu đến kết quả — trong 2–3 phút."*
3. *"Vì sao bạn chọn AI Engineer thay vì backend/data science thuần?"*

**Điểm mong đợi (candidate):**
- Nêu được **vấn đề → dữ liệu → mô hình → metric → kết quả** (kể cả project cá nhân/khóa học).
- Trung thực về phần mình làm và phần team làm.
- Có lý do rõ ràng, không phải “nghe hot”.

**Follow-up:** *“Nếu làm lại project đó, bạn sẽ thay đổi gì?”*
**Dấu hiệu đỏ:** Không nêu được metric; chỉ kể tool đã dùng; đổ lỗi hoàn toàn cho dữ liệu khi kết quả tệ.

---

### Block 2 — Technical deep-dive (15 phút)

Chọn **3–4 câu** trong các câu dưới (mỗi câu ~3–4 phút gồm follow-up).

#### 2.1 ML Fundamentals (bắt buộc)

**Q1 — Bias–variance & overfitting** ⭐
> *“Model của bạn train accuracy 99% nhưng test accuracy 72%. Bạn chẩn đoán và xử lý thế nào?”*

**Điểm mong đợi:**
- Overfitting → high variance; cân nhắc high bias nếu cả train/test đều thấp.
- Kiểm tra: dữ liệu train/val có distribution khác không? Có leakage không? (xem `10_model_debugging.md`)
- Xử lý: thêm dữ liệu, regularization, simplify model, early stopping, cross-validation.
- Metrics phù hợp imbalance (precision/recall/F1 thay vì accuracy).

**Follow-up:** *“Khác nhau giữa L1 và L2 regularization? Khi nào chọn L1?”*
**Gợi ý AIBook:** Chapter 4 — Training Models (regularization, gradient descent); Chapter 6.3 — Regularization on Trees.

**Q2 — Data leakage** ⭐
> *“Feature `days_until_expiry` trong model chấm điểm tín dụng cho AUC 0.95 — có gì sai?”*

**Điểm mong đợi:**
- Feature chứa thông tin post-decision / target proxy → leakage.
- Cách phát hiện: feature importance bất thường, time-based split, hỏi “feature này có tồn tại lúc inference không?”.
- Sửa: loại feature, time-aware validation, train-serve parity.

**Follow-up:** *“Train–serve skew khác gì data leakage?”*
**Tham chiếu:** `ai_engineer_interview/10_model_debugging.md` · AIBook Chapter 2 (split theo thời gian trong project thực tế).

#### 2.2 Coding (bắt buộc — viết trên whiteboard/editor)

**Q3 — Python/ML code**
> *“Viết hàm tính **precision, recall, F1** từ confusion matrix; sau đó viết hàm **train/test split stratified** bằng tay (không dùng sklearn).”*

**Điểm mong đợi:**
- Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = harmonic mean.
- Split: shuffle + giữ tỷ lệ class qua seed; không dùng data test để tune.
- Code sạch, có docstring/type hint tối thiểu.

**Q4 — SQL (nếu JD có data)**
> *“Cho bảng `orders(user_id, order_date, amount)`: tính **MAU** và **AOV** 3 tháng gần nhất.”*

**Điểm mong đợi:** `DATE_TRUNC`, `COUNT(DISTINCT user_id)`, `SUM/COUNT`, filter `order_date >= CURRENT_DATE - INTERVAL '3 months'`.
**Tham chiếu:** AIBook Chapter 20 — SQL Fundamentals (SELECT/WHERE/GROUP BY trên SQLite).

#### 2.3 ML concept nhanh (chọn 1)

**Q5 — Ensemble**
> *“Random Forest khác Decision Tree thường ở điểm nào? Vì sao bagging giảm variance?”*

**Điểm mong đợi:** bootstrap sample + feature subspace → decorrelation giữa các tree → giảm variance, ít overfitting hơn.
**AIBook:** Chapter 7.1 Voting, 7.2 Bagging, 7.5 Random Forest.

**Q6 — Metric**
> *“Dataset fraud 0.1% positive. Bạn chọn metric gì? Vì sao accuracy vô dụng ở đây?”*

**Điểm mong đợi:** Precision@K / Recall / F1 / PR-AUC; accuracy ~99.9% nếu predict all negative.
**AIBook:** Chapter 3 — Classification.

---

### Block 3 — System design (10 phút)

**Bài:** *Thiết kế pipeline **phân loại email spam** cho ứng dụng mail, 10 triệu email/ngày.*

**Khung gợi ý interviewer (không đưa hết cho candidate):**

```
[Ingest] → [Feature/prefix rules] → [Model inference] → [User feedback loop]
              ↓                           ↓
         [Offline train]  ←  [Labeled data warehouse]
```

**Điểm mong đợi:**
1. **Clarify:** offline vs online? latency budget? precision quan trọng hơn recall (false positive = mail vào Spam sai)?
2. **Pipeline:** log email → extract features (sender, content embedding TF-IDF/mini model) → model → threshold theo cost FP/FN.
3. **Train:** labeled từ user “mark not spam”; handle imbalance; A/B threshold.
4. **Ops:** monitor drift nội dung, retrain định kỳ, fallback rule-based khi model down.
5. **Trade-off:** model lớn chậm vs rules nhanh; có thể hybrid.

**Follow-up:** *“Bạn sẽ deploy model nào — logistic regression, gradient boosting, hay small transformer — và metric nào để quyết định?”*
**Tham chiếu:** `05_ai_system_design.md` · AIBook Chapter 7 (boosting thực tế), Chapter 19 (deploy scale).

---

### Block 4 — Behavioral (10 phút)

Dùng **STAR**. Chấm theo: Situation rõ → Task rõ → Action cụ thể (bạn làm gì) → Result có số/có học được gì.

**Q1 — Học hỏi nhanh** (Junior bắt buộc)
> *“Kể lần đầu bạn gặp thuật ngữ/công nghệ chưa từng biết (ví dụ: Docker, embedding) và bạn tìm hiểu như thế nào trong 1 tuần?”*

**Điểm mong đợi:** chủ động (docs, reproduce example, hỏi mentor), có deliverable nhỏ (demo/note), không chỉ “đọc bài”.

**Q2 — Sai sót**
> *“Có lần bạn commit code / chạy experiment cho kết quả sai không? Bạn phát hiện và khắc phục ra sao?”*

**Điểm mong đợi:** nhận trách nhiệm, reproduce bug, thêm test/check, chia sẻ với team để tránh lặp lại.

**Q3 — Collaboration**
> *“Khi senior reject PR của bạn với lý do chưa thuyết phục, bạn xử lý thế nào?”*

**Điểm mong đợi:** hỏi rõ tiêu chí, đối chiếu docs/design, sửa hoặc giải thích data — không defensive, không bỏ qua review.

**Dấu hiệu đỏ (toàn khối behavioral):** đổ lỗi đồng đội; không có Result; story mơ hồ “em làm bằng AI”; không học được gì sau incident.

---

### Block 5 — Candidate questions (5 phút)

**Interviewer chủ động gợi ý nếu candidate im:**
- *“Bạn có câu nào về team, quy trình code review, hoặc roadmap 6 tháng đầu không?”*

**Câu candidate thường gặp (để phỏng viên chuẩn bị):**
1. Team hiện dùng stack gì (model registry, deploy, GPU)?
2. Thử việc/đánh giá thế nào sau 1–3 tháng?
3. Cơ hội học hỏi & mentorship?

**Điểm phỏng viên:** candidate hỏi câu cụ thể về **công việc thật** > câu chỉ về lương/lịch nghỉ (câu đó vẫn OK nhưng chưa đủ depth).

---

### Rubric Script A (chấm 1–5)

| Tiêu chí | 1–2 (Reject) | 3 (Pass) | 4–5 (Strong) |
|---|---|---|---|
| ML fundamentals | Gọi tên thuật ngữ sai; không biết overfitting | Bias-variance, metric, leakage ở mức cơ bản | Follow-up sâu; gắn được với project thật |
| Coding | Không viết được precision/recall | Code đúng, hơi chậm | Sạch, edge case, giải thích độ phức tạp |
| System design | Không clarify, chỉ nói “dùng model” | Pipeline đủ 3 tầng + 1 trade-off | Cân FP/FN, feedback loop, monitor |
| Behavioral | Không có STAR | STAR đủ, có bài học | Có số liệu/impact, tự nhận vai trò rõ |

**Pass band:** tổng ≥ 12/20, không có tiêu chí nào = 1.

---

## Script B — Mid-level LLM Engineer (45 phút)

**Vị trí mẫu:** Mid-level LLM / GenAI Engineer (2–4 năm)
**Đánh giá:** Design RAG/app LLM production được, eval có khoa học, prompt & context engineering vững, biết trade-off cost/latency/quality.
**Tài liệu ôn:** `ai_engineer_interview/04_llm_rag.md`, `05_ai_system_design.md`, `09_agentic_ai.md`, `10_model_debugging.md` · AIBook: Chapter 16 (NLP/Attention), handsonllm, Chapter 23 (Eval), 24 (Security), 25 (Agents), 26 (Observability), 27 (Prompt), 28 (Quantization)

### Block 1 — Opening (5 phút)

**Interviewer:**
1. Giới thiệu product LLM của team (1 phút) — ví dụ: internal copilot, customer support bot.
2. *“Project LLM gần nhất của bạn: use case, scale (tokens/ngày), và metric chính?”*
3. *“Bạn đã từng phải chọn giữa GPT-class API model vs open-source model self-host chưa? Tiêu chí?”*

**Điểm mong đợi:**
- Nêu được **use case + quality metric (eval) + latency/cost**.
- Trade-off: quality vs cost vs data privacy vs latency; không nói “cái nào cũng được”.
- Biết rõ phần mình sở hữu (pipeline, prompt, eval, serving?).

**Follow-up:** *“Bạn đo ‘model trả lời hay’ bằng cách nào trước khi ship?”*
**Dấu hiệu đỏ:** Chỉ nói “dùng LangChain/RAG”; không có eval; chưa từng quan tâm cost.

---

### Block 2 — Technical deep-dive (15 phút)

#### 2.1 LLM & RAG (bắt buộc)

**Q1 — RAG pipeline end-to-end** ⭐
> *“Mô tả RAG pipeline cho **hỗ trợ khách hàng nội bộ** (FAQ + policy 5.000 trang PDF). Input: câu hỏi user. Output: câu trả lời có trích dẫn.”*

**Điểm mong đợi:**
1. **Ingest:** parse PDF → chunk (500–1000 tokens, overlap) → embed → vector DB (pgvector/Qdrant).
2. **Retrieve:** hybrid search (BM25 + dense), top-k, rerank (cross-encoder) nếu cần.
3. **Generate:** prompt template với sources + strict “không bịa”; citation format.
4. **Post:** answer validation, fallback “không tìm thấy” khi score thấp.
5. **Eval:** golden set, faithfulness, answer relevance, retrieval hit@k.

**Follow-up A:** *“Khi nào RAG thua fine-tuning? Bạn chọn gì cho domain jargon mới?”*
**Follow-up B:** *“Chunk size lớn vs nhỏ — ảnh hưởng thế nào tới recall và cost?”*
**Tham chiếu:** `04_llm_rag.md` · Chapter 23.1 Golden Sets & Eval Harness · Chapter 27 Advanced Prompt Engineering.

**Q2 — Hallucination & grounding**
> *“User hỏi giá gói Pro; model bịa số. Bạn debug từ đầu đến cuối.”*

**Điểm mong đợi:**
- Retrieval miss → wrong docs → prompt thiếu “chỉ trả lời từ context” → model yếu.
- Actions: threshold retrieval, cite source IDs, structured output (JSON schema), post-hoc NLI/faithfulness check, restrict tools to policy DB.
- Không chỉ “add temperature=0”.

**Tham chiếu:** `10_model_debugging.md` · Chapter 24 — Prompt Injection / security.

#### 2.2 Prompt & context (chọn 1)

**Q3 — Prompt engineering**
> *“Viết prompt hệ thống cho assistant trả lời ticket support theo template JSON {answer, confidence, escalate:boolean}. Tại sao JSON thay vì text tự do?”*

**Điểm mong đợi:** system prompt + few-shot 1–2 example + output schema + escalation rule; JSON parse được → reliable downstream; chống injection bằng cách tách user content.

**Q4 — Token & cost**
> *“Ứng dụng 50.000 request/ngày, prompt trung bình 8.000 tokens. Ước cost nếu dùng model $0.50/1M input tokens. Bạn cắt gì trước?”*

**Điểm mong đợi:**
- Input cost ≈ 50k × 8k = 400M tokens/ngày → ~$200/ngày input (chỉ input).
- Cắt: cache common system prompt, retrieval top-k smaller, rerank trước khi đưa context, prompt compression, tiered model (small model cho easy query).
**AIBook:** Chapter 28 — Model Compression & Quantization (khi self-host).

#### 2.3 Agentic (nếu JD có agents)

**Q5 — Tool calling**
> *“Agent gọi `get_order_status(order_id)`. Khi tool lỗi / user mơ hồ order_id, thiết kế thế nào?”*

**Điểm mong đợi:** validate args, clarify turn với user, retry với backoff, timeout, log tool I/O, human-in-the-loop cho hành động nhạy cảm (refund).
**Tham chiếu:** Chapter 25.1 ReAct → Stateful Agents (LangGraph) · `09_agentic_ai.md`.

---

### Block 3 — System design (10 phút)

**Bài:** *Thiết kế **customer support copilot** — agent đọc CRM + policy, trả lời và escalate ticket sang human.*

**Khung gợi ý:**

```
User ticket
   │
   ▼
[Classifier intent] ──simple──► [FAQ RAG top-3] ──► answer + cite
   │complex
   ▼
[Agent loop] → tools: search_policy, get_customer, create_refund_draft
   │                ↓
   │          [Guardrails + PII redact]
   ▼
[Escalate UI: draft reply cho human agent]
   │
   ▼
[Eval harness] + [Traces] + [Feedback] → weekly prompt/regen
```

**Điểm mong đợi:**
1. **Clarify:** languages (VI/EN)? latency p95? refund có cần human approve? data residency?
2. **Routing:** cheap classifier / rules trước agent — tiết kiệm cost.
3. **RAG + tools:** retrieval policy, tool schema rõ, sandbox write ops.
4. **Safety:** prompt injection (customer email chèn lệnh), PII redaction, allowlist tools.
5. **Quality:** golden set theo intent, offline eval trước mỗi prompt change, online feedback (thumbs).
6. **Obs:** trace span per tool, token/cost dashboard.
7. **Latency:** parallel tool calls, streaming token, cache policy hit.

**Follow-up:** *“Số ticket tự động resolve 40% → 60% thì bạn tối ưu ở đâu trước: prompt, retrieval, hay model?”*
**Tham chiếu:** Chapter 26 — Tracing & Observability cho LLM App · Chapter 24 — security · `05_ai_system_design.md`.

---

### Block 4 — Behavioral (10 phút)

**Q1 — Eval-driven decision**
> *“Khi PM muốn đổi sang model mới ‘nghe đồn hay hơn’, bạn phản hồi thế nào trong 1 tuần?”*

**Điểm mong đợi:** không vibes — dựng golden set representative, offline metrics (faithfulness, task success), cost/latency side-by-side, shadow traffic hoặc A/B; recommendation có số.

**Q2 — Incident LLM**
> *“Chatbot trả lời sai chính sách và bị khách phàn nàn. 24h đầu bạn làm gì?”*

**Điểm mong đợi:** stop/mitigate (fallback, tắt feature), identify root cause (retrieval hit? stale doc? prompt?), fix + regression test, postmortem không blame, thêm monitor.

**Q3 — Trade-off với PM**
> *“PM muốn ship trong 3 ngày dù eval chưa đạt target. Bạn xử lý?”*

**Điểm mong đợi:** quantified risk (X% câu sai chính sách = Z ticket), đề xuất scope-down (chỉ intent A), guardrail/escalate, hoặc go-live với feature flag + metric rõ; không im lặng ship cũng không cứng đầu “không bao giờ”.

**Dấu hiệu đỏ:** Không biết eval; đổ lỗi “model ngu”; che incident; không cộng tác với PM.

---

### Block 5 — Candidate questions (5 phút)

**Gợi ý cho candidate (nếu hỏi ngược interviewer):**
1. Team đang dùng model/provider nào, self-host hay API?
2. Eval hiện tại có golden set chưa? Quy trình đổi prompt?
3. On-call LLM product thế nào?

**Điểm:** Candidate hỏi về **eval, on-call, data policy** = tín hiệu mid-level mạnh.

---

### Rubric Script B

| Tiêu chí | 1–2 | 3 | 4–5 |
|---|---|---|---|
| LLM/RAG depth | Chỉ biết “gọi API + embedding” | Chunk/retrieve/generate đủ flow | Hybrid search, rerank, faithfulness, fallback |
| Eval | “Test thử vài câu” | Golden set + 1–2 metric | Offline/online, slice theo intent, gate deploy |
| System design | Không có guardrail/trace | Pipeline + 1 risk | Cost routing, injection defense, observability |
| Behavioral | Không có incident story | STAR cơ bản | Mitigate → root cause → prevention có metric |

**Pass band:** ≥ 12/20; Q1 RAG **không được** = 1.

---

## Script C — Mid-level MLOps Engineer (45 phút)

**Vị trí mẫu:** Mid-level MLOps / ML Platform Engineer (2–4 năm)
**Đánh giá:** Deploy & operate model production được, CI/CD cho ML, monitoring drift/quality, reproducibility, container/cloud cơ bản.
**Tài liệu ôn:** `ai_engineer_interview/06_mlops.md`, `08_scenario_behavioral.md`, `05_ai_system_design.md` · AIBook: Chapter 19 (TF at scale), 20 (SQL), 21 (Docker), 22 (MLflow), 23 (Eval), 26 (Observability)

### Block 1 — Opening (5 phút)

**Interviewer:**
1. Giới thiệu platform/stack hiện tại (1 phút) — ví dụ: K8s, MLflow, feature store, batch vs online.
2. *“Bạn đã đưa model nào từ notebook đến production? Số request/ngày, team sở hữu, failure từng gặp?”*
3. *“‘MLOps’ với bạn nghĩa là làm gì trong 1 tháng đầu ở team mới?”*

**Điểm mong đợi:**
- Trải nghiệm **end-to-end**: train artifact → registry → serving → monitor.
- Nêu được scale (QPS, batch size) và **incident thật**.
- MLOps = reproducibility, deploy safety, monitoring, not chỉ “biết Docker”.

**Follow-up:** *“Bạn phân biệt ML engineer và MLOps responsibility ở team đó thế nào?”*
**Dấu hiệu đỏ:** Chỉ “có dùng Airflow/MLflow” nhưng không mô tả được flow; chưa từng on-call metric model.

---

### Block 2 — Technical deep-dive (15 phút)

#### 2.1 Serving & packaging (bắt buộc)

**Q1 — Model serving** ⭐
> *“Model chấm điểm tín dụng, batch 5.000 record/phút và online API p95 < 200ms. Bạn thiết kế serving?”*

**Điểm mong đợi:**
- Tách **batch path** (Spark/job, output warehouse) vs **online path** (FastAPI/Triton, autoscale).
- Artifact versioning: load model theo `model_registry`, health check, cold start (preload, memory vs GPU).
- Batch: idempotent write, retry, late data.
- Online: timeout, circuit breaker, fallback model/rule.
- Latency budget: preprocess + inference + network; measure each span.
**AIBook:** Chapter 19 — Training & Deploying TensorFlow at Scale · Chapter 21 Dockerfile multi-stage.

**Q2 — CI/CD cho ML**
> *“PR đổi feature code: pipeline CI cần chạy những gì trước khi merge?”*

**Điểm mong đợi:**
1. Unit test code + lint.
2. **Data validation** (schema, null rate, drift vs last week).
3. **Train on subset** / smoke train, metric gate (e.g. AUC ≥ baseline − 0.01).
4. **Eval golden set** (nếu có) + integration test inference API.
5. Build Docker image, SBOM/scan, deploy staging → canary → prod.
- Không chỉ `pytest` code model.
**Tham chiếu:** Chapter 22 — Experiment Tracking MLflow · `06_mlops.md`.

#### 2.2 Monitoring & drift (bắt buộc)

**Q3 — Drift & quality**
> *“Hôm qua online accuracy (từ label trễ) giảm 8%. Dashboard còn gì khác để chẩn đoán nhanh?”*

**Điểm mong đợi:**
- **Input drift:** feature PSI/KS, embedding drift, categorical share.
- **Prediction drift:** score distribution, positive rate.
- **Performance drift:** delayed labels, precision@k, business metric (conversion).
- **System:** latency, error rate, 5xx, queue lag, GPU mem.
- Playbook: compare slices (device, region), rollback, retrain trigger, check data pipeline upstream (null flood, schema change).
**Tham chiếu:** Chapter 26 Tracing & Observability · `10_model_debugging.md`.

#### 2.3 Reproducibility / experiment (chọn 1)

**Q4 — Experiment tracking**
> *“Làm sao reproduce chính xác run đã deploy 3 tháng trước?”*

**Điểm mong đợi:** git SHA + data snapshot/hash + env (lockfile/container digest) + hyperparams + seed + model artifact URI trong registry; MLflow/DVC; immutable tags.

**Q5 — GPU/cost (nếu JD)**
> *“Training job kẹt 4h ở epoch 3/10; team burn GPU. Bạn xử lý?”*

**Điểm mong đợi:** check dataloader bottleneck, mixed precision, smaller batch/grad accum, checkpoint resume, spot instance + fault tolerance, profiler; không chỉ “mua card lớn hơn”.

---

### Block 3 — System design (10 phút)

**Bài:** *Thiết kế **MLOps platform nội bộ** cho 5 team: train, register, deploy, monitor 50 models.*

**Khung gợi ý:**

```
Git ──CI──► Train job (K8s/Spot)
              │ logs, metrics, data snapshot
              ▼
         [MLflow / Registry] ──approve──► Staging serve
              │                              │
              │                         canary 5%
              ▼                              ▼
         Feature store ◄── online store ── Prod API / Batch
              │                              │
              └──── drift/quality jobs ◄────┘
                          │
                          ▼
                    Alert + dashboard + retrain queue
```

**Điểm mong đợi:**
1. **Clarify:** số team, batch vs online, compliance, GPU budget, existing tools.
2. **Training:** job queue, resource quotas, experiment isolation.
3. **Registry:** model + metrics + data version + approval stage.
4. **Deploy:** blue/green or canary, automatic rollback on error rate.
5. **Feature parity:** same transform code train/serve (skew).
6. **Monitoring SLO:** availability, p95, quality lag; alert on business KPI.
7. **Multi-tenant:** namespace per team, RBAC, cost showback.
8. **Repro:** one-click rollback to model vN.

**Follow-up:** *“Feature store bắt buộc không? Khi nào không cần?”*
**Tham chiếu:** `05_ai_system_design.md` · Chapter 19 scale · Chapter 22 MLflow.

---

### Block 4 — Behavioral (10 phút)

**Q1 — Production incident** ⭐ (STAR bắt buộc)
> *“Kể incident model/ML pipeline worst nhất bạn xử lý: detection → action → root cause → prevention.”*

**Điểm mong đợi:**
- Detection: monitor/alert hoặc user report.
- Mitigation: rollback, disable feature, fallback.
- Root cause cụ thể (bad deploy, data bug, schema, leak).
- Prevention: test, canary, better alert — có owner + timeline.

**Q2 — Trade-off kỹ thuật**
> *“Team muốn self-host model 70B thay vì API vì ‘tiền rẻ hơn’. Bạn phân tích những gì?”*

**Điểm mong đợi:** TCO = GPU + eng time + on-call + utilization; latency/quality gap; ops maturity; break-even volume; pilot measurement — không quyết theo cảm tính.

**Q3 — Cross-team conflict**
> *“Data team đổi schema feature mà không báo; model online fail. Bạn làm gì với process?”*

**Điểm mong đợi:** fix production trước, then contract (schema registry, breaking-change policy, integration test in data pipeline), postmortem blameless — không chỉ chửi Slack.

**Dấu hiệu đỏ:** Che dấu incident; không có prevention; “team đó sai” không có action item.

---

### Block 5 — Candidate questions (5 phút)

**Gợi ý candidate:**
1. Stack hiện tại: orchestration, registry, feature store?
2. On-call rotation và runbook?
3. Quy trình approve model vào production?

**Điểm:** Hỏi **rollback, on-call, data contracts** = mid MLOps mindset.

---

### Rubric Script C

| Tiêu chí | 1–2 | 3 | 4–5 |
|---|---|---|---|
| Serving | “Dùng FastAPI là xong” | Batch + online, versioning | Budget latency, fallback, canary |
| CI/CD ML | Chỉ unit test | Thêm smoke train + gate | Data validation + eval + progressive delivery |
| Monitoring | Chỉ CPU/GPU alert | Prediction/input drift cơ bản | Delayed label, slice, playbook rõ |
| Behavioral | Không có incident | STAR đủ | Detection→mitigation→prevention có owner |

**Pass band:** ≥ 12/20; Q1 serving **và** Q3 monitoring không được cùng = 1.

---

## 📎 Bảng trích dẫn AIBook ↔ khối phỏng vấn

| Khối | AIBook lesson / chapter | File phỏng vấn liên quan |
|---|---|---|
| ML core (Junior) | Ch.2 End-to-End ML, Ch.3 Classification, Ch.4 Training Models, Ch.6 Trees, Ch.7 Ensembles | `01_ml_fundamentals.md`, `07_coding_algorithms.md` |
| Unsupervised / dim. | Ch.8 PCA, Ch.9 K-Means/GMM/DBSCAN | `01_ml_fundamentals.md` |
| Deep learning | Ch.10–15 Keras/RNN/CNN | `02_deep_learning.md` |
| NLP / Transformer | Ch.16 NLP with Attention | `04_llm_rag.md`, Script B |
| Deploy scale | Ch.19 TF at Scale | Script C, `06_mlops.md` |
| SQL | Ch.20 SQL Fundamentals | Script A Q4 |
| Docker ML service | Ch.21 Dockerfile multi-stage | Script C Q1/Q2 |
| Experiment tracking | Ch.22 MLflow | Script C Q4 |
| Eval harness | Ch.23 Golden Sets | Script B eval, Script C CI gate |
| LLM security | Ch.24 Prompt Injection | Script B guardrails |
| Agents | Ch.25 ReAct → LangGraph | Script B Q5 |
| Observability | Ch.26 Tracing | Script B design, Script C Q3 |
| Prompt eng. | Ch.27 Advanced Prompt | Script B Q3 |
| Compression | Ch.28 Quantization | Script B cost / Script C GPU |

---

## ✅ Checklist trước ngày phỏng vấn (ứng viên)

- [ ] Diễn tập đủ 3 script × 45 phút (đổi vai).
- [ ] Viết tay confusion matrix metrics + stratified split (Script A Q3).
- [ ] Vẽ RAG pipeline trên giấy trong ≤ 5 phút (Script B).
- [ ] Nghiên cứu 1 incident STAR thật của mình (Cả 3 script).
- [ ] Chuẩn bị 3–5 câu hỏi ngược cho interviewer.
- [ ] Ôn `ai_engineer_interview/` theo level: Junior → `01,03,07`; LLM → `04,05,09`; MLOps → `06,08,10`.

## 📎 Checklist trước ngày phỏng vấn (interviewer)

- [ ] Chọn đúng rubric role; chấm **trước** khi quyết pass/fail.
- [ ] Bám timer; ưu tiên follow-up hơn đọc hết câu.
- [ ] Ghi quote câu trả lời ứng viên vào rubric (không ghi cảm tính chung chung).
- [ ] System design: để candidate clarify ≥ 2 phút trước khi gợi ý.
- [ ] Behavioral: yêu cầu **Result** nếu applicant bỏ qua.

---

*Tài liệu dùng nội bộ để luyện phỏng vấn. Bổ sung câu hỏi mới vào `ai_engineer_interview/` rồi link về script này.*
