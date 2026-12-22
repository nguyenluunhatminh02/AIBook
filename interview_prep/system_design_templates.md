# System Design Templates cho AI Systems — Tài liệu ôn phỏng vấn

> **Cách dùng:** 5 template dưới đây là khung trả lời có cấu trúc cho vòng system design phỏng vấn AI Engineer. Mỗi template gồm đúng 6 phần: **Requirements → High-level design → Components → Data flow → Scaling → Trade-offs**. Ứng viên nên trình bày theo đúng thứ tự này, đặt câu hỏi làm rõ trước khi vẽ sơ đồ, và luôn nêu con số ước lượng (QPS, latency, dung lượng) thay vì nói chung chung.
>
> **Nguyên tắc chung khi trả lời:**
> 1. Clarify requirements trước (functional + non-functional + scale) — mất 2-3 phút hỏi là đầu tư đúng.
> 2. Vẽ high-level design trước, đi sâu component sau — interviewer muốn thấy tư duy hệ thống, không phải thuộc tên service.
> 3. Luôn tách **offline path** (training, batch feature) và **online path** (inference, serving).
> 4. Kết thúc bằng trade-off có chủ đích: biết mình đang hy sinh gì.
> 5. Liên hệ bài học AIBook khi được hỏi sâu về thành phần nào đó (mục "Tham chiếu AIBook" cuối mỗi template).

---

## Mục lục

| # | Template | Độ khó gợi ý | Thời lượng gợi ý |
|---|---|---|---|
| 1 | [Recommendation System](#template-1--recommendation-system) | 3 sao | 35-45 phút |
| 2 | [Real-time Chatbot (LLM)](#template-2--real-time-chatbot-llm) | 3 sao | 35-45 phút |
| 3 | [Content Moderation](#template-3--content-moderation) | 2-3 sao | 30-40 phút |
| 4 | [Fraud Detection](#template-4--fraud-detection) | 3 sao | 35-45 phút |
| 5 | [Demand Forecasting](#template-5--demand-forecasting) | 2-3 sao | 30-40 phút |

**Framework chung áp dụng cho mọi template:**

```
Clarify → Estimate (QPS, storage, latency) → High-level design (ASCII)
→ Deep-dive từng component → Data flow (offline/online) → Scaling → Trade-offs
```

---

## Template 1 — Recommendation System

**Bài toán điển hình:** "Thiết kế hệ thống gợi ý sản phẩm cho sàn thương mại điện tử 50 triệu sản phẩm, 20 triệu MAU."

### 1.1 Requirements

**Clarify questions (hỏi interviewer trước khi vẽ):**
- Gợi ý ở đâu: homepage, trang danh mục, trang sản phẩm ("khách mua X cũng mua Y")? Loại nào quan trọng nhất?
- Mục tiêu tối ưu: CTR, conversion, GMV, time-on-site? Có multi-objective không?
- Sản phẩm mới (cold start) quan trọng đến mức nào?
- Ngân sách latency cho serving: p99 dưới bao nhiêu ms?
- Có need real-time personalization (dựa trên session hiện tại) không hay batch đủ?

**Functional requirements:**
- Hiển thị danh sách gợi ý cá nhân hóa theo user khi mở app/trang
- Xử lý cold start cho user mới và item mới
- Hỗ trợ business rules: filter đã mua, lọc hàng cấm, đa dạng seller/category
- A/B testing framework để đo impact của từng thay đổi model

**Non-functional requirements (số liệu ví dụ — luôn nêu giả định):**
- **Latency:** p99 < 100-200 ms cho toàn bộ pipeline gợi ý (retrieval + ranking)
- **QPS:** 20 triệu MAU × ~10 phiên/ngày × 3 page view gợi ý / 86400s ≈ **70 QPS trung bình, peak 3-5× ≈ 200-350 QPS**
- **Availability:** 99.9% — gợi ý down không được chặn luồng chính của app (fallback sang popular items)
- **Throughput training:** vài triệu sample/ngày, retrain ranking hàng ngày/hàng tuần, refresh embeddings theo giờ

**Capacity estimate (công thức interview nên viết ra):**
- Catalog: 50M items × embedding 256 chiều × float32 = 50M × 1KB ≈ **50 GB** vector (fit RAM của 1-2 instance hoặc distributed FAISS)
- Event stream: 20M MAU × 50 event/ngày = **1 tỷ event/ngày** ≈ 12K event/s → Kafka partition theo user_id

### 1.2 High-level design

```
                         ┌────────────────────────────────────────────┐
                         │              OFFLINE (batch)               │
                         │                                            │
  User events ──Kafka──► │  Event Lake (S3/BigQuery)                  │
  (click, view, purchase)│       │                                    │
                         │       ├─► Feature Pipeline (Airflow/dbt)   │
                         │       │      └─► Feature Store (batch)     │
                         │       ├─► Training jobs (retrieval, rank)  │
                         │       └─► Model Registry (MLflow)          │
                         │              └─► Export:                   │
                         │                   • ANN index (FAISS/HNSW)│
                         │                   • Ranking model (ONNX)  │
                         └────────────────────────────────────────────┘

                         ┌────────────────────────────────────────────┐
                         │              ONLINE (serving)              │
  App ──► API Gateway ──►│  Recommendation Service                    │
                         │   1. Candidate Retrieval                  │
                         │      (two-tower + ANN, ~10-30 ms)         │
                         │   2. Feature join (Feature Store online)  │
                         │      (Redis/Feast, ~5 ms)                 │
                         │   3. Ranking (GBDT/neural, top-100→top-10)│
                         │      (~20-50 ms)                          │
                         │   4. Re-rank + business rules             │
                         │      (diversity, filter, ~5 ms)           │
                         └────────────────────────────────────────────┘
                                    │
                                    ▼
                         Response: 10 recommendations + tracking IDs
                                    │
                                    └─► Impression log ──► Kafka ► Offline (đóng vòng)
```

### 1.3 Components

| Component | Vai trò | Lựa chọn phổ biến | Ghi chú interview |
|---|---|---|---|
| **Event collection** | Ghi impression, click, purchase, dwell time | Kafka / Kinesis | Phân tầng event: impression (negative), click, conversion — thiếu impression thì không train được |
| **Feature Store** | Centralize feature, đảm bảo train/serve parity | Feast, Tecton, Redis + custom | Batch features (lịch sử 30 ngày) + real-time features (view 5 phút gần nhất) |
| **Candidate retrieval** | Giảm 50M item → ~1.000 candidate | Two-tower model + ANN (FAISS, ScaNN, Pinecone) | ANN index phải rebuild khi embedding đổi — điểm follow-up hay hỏi |
| **Ranking model** | Sắp xếp chính xác ~100 → top-10 | LightGBM / XGBoost (baseline) → Deep & Cross / DLRM (deep) | Bắt đầu GBDT, giải thích vì sao nâng cấp neural khi feature crossing phức tạp |
| **Re-ranking** | Diversity, business rules, exploration | MMR, rule engine | Đừng bỏ qua: ranking score cao nhất chưa chắc là list tốt nhất |
| **Model training** | Huấn luyện retrieval + ranking | Spark / Airflow + PyTorch | Negative sampling: random + hard negative (in-batch, sampled softmax) |
| **A/B & evaluation** | Đo online/offline | Offline: recall@K, NDCG; Online: CTR, CVR, GMV | Luôn trả lời cả 2 loại metric — interviewer sẽ hỏi "bạn đo bằng gì?" |
| **Fallback** | Model serving fail | Popular items / cache gần nhất | Availability 99.9% nghĩa là phải có degradation path |

### 1.4 Data flow

**Offline (training):**
1. User interactions stream → Kafka → data lake (parquet/Iceberg).
2. Feature pipeline chạy theo lịch (Airflow): aggregations (user CTR 7/30 ngày, item popularity), hội tụ với feature store.
3. Training set sinh từ logged impressions (có cả positive lẫn negative) — **nhớ lấy cả click lẫn non-click, không chỉ positive**.
4. Train retrieval model → export embeddings → build ANN index; train ranking model → export to ONNX/TorchServe.
5. Promotion: model mới vào Model Registry → shadow deploy → canary → serve.

**Online (inference):**
1. Request `(user_id, context, page)` đến Recommendation Service.
2. Lấy real-time features từ Redis (session hiện tại) + batch features từ feature store.
3. Retrieval: encode user query vector → ANN top ~1.000 candidates (mỗi item có precomputed embedding).
4. Join features cho từng candidate → ranking model → top-100.
5. Re-rank (diversity, rules) → trả về top-10 kèm `impression_id`.
6. Client log impression → đóng vòng data cho training.

**Latency budget (ví dụ p99 150 ms):**

```
gateway 5ms | feature fetch 10ms | retrieval 30ms | feature join 20ms
| ranking 60ms | re-rank 10ms | serialization 5ms | network 10ms
```

→ Nếu vượt budget: precompute user embedding (cache theo session), gộp feature fetch song song, giảm số candidate.

### 1.5 Scaling considerations

- **Horizontal scale serving:** stateless Recommendation Service đằng sau load balancer; ANN index replicas riêng (read-heavy) — mỗi replica cần ~50-100 GB RAM tùy cấu hình index.
- **Partition ANN index:** theo locale/category nếu catalog lớn hơn RAM 1 node; hoặc distributed ANN (ScaNN, FAISS shard + router).
- **Sharding feature store:** Redis Cluster theo `user_id`; item features theo `item_id` — tránh hot key (item viral).
- **Training scale:** incremental training hàng ngày thay vì full retrain nếu data quá lớn; embedding refresh theo batch (ví dụ 4 giờ/lần) thay vì real-time cho mọi item.
- **Cold start khi scale:** item mới chưa có interaction → content-based embedding (text + image encoder) thay vì collaborative signal.
- **Feedback loop / popularity bias:** model chỉ gợi ý item đã popular → item mới chết. Mitigate: exploration rate (ε-greedy / bandit), guarantee slot cho item mới.
- **Multi-region:** feature store và ANN index replicate theo region; training central nhưng serving regional để giảm latency.

### 1.6 Trade-offs

| Quyết định | Bên A | Bên B | Khi nào chọn gì |
|---|---|---|---|
| Retrieval: two-tower vs collaborative filtering cổ | Generalization tốt, online ANN được | Đơn giản, giải thích được | CF cổ làm baseline nhanh; two-tower khi catalog lớn & cần content features |
| Ranking: GBDT vs neural | Nhanh, ít data, interpretable | Cross features phức tạp, cải thiện CTR cuối | Bắt đầu GBDT; neural khi đủ data + team ML vững |
| Real-time feature vs batch feature | Cá nhân hóa cao, phức tạp | Đơn giản, trễ hơn | Batch làm xương sống; real-time chỉ cho session signals |
| Precompute vs compute-on-request | Latency thấp, tốn storage/staleness | Luôn fresh, nặng hơn | Embedding item precompute; user embedding cache theo session |
| Single model vs 2-stage (retrieval + ranking) | Đơn giản | Scale được 50M catalog | >100K item bắt buộc 2-stage — bottleneck là scoring 50M item/request |

**Dấu hiệu đỏ khi trả lời:** chỉ nói "dùng vector DB" mà không phân biệt retrieval/ranking; không nêu latency budget; không đề cập cold start và feedback loop; không nói cách đo lường (offline metric + A/B).

### Tham chiếu AIBook

- `ai_engineer_interview/05_ai_system_design.md` — Câu hỏi 3: thiết kế recommendation end-to-end (đúng template này, có tình huống CTR giảm).
- `ai_engineer_interview/04_llm_rag.md` — Câu hỏi 3: embedding, ANN (HNSW/IVF), cosine vs dot — dùng cho bước retrieval.
- Bài 9.1-9.10 (`chapter9_*`): clustering làm baseline segment user/item.
- Bài 13.14: TF Hub Sentence Embeddings — content-based embedding cho cold start.
- Bài 28.3: Vector Databases Deep Dive — index selection cho ANN serving.
- Bài 7.5-7.10 (`chapter7_*`): Random Forest / ensemble làm ranking baseline.
- Bài 22.4-22.5: Evaluation report, drift detection — theo dõi model production.

---

## Template 2 — Real-time Chatbot (LLM)

**Bài toán điển hình:** "Thiết kế chatbot LLM phục vụ 50.000 user đồng thời, streaming token, kiểm soát chi phí, không sập khi traffic spike."

### 2.1 Requirements

**Clarify questions:**
- Loại chatbot: customer support (RAG trên tri thức nội bộ) hay open-domain? Có cần tool use / function calling không?
- Model: vendor API (OpenAI, Anthropic) hay self-host? Đã có commitment chi phí chưa?
- Yêu cầu streaming: user có nhìn thấy token sinh ra theo thời gian thực không?
- Ngôn ngữ chính? (tiếng Việt tokenization kém hơn → đắt hơn, xem Bài 04.)
- Compliance: dữ liệu conversation có được gửi ra vendor không?

**Functional requirements:**
- Hội thoại nhiều lượt với context (memory theo session, có thể TTL vài giờ/ngày)
- Streaming token (SSE) để time-to-first-token (TTFT) thấp
- Optional: RAG trả lời theo tài liệu nội bộ; tool use (truy vấn DB, đặt vé...)
- Guardrail output: chặn PII leak, nội dung cấm; moderation input
- Đánh giá & logging: ghi trace mỗi request để eval (golden set, LLM-as-judge)

**Non-functional requirements (ví dụ):**
- **Latency:** TTFT p95 < 1-2 s; total response tùy độ dài output
- **Concurrency:** 50.000 user đồng thời không nghĩa là 50.000 request/giây — cần clarify: giả sử peak 5.000 concurrent sessions, mỗi session 1 request/10 s → **~500 QPS peak**
- **Availability:** 99.9%; degradation: fallback model nhỏ / cached answer
- **Cost:** budget rõ ràng — `cost/request = (input_tokens × $in + output_tokens × $out) / 1M`

**Capacity estimate (mẫu phỏng vấn — xem chi tiết câu hỏi 2 của `05_ai_system_design.md`):**
- 100K user/ngày × 10 tin = 1M request/ngày → ~17 QPS avg, peak ×5 ≈ **85 QPS**
- Mỗi request: ~1.000 input tokens + 200 output tokens; model 7-13B sinh ~50 token/s/GPU → 1 GPU xử lý ~0,25 req/s (chưa batching); **continuous batching** cho 1 A100 phục vụ vài chục request đồng thời
- Quy tắc: nêu pipeline ước lượng + giả định, không chốt con số tuyệt đối

### 2.2 High-level design

```
 Client (Web/App)
    │  WebSocket / SSE (streaming token)
    ▼
 API Gateway ── auth, rate limit (token bucket/user), routing
    │
    ▼
 Orchestrator / Chat Service
    ├─► Session Store (Redis) — history N lượt gần nhất, TTL
    ├─► Semantic Cache ── hit? ──► trả response cũ (exact match > 0.95 similarity)
    │        │ miss
    ├─► Input Guardrails (moderation, prompt-injection check)
    ├─► [RAG optional] Retriever ── Vector DB (Pinecone/Qdrant) + rerank
    ├─► Prompt assembly (system prompt + history + retrieved context)
    │
    ▼
 Model Router ──► Vendor LLM API (primary)  ──stream──► SSE ──► Client
       │              │ circuit breaker, timeout 10-30s
       │              └─ fail ► Fallback model (smaller / self-host / template)
       └─ simple intents ► small model / distilled model (cost cut)
    │
    ▼
 Output Guardrails ──► response
    │
    ▼
 Async: Trace logger (prompt, tokens, latency, cost) ► Data Lake ► Eval/Finetune
```

### 2.3 Components

| Component | Vai trò | Lựa chọn | Ghi chú interview |
|---|---|---|---|
| **API Gateway** | Auth, rate limit, quota | Kong, Envoy, Cloud API GW | Token bucket theo user + theo tier (60 rpm, 200K token/phút) |
| **Orchestrator** | Điều phối pipeline hội thoại | FastAPI service / LangGraph | Tách khỏi model logic để swap vendor |
| **Session Store** | Context window management | Redis với TTL | Giữ N lượt gần nhất + summarize history cũ (map-reduce summary) để cắt token |
| **Semantic cache** | Trả lời câu hỏi trùng lặp | Redis + embedding similarity | Exact cache (normalize text) + semantic cache (cosine > 0,95); target hit 30-50% cho support bot |
| **RAG pipeline** | Trả lời theo tri thức nội bộ | Chunking + embedding + ANN + rerank | Liên `04_llm_rag.md`; quên rerank = chất lượng retrieval kém |
| **Model router** | Chọn model theo độ khó request | Rule-based intent / small classifier | Câu đơn giản → model rẻ; câu phức tạp → model mạnh |
| **Streaming layer** | Sinh token theo thời gian thực | SSE (đơn giản) / WebSocket | Phân biệt **TTFT** với **total latency** trong SLO |
| **Fallback & resilience** | Không sập khi vendor lỗi | Circuit breaker, timeout, queue | Timeout → "xin lỗi, thử lại" tốt hơn treo 60 s |
| **Guardrails** | Input/output safety | Moderation API, regex PII, LLM judge | Liên Bài 24.x (prompt injection), 28.5 (AI safety) |
| **Observability** | Trace, metrics, cost | OpenTelemetry, Langfuse, MLflow | Bài 26.1-26.2: tracing + SLO p95/p99 |

### 2.4 Data flow

**Online (mỗi message):**
1. User gửi message → Gateway xác thực, check rate limit (429 + Retry-After nếu vượt).
2. Orchestrator load session history từ Redis (hoặc summary nếu session dài).
3. Guardrail input: moderation, phát hiện prompt injection.
4. Cache lookup: exact → semantic (embedding similarity). Hit → stream response cũ (có thể vẫn stream giả để UX đồng nhất).
5. Miss → (nếu RAG) retrieve top-k chunks → rerank → assembly prompt.
6. Router chọn model → gọi vendor với `stream=true` → token về tới đâu đẩy SSE tới client tới đó.
7. Output guardrail → log trace (prompt, completion, tokens, latency, cost) bất đồng bộ.
8. Cập nhật session store.

**Offline:**
- Aggregate traces → dashboard cost/latency/error rate theo model, theo tier user.
- Golden set + LLM-as-judge (Bài 23.3) regression test trước khi đổi prompt/model.
- Sample hội thoại khó → fine-tune/distill model nhỏ (Bài 27.2) cho intent phổ biến.
- Weekly: recompute semantic cache embeddings nếu đổi embedding model.

### 2.5 Scaling considerations

- **Horizontal stateless:** Chat Service không giữ state cục bộ → scale theo CPU (I/O-bound khi chờ vendor, có thể scale bằng async concurrency nhiều hơn).
- **Rate limit distributed:** dùng Redis-based token bucket; sliding window thay vì fixed window để tránh burst đầu window.
- **Vendor quota:** phân bổ theo tier; queue ưu tiên (tier Pro đi trước) khi vượt quota — load shedding: drop/queue request tier thấp trước.
- **Autoscaling + pre-warm:** LLM service cold start chậm; scale trước theo lịch (peak giờ hành chính) và schedule-based scaling.
- **Cost scaling — đòn bẩy lớn nhất:**
  1. Semantic cache hit → giảm thẳng chi phí input;
  2. Prompt tối giản + prompt caching (provider hỗ trợ prefix cache cho system prompt dài);
  3. Rerank + smaller context (đừng nhét cả tài liệu vào prompt);
  4. Distillation: model nhỏ cho 60-80% request đơn giản;
  5. Cắt max output tokens.
- **Session growth:** history dài → token phình → summarize định kỳ; giới hạn hard window.
- **Multi-region:** gateway regional; vendor có thể multi-provider (primary/secondary) để tránh 1 vendor outage.

### 2.6 Trade-offs

| Quyết định | Bên A | Bên B | Khi nào chọn gì |
|---|---|---|---|
| Vendor API vs self-host | Nhanh, không lo ops, tính năng mới | Kiểm soát data, chi phí predictable ở scale lớn | Start với vendor; self-host khi >500K req/ngày hoặc data sensitivity cao |
| SSE vs WebSocket | Đơn giản, HTTP-compatible, đủ cho 1 chiều | Full duplex, phù hợp real-time 2 chiều | Chatbot 1 chiều: SSE đủ; voice/agent loop mới cần WS |
| Semantic cache on/off | Tiết kiệm 30-50% chi phí | Rủi ro trả lời cũ cho context mới | Bật cho support bot (câu cố định); tắt cho session-sensitive |
| Giữ full history vs summarize | Context đầy đủ | Token rẻ hơn, latency thấp hơn | Summarize sau ~10 lượt; giữ nguyên 3 lượt cuối |
| Single powerful model vs router nhiều model | Chất lượng đồng nhất | Chi phí thấp hơn nhiều | Router khi traffic lớn & intent phân rõ; single model khi traffic nhỏ |

**Dấu hiệu đỏ:** không phân biệt TTFT/total latency; không nêu cache strategy cụ thể (chỉ "dùng Redis"); quên rate limiting khi nói "50K concurrent"; không có fallback khi vendor down; bỏ qua chi phí per request.

### Tham chiếu AIBook

- `ai_engineer_interview/05_ai_system_design.md` — Câu hỏi 2 (ước lượng GPU cho chatbot), Câu hỏi 4 (chatbot LLM 50K user, streaming, cache, cost).
- `ai_engineer_interview/04_llm_rag.md` — tokenization, temperature/top-p, embedding/vector DB cho RAG.
- `ai_engineer_interview/09_agentic_ai.md` — tool use, guardrails khi chatbot gọi công cụ.
- Bài 16.12-16.14 (`chapter16_*`): BERT, HF pipeline, fine-tune DistilBERT — cho classification/routing.
- Bài 21.1-21.7 (`chapter21_*`): FastAPI ML service, Docker multi-stage, healthcheck, CI/CD — khung deploy chatbot service.
- Bài 24.1-24.5: prompt injection, tool abuse, sandboxing — guardrail cho chatbot.
- Bài 25.1-25.7: stateful agents, checkpointer, MCP, structured outputs — nếu chatbot cần agent/tool calling.
- Bài 26.1-26.2: tracing, metrics & SLOs cho LLM app.
- Bài 27.1-27.4: prompt engineering, fine-tuning, eval metrics, cost optimization.
- Bài 28.1: model compression & quantization — self-host rẻ hơn.

---

## Template 3 — Content Moderation

**Bài toán điển hình:** "Thiết kế hệ thống moderation nội dung cho mạng xã hội: 5 triệu post/ngày, text + image, cần chặn spam, hate speech, NSFW trước khi nội dung lên feed."

### 3.1 Requirements

**Clarify questions:**
- Loại nội dung: text, image, video? Video có cần real-time không (thường không — xử lý async)?
- Khoảng cách thời gian cho phép: post phải được duyệt trước khi hiển thị (pre-moderation) hay hiển thị rồi gỡ sau (post-moderation)?
- Ngôn ngữ: tiếng Việt + Anh? (moderation tiếng Việt khó hơn vì dữ liệu ít)
- Ngưỡng sai: false positive (gỡ nhầm bài lành) vs false negative (lọt bài xấu) — cái nào đắt hơn với platform?
- Scale: bao nhiêu post/giây peak? Có cần con người review (human-in-the-loop) không?

**Functional requirements:**
- Phân loại nội dung theo nhiều nhãn: hate speech, harassment, NSFW, spam/scam, misinformation (tùy policy)
- Risk score liên tục (0-1) + hành động theo ngưỡng: allow / limit reach / blur / remove / human review
- Appeals flow: user khiếu nại → human review queue
- Policy versioning: đổi policy không cần redeploy model
- Audit log toàn bộ quyết định (compliance)

**Non-functional requirements (ví dụ):**
- **Latency text:** p95 < 200-500 ms (pre-moderation không được block UX quá lâu)
- **Latency image:** p95 < 1-2 s, hoặc async với placeholder
- **Throughput:** 5M post/ngày ≈ 58 post/s avg, peak ×10 ≈ **580 post/s**; mỗi post có thể nhiều item (text + 4 ảnh) → ~2.000-3.000 classification/s peak
- **Recall trên harmful content:** target > 95% cho hạng mục critical (policy-driven)
- **Availability:** 99.95% — moderation down nghĩa là nội dung xấu tràn feed

### 3.2 High-level design

```
 Creator ──► Upload API ──► Object Storage (S3)
                    │
                    ▼
              Message Queue (Kafka)  ── pre-signed URL, metadata
                    │
        ┌───────────┴────────────┐
        ▼                        ▼
  Text Pipeline            Media Pipeline
  1. Normalize/lang detect  1. Download + decode
  2. Toxicity classifier    2. Image: NSFW/violence model
     (multi-label, per-      3. Video: sample frames (1 fps)
     policy category)           + audio transcript (ASR)
  3. Spam/scan pattern        then same as image/text
     (regex + ML)
        │                        │
        └───────────┬────────────┘
                    ▼
           Risk Fusion / Decision Engine
           (score tổng hợp theo policy config)
                    │
     ┌──────────────┼──────────────────┐
     ▼              ▼                  ▼
  score < t1     t1 ≤ score < t2    score ≥ t2
  Allow +        Limit / blur /      Remove + notify
  log            human review queue   + audit log
                    │
                    ▼
              Human Review Tool
              (khiếu nại + queue ưu tiên)
                    │
                    ▼
         Feedback loop: label mới ──► Retrain (weekly)
```

### 3.3 Components

| Component | Vai trò | Lựa chọn | Ghi chú interview |
|---|---|---|---|
| **Ingest & queue** | Tách upload khỏi moderation | Kafka | Pre-moderation: content chỉ publish ra feed sau khi decision |
| **Text classifier** | Multi-label toxicity | Fine-tuned transformer (XLM-R, BERT) | Multi-label vì 1 post có thể vừa spam vừa hate; tiếng Việt cần model riêng hoặc multilingual |
| **Image classifier** | NSFW, gore, logo scam | CNN/CLIP-based classifier | Không tin 1 model duy nhất — ensemble + threshold riêng từng nhãn |
| **Video pipeline** | Sample frame + audio | FFmpeg sampling + ASR | Không process từng frame — sampling 1 fps + keyframe đủ cho moderation |
| **Spam rules** | Pattern-based | Regex, URL blacklist, velocity rules | ML bắt cái mới, rules bắt cái chắc chắn — dùng cả hai |
| **Decision engine** | Ngưỡng theo policy | Config-driven (không hardcode) | Policy đổi → đổi config, không retrain; versioned |
| **Human review tool** | Review queue, appeals | Internal admin + priority queue | Active learning: ưu tiên sample model không chắc (uncertainty) |
| **Feedback & retrain** | Đóng vòng | Label store → weekly retrain | Hard negative mining từ appeal được overturn |
| **Audit & explainability** | Compliance, debugging | Log score + model version + top features | Phải trả lời được "vì sao bài này bị gỡ" |

### 3.4 Data flow

**Online (pre-moderation):**
1. User tạo post → Upload API tạo object trong S3 (chưa public) + enqueue message `{post_id, user_id, media_refs, text}`.
2. Worker pull từ Kafka:
   - Text: normalize (lowercase, strip emoji giữ meaning), language detect → classifier → score từng nhãn.
   - Image: download → resize → NSFW/violence model → score.
3. Decision engine tổng hợp theo policy: `risk = max(w_i × score_i)` hoặc rule union (nếu spam score > 0.9 → block bất kể score khác).
4. Quyết định ghi audit log + callback tới Post Service:
   - **Allow:** publish lên feed.
   - **Soft action:** publish nhưng giảm reach (downrank), blur media.
   - **Hard action:** remove, notify user, enqueue human review nếu user appeal.
5. Impression + action của human reviewer → label store.

**Offline:**
- Weekly: sample từ production (đặc biệt false positive từ appeal, false negative từ flagged-later) → label → retrain classifier.
- Shadow deploy: model mới score song song 1-2 tuần, so sánh agreement rate trước khi thay ngưỡng.
- Drift monitoring: distribution score theo ngày — spike = có chiến dịch spam mới hoặc model hỏng (Bài 22.5: PSI).

### 3.5 Scaling considerations

- **Queue-based decoupling:** ingestion không bao giờ block vì moderation chậm; scale workers theo lag Kafka.
- **Priority queue:** content của user lớn/verified + appeal → lane riêng; peak giờ cao điểm ưu tiên text (nhanh) trước media.
- **Model serving:** classifier trên GPU (batching) hoặc CPU ONNX cho model nhỏ; horizontal pods, autoscale theo queue depth.
- **Multilingual:** routing theo language detect → model per-language thay vì 1 model nặng cho mọi ngôn ngữ (tiếng Việt: XLM-R fine-tune trên dữ liệu tiếng Việt).
- **Video là bottleneck:** sampling + async — video có thể moderation trễ 5-10 phút nếu policy cho phép (post-moderation cho video).
- **Evasion:** adversarial (emoji, typo, ảnh write-text) → adversarial training, OCR text-in-image (đọc chữ trong ảnh trước khi classify).
- **Hot content viral:** 1 post share 100K lần chỉ moderation 1 lần ở nguồn — moderation tại creation point, không re-moderate mỗi share (nhưng re-check khi edit).

### 3.6 Trade-offs

| Quyết định | Bên A | Bên B | Khi nào chọn gì |
|---|---|---|---|
| Pre-moderation vs post-moderation | Chặn xấu trước khi lan | UX mượt, không queue | Text/high-risk: pre; video/huge scale: post với downrank |
| Precision-oriented vs recall-oriented | Ít gỡ nhầm bài lành | Bắt hết bài xấu | Critical (CSAM, terror): recall; hate-speech mờ: precision + human review |
| Rules + ML vs pure ML | Rules chắc chắn, ML linh hoạt | Pure ML học được novel | Luôn kết hợp: rules cho known patterns, ML cho novel |
| General multilingual model vs per-language | 1 model, ops đơn giản | Chất lượng ngôn ngữ hiếm tốt hơn | Start multilingual; thêm per-language khi volume ngôn ngữ đó đủ lớn |
| Human review 100% vs sampling | Không lọt | Rất đắt, chậm | Human cho high-uncertainty + high-impact + appeals; automation cho phần còn lại |

**Dấu hiệu đỏ:** không nói đến feedback loop với human labels; bỏ qua policy versioning (hardcode ngưỡng); không có audit log; tin 1 model cho mọi loại nội dung; quên adversarial/typo/evasion; không phân biệt pre/post moderation.

### Tham chiếu AIBook

- Bài 16.14: fine-tune DistilBERT trên IMDb — mẫu fine-tune text classifier cho toxicity.
- Bài 16.12-16.13: BERT fill-mask, HF pipeline — dùng pretrained classifier nhanh làm baseline.
- Bài 3.x (`chapter3_complete`): classification metrics — **precision/recall trade-off chính là trái tim moderation** (chọn threshold theo cost sai lầm).
- Bài 14.x (`chapter14_*`): CNN image classification, object detection — image NSFW pipeline.
- Bài 7.x: ensemble (RF/boosting) — kết hợp nhiều signal moderation.
- Bài 22.4-22.6: evaluation report, drift detection, runbook — vận hành moderation production.
- Bài 23.1-23.7: golden sets, eval harness, human eval — bộ đo chất lượng moderation.
- Bài 28.5: AI safety, red teaming, guardrails — test hệ thống trước khi launch.
- `ai_engineer_interview/08_scenario_behavioral.md` — tình huống đạo đức khi moderation gỡ nhầm.

---

## Template 4 — Fraud Detection

**Bài toán điển hình:** "Thiết kế hệ thống phát hiện gian lận cho sàn thanh toán: 10.000 giao dịch/giây, quyết định trong < 100 ms, tỷ lệ fraud ~0,1%."

### 4.1 Requirements

**Clarify questions:**
- Loại fraud: payment fraud, account takeover, promo abuse, chargeback? Fraud label đến từ đâu (chargeback trễ vài tuần)?
- QPS thực sự: 10.000 TPS là peak hay sustained? Có spike theo sự kiện (mega sale) không?
- Hành động khi phát hiện: decline ngay, step-up authentication, hay queue review?
- Ngân sách false positive: 1% false positive trên 10K TPS = 100 giao dịch hợp lệ bị chặn mỗi giây — rất đắt. Ngưỡng chấp nhận là bao nhiêu?
- Có cần explanation cho compliance/support không?

**Functional requirements:**
- Real-time risk score cho mỗi giao dịch trong < 100 ms (p99)
- Multi-signal: transaction features + user behavior + device + graph (collusion)
- Actions theo ngưỡng: allow / 3DS step-up / manual review / decline
- Rule engine cho policy mới nhanh (không chờ retrain)
- Case management: analyst review, feedback label
- Model retrain định kỳ với label muộn (delayed feedback)

**Non-functional requirements (ví dụ):**
- **Latency:** p99 < 100 ms cho toàn bộ scoring (feature + model)
- **Throughput:** 10K TPS peak → 1.5K TPS sustained; capacity dự phòng ×2
- **Recall (fraud catch rate):** > 90% ở mức review budget cho phép
- **Precision:** < 0,5% false decline (target doanh nghiệp — luôn hỏi interviewer con số này)
- **Availability:** 99.99% — nếu fraud service down: policy fail-open (cho qua) hay fail-closed (block tất cả)? **Luôn hỏi** — câu trả lời tùy risk appetite
- **Model freshness:** features realtime (velocity trong 1 phút gần nhất) + model retrain hàng ngày

**Capacity estimate:**
- Fraud rate 0,1% trên 10K TPS = **10 fraud/giây** cần bắt — cho thấy class imbalance cực đoan (1000:1)
- Feature store: 10K TPS × 100 features × 8 byte × giữ 24 giờ lịch sử velocity ≈ **hundreds of GB** — cần Redis/feature store chuyên dụng, không phải query DB mỗi request

### 4.2 High-level design

```
                         ┌──────────────────────────────────────────┐
                         │             OFFLINE                       │
  Fraud labels           │  Label warehouse (chargeback +14..45 ngày)│
  (chargeback,           │       │                                   │
   analyst, rules) ─────► │       ├─► Feature engineering (Spark)    │
                         │       ├─► Training (XGBoost + graph)     │
                         │       └─► Model Registry + approval      │
                         │              └─► Deploy (shadow→canary)  │
                         └──────────────────────────────────────────┘

  Payment API ──► Fraud Scoring Service (synchronous, <100ms)
                        │
                        ├─► Real-time Feature Store (Redis)
                        │     • user velocity (số giao dịch/5 phút)
                        │     • amount stats, device/session features
                        ├─► Rules Engine (fast path, <10ms)
                        │     • deny-list card/device/IP (bloom filter)
                        │     • hard rules: amount > limit, blocklist
                        ├─► ML Model (GBDT, <20ms inference)
                        │     • 200-500 features → P(fraud)
                        ├─► Graph features (optional, async/edge cache)
                        │     • shared device across accounts
                        └─► Decision fusion
                               │
          ┌────────────────────┼──────────────────┐
          ▼                    ▼                  ▼
     score < t_allow      t_allow..t_review   score ≥ t_decline
     Allow                Step-up 3DS /       Decline + notify
                          Manual review queue  + risk event log
                               │
                               ▼
                        Analyst Case Tool ──► labels ──► offline retrain

  Async: Risk Event Stream (Kafka) ──► Real-time monitoring dashboard
                                       └─► Model drift alerts
```

### 4.3 Components

| Component | Vai trò | Lựa chọn | Ghi chú interview |
|---|---|---|---|
| **Real-time feature store** | Velocity & behavior features | Redis Cluster, Feast | Features phải có cả ở train và serve — tránh train/serve skew (xem `10_model_debugging.md`) |
| **Rules engine** | Policy nhanh, hard blocks | Custom DSL / OPA / Drools-like | Rules cho known fraud rings đổi trong 1 giờ; ML cho novel |
| **ML scoring** | P(fraud) tổng hợp | LightGBM/XGBoost (chuẩn industry) | GBDT thắng neural ở fraud vì dữ liệu tabular + imbalanced + cần speed |
| **Graph analysis** | Phát hiện ring/collusion | Neo4j / in-process graph features | Shared device, IP, beneficiary giữa nhiều account — feature tính async, cache |
| **Device/session fingerprint** | Nhận diện giả mạo | Device SDK (JS/native) | Velocity theo device bắt được attack từ 1 IP/many cards |
| **Decision fusion** | Kết hợp rule + ML + score | Threshold matrix theo segment | Segmentation: VIP user ngưỡng khác user mới |
| **Case management** | Human review | Internal tool + queue | Analyst feedback = gold labels |
| **Label pipeline** | Xử lý label trễ | Airflow với watermark chargeback | **Delayed feedback** — chỉ train trên transaction đã có label đầy đủ (≥ 45 ngày) |
| **Monitoring** | Catch rate, false positive, drift | Custom dashboard + PSI | Alert khi fraud rate đột ngột = chiến dịch mới hoặc model hỏng |

### 4.4 Data flow

**Online (mỗi giao dịch, đồng bộ):**
1. Payment API gọi Fraud Scoring Service (sync, budget ~80 ms).
2. Deny-list check trước: bloom filter trong RAM cho card/device/IP known-bad — **fail fast** (1-2 ms).
3. Lấy real-time features từ Redis: số giao dịch 5/30 phút, số lần failed, amount z-score, device age.
4. Batch features từ feature store (lịch sử user, segment).
5. Rules engine chạy parallel với feature fetch.
6. ML model inference (GBDT ONNX, ~10-20 ms) → `p_fraud`.
7. Decision fusion theo policy + segment → allow / step-up / review / decline.
8. Ghi risk event (async Kafka) để monitoring; cập nhật velocity counters (write sau decision).

**Offline (training):**
1. Transaction stream → warehouse; join với chargeback label (trễ 14-45 ngày).
2. Point-in-time correct feature join — **chỉ dùng features tại thời điểm giao dịch, tránh leakage** (học từ tương lai = offline metric ảo).
3. Handle imbalance: scale pos_weight, focal loss, hay undersample negatives + calibration sau.
4. Train GBDT → evaluate: PR-AUC, recall@k với ngân sách review, **calibration** (score phải là xác suất để set ngưỡng).
5. Shadow deploy 1 tuần → canary 5% → full. So sánh catch rate và false positive rate.

### 4.5 Scaling considerations

- **Latency-critical path:** mọi thứ đồng bộ phải RAM/local: deny-list bloom filter, feature cache. Graph query network round-trip = chết latency → precompute graph features async.
- **Horizontal scale scoring:** stateless pods; Redis Cluster sharded theo user_id/card_hash.
- **Hot users:** user giao dịch 100 lần/phút (bot) — velocity counters phải atomic (INCR) và chống race condition.
- **Model size:** GBDT vài trăm MB — fit 1 instance, latency ổn định hơn neural lớn.
- **Class imbalance khi scale:** fraud patterns đổi theo thời gian (concept drift) — retrain hàng ngày với window sliding; monitor PSI theo feature (Bài 22.5).
- **Peak events (mega sale):** fraudsters tấn công đúng lúc peak → pre-scale theo lịch campaign; capacity ×2.
- **Fail mode:** quyết định fail-open/fail-closed phải explicit; nếu fail-open, bật rule tối giản (deny-list + velocity cap) khi service chết.
- **Regional data:** GDPR/PCI — feature và log PII cần tokenize, region isolation.

### 4.6 Trade-offs

| Quyết định | Bên A | Bên B | Khi nào chọn gì |
|---|---|---|---|
| Rules vs ML | Giải thích được, deploy nhanh | Học novel pattern | Rules cho hard block known-bad; ML cho unknown; kết hợp luôn |
| GBDT vs deep neural (tabular) | Nhanh, mạnh trên tabular, ít data hơn | Learned interactions sâu | GBDT là default fraud; deep khi có sequence behavior (clickstream) sequence model |
| Fail-open vs fail-closed | Không mất doanh thu | Không lọt fraud khi down | Hỏi risk appetite; thường fail-open + minimal rules |
| Sync full scoring vs async hybrid | Real-time decision | Đủ latency cho graph phức tạp | Sync: features + GBDT; async: graph enrichment cập nhật sau, dùng cho giao dịch kế tiếp |
| Threshold per-segment | VIP ít bị gỡ nhầm | Phức tạp hơn | Luôn nên — 1 global threshold tối ưu mọi segment là dấu hiệu non-senior |

**Dấu hiệu đỏ:** bỏ qua delayed labels (train trên data chưa có chargeback); không nói class imbalance; không có calibration (score không phải xác suất); quên point-in-time correct features; latency budget không được breakdown; không hỏi fail-open/fail-closed.

### Tham chiếu AIBook

- Bài 3.x: precision/recall, class imbalance, threshold selection — nền tảng chọn ngưỡng fraud.
- Bài 6.x (`chapter6_*`): Decision Trees / CART — tiền thân GBDT, giải thích được cho analyst.
- Bài 7.6-7.9: Gradient Boosting — mô hình fraud mặc định.
- Bài 9.x: clustering/GMM — phát hiện anomaly theo nhóm (unusual segment).
- Bài 11.2: gradient clipping, normalization — nếu dùng neural sequence model cho behavioral fraud.
- Bài 22.5: Drift Detection PSI & Isolation Forest — monitor fraud drift.
- Bài 22.4: Evaluation report, failure analysis — báo cáo catch rate cho stakeholder.
- Bài 18.x (`chapter18_*`): RL — bandit cho step-up auth policy (adaptive challenge).
- `ai_engineer_interview/10_model_debugging.md` — leakage, train/serve skew (bẫy kinh điển fraud).
- `ai_engineer_interview/03_statistics_probability.md` — base rate fallacy: fraud 0,1% → FPR 1% vẫn = 10 false alarm cho mỗi true alarm.

---

## Template 5 — Demand Forecasting

**Bài toán điển hình:** "Thiết kế hệ thống dự báo nhu cầu (demand forecasting) cho chuỗi bán lẻ 5.000 cửa hàng × 50.000 SKU, dự báo 28 ngày tới, hỗ trợ tồn kho và staffing."

### 5.1 Requirements

**Clarify questions:**
- Granularity: theo store-SKU, theo vùng, hay tổng company? (store-SKU = 5.000 × 50K = **250 triệu chuỗi** — phải clarify hierarchy)
- Horizon: 1 ngày, 28 ngày, 12 tháng? (mỗi horizon cần model khác nhau)
- Metrics chính: MAPE, WMAPE, pinball loss / quantile? Mục tiêu inventory cost hay service level?
- Có exogenous variables không: khuyến mãi, giá, thời tiết, ngày lễ, đối thủ?
- Cold start: store mới/SKU mới chưa có lịch sử?
- Tần suất retrain: daily? Tần suất forecast refresh?

**Functional requirements:**
- Dự báo theo granularity đã chọn cho horizon đã chọn, kèm uncertainty interval
- Hỗ trợ scenario: "nếu giảm giá 20%, demand đổi bao nhiêu?" (optional, interview có thể bỏ qua)
- Backtest trên lịch sử, compare với baseline (naive, seasonal naive)
- Feature store cho calendar, promotion, price, weather
- Output xuống hệ thống downstream: replenishment, workforce planning

**Non-functional requirements (ví dụ):**
- **Freshness:** forecast cập nhật tối thiểu 1 lần/ngày; item hot có thể intraday
- **Latency batch:** 250 triệu chuỗi forecast xong trong cửa sổ nightly **< 2 giờ** (SLA trước khi cửa hàng mở)
- **Accuracy target:** WMAPE cải thiện ≥ 10-20% so với seasonal naive baseline — **luôn nói so với baseline, không nói "MAPE 5%" suông**
- **Reproducibility:** cùng input → cùng forecast (audit, debug)
- **Cold start:** SKU mới vẫn dự báo được từ category/brand hierarchy

### 5.2 High-level design

```
                    ┌────────────────────────────────────────────────┐
                    │                 OFFLINE / BATCH                │
  POS/sales stream  │                                                │
  ──Kafka/extract──►│  Data Lake (parquet, partition theo date)      │
  promotions,       │       │                                        │
  prices, weather ─►│       ├─► Feature Pipeline (Airflow)           │
                    │       │     calendar, lags, rolling stats,     │
                    │       │     promo flags, weather, price elasticity
                    │       ├─► Training (hierarchical / per-series) │
                    │       │     backtest + model selection         │
                    │       └─► Batch Inference (Spark / Ray)        │
                    │              └─► Forecast table (28 ngày ×     │
                    │                  store-SKU + intervals)        │
                    │                     ├─► BI dashboard           │
                    │                     └─► Replenishment system   │
                    └────────────────────────────────────────────────┘

  Ad-hoc / API request (optional online):
  Forecast API ──► Feature join ──► Cached model ──► point forecast + PI
```

### 5.3 Components

| Component | Vai trò | Lựa chọn | Ghi chú interview |
|---|---|---|---|
| **Data ingestion** | POS, promo, price, weather, holiday | Kafka/CDC + batch extract | Promotion calendar là feature quan trọng nhất trong retail |
| **Feature pipeline** | Lag features, rolling mean/std, calendar | Airflow/dbt + Spark | Lag 7/28, day-of-week, month, is_holiday, days-to-holiday |
| **Baseline models** | Benchmark tối thiểu | Seasonal naive (sales cùng weekday tuần trước), Holt-Winters | **Không bao giờ ra thẳng deep model** — không beat baseline thì model fancy vô nghĩa |
| **Production model** | Forecast chính | 3 lựa chọn phỏng vấn: (1) statistical (SARIMA/ETS per-series — đắt khi 250M series), (2) ML global model (LightGBM trên toàn bộ series với series-id features — khuyến nghị), (3) deep (TFT, N-BEATS, PatchTST) | Global model: 1 model cho mọi series, generalize sang series ít data |
| **Hierarchical reconciliation** | Đồng bộ forecast cấp store / region / company | Bottom-up, top-down, MinT | Forecast tổng ≠ sum các forecast con nếu không reconcile — interviewer hay hỏi |
| **Backtest engine** | Đánh giá time-series CV | Rolling-origin CV (expanding window) | **Không dùng random K-fold** — data điểm tương lai = leakage |
| **Uncertainty** | Interval cho inventory | Quantile loss (pinball), conformal prediction | Inventory cần P10/P90 chứ không chỉ điểm forecast |
| **Batch inference** | Scale 250M series | Spark UDF / Ray / xgboost4j | Window 2 giờ — tính toán song song theo partition store |
| **Cold-start fallback** | SKU/store mới | Hierarchy: SKU → subcategory → category; store mới dùng regional average | Mục tiêu: SKU mới vẫn có forecast trong ngày đầu |

### 5.4 Data flow

**Offline (nightly, ví dụ 01:00-03:00):**
1. Extract yesterday's sales + promotions + prices + weather + holidays → data lake.
2. Feature pipeline sinh features point-in-time: lag 1/7/14/28, rolling mean 7/28, YoY growth, promo flag, price index, holiday proximity.
3. Validation: kiểm tra data quality (sales âm, cửa hàng đóng cửa = 0 vs missing — **missing ≠ zero**).
4. Backtest: train trên window ≤ T, validate trên T+1..T+28; so sánh MAE/WMAPE với seasonal naive per horizon.
5. Nếu model thắng baseline → retrain full window → batch predict 28 ngày × từng series.
6. Reconcile hierarchy → ghi forecast table + intervals → notify downstream (replenishment) + BI.
7. Log forecast actual vs predicted khi actual về → accuracy dashboard per horizon.

**Online (optional — thường không cần real-time):**
- Forecast API cho ad-hoc query: series_id + horizon → model servable (ONNX) hoặc precomputed lookup.
- Intraday refresh cho SKU siêu hot nếu được yêu cầu.

**Latency/batch budget:**

```
extract 15m | features 20m | validation 5m | training (global) 30m
| inference 40m | reconcile 5m | publish 5m  ≈ 2 giờ
```

→ Nếu vượt: train incrementally, cache features, tăng parallelism partition.

### 5.5 Scaling considerations

- **Series count là bottleneck chính:** 250M series → không fits per-series model (SARIMA). Giải pháp: **global ML model** (một model, features bao gồm series_id embeddings, category, store cluster) — train 1 lần, predict vectorized.
- **Storage:** forecast 28 ngày × 250M series × (mean + P10 + P90) ≈ hàng trăm triệu rows/ngày → partition theo forecast_date, compress columnar, retention 90 ngày.
- **Feature store:** lịch sử sales 2 năm × 250M series ≈ 180 tỷ rows — aggregate đúng cấp cần thiết, không giữ grain thô quá lâu.
- **Cold start khi scale:** store mới mở → dùng cluster centroid (cùng format, cùng thành phố); SKU mới → category median × novelty curve (đường cong launch).
- **Zero-inflation:** retail nhiều series zero-heavy (item hiếm bán) → dùng Tweedie loss hoặc two-part model (P(sold) + conditional demand).
- **Concept drift:** hành vi đổi sau COVID-like event → có regime detection, feature "days since regime change", hoặc retrain với window ngắn hơn cho series volatile.
- **Late data / corrections:** POS data có thể correction sau 1-2 ngày → partition update + forecast versioning (không ghi đè im lặng).
- **Event spikes:** Black Friday — features event-aware; nếu không có năm ngoái comparable → fallback judgmental override (human-in-the-loop).

### 5.6 Trade-offs

| Quyết định | Bên A | Bên B | Khi nào chọn gì |
|---|---|---|---|
| Per-series vs global model | Cá nhân hóa từng series | 1 model scale, generalize series mới | Global LightGBM/PatchTST là default ở quy mô này; per-series cho top-1% SKU chiến lược |
| Statistical vs ML vs deep | Giải thích, ít data | Đa feature, accuracy cao | Baseline statistical luôn; ML global để thắng; deep (TFT) khi cần covariates phức tạp + uncertainty mạnh |
| MAPE vs WMAPE vs pinball | Quen thuộc | Ổn với giá trị nhỏ | **MAPE vỡ với series có giá trị 0/gần 0** → WMAPE hoặc pinball; luôn nói rõ |
| Point forecast vs quantile | Đơn giản | Inventory tối ưu | Inventory/staffing cần interval; point forecast chỉ đủ cho BI tổng hợp |
| Nightly batch vs intraday | Đơn giản, đủ | Phản ứng nhanh | Retail cơ bản: nightly đủ; flash sale cần intraday |
| Reconcile hierarchy | Nhất quán số liệu | Có thể làm mất tối ưu cấp dưới | Luôn reconcile trước khi gửi downstream — số 3 cấp phải khớp |

**Dấu hiệu đỏ:** dùng random K-fold trên time series (leakage); báo accuracy không so baseline; không nói về hierarchy reconciliation; bỏ qua cold start; dùng MAPE cho series nhiều giá trị 0; không phân biệt missing data và zero sales (cửa hàng đóng cửa).

### Tham chiếu AIBook

- Bài 15.2-15.7 (`chapter15_*`): time series exploration, windows, **naive & SARIMA baselines**, linear/RNN forecasting, multi-step forecasting — đúng pipeline của template này.
- Bài 15.10-15.14: LSTM/GRU, Conv1D hybrid, WaveNet, **MC dropout forecast intervals** — model nâng cao + uncertainty.
- Bài 4.x (`chapter4_complete`): linear regression, regularization — baseline forecasting.
- Bài 7.x: gradient boosting — global ML model cho forecasting.
- Bài 13.1-13.3: tf.data pipelines — efficient batch feature/inference.
- Bài 19.11-19.13: distributed training strategies — scale khi cần deep model lớn.
- Bài 20.2-20.4 (`chapter20_*`): SQL JOIN, window functions, pandas pipeline — trích xuất và feature engineering chuỗi thời gian.
- Bài 28.2: Data Engineering Pipelines cho ML — khung nightly pipeline production.
- `ai_engineer_interview/03_statistics_probability.md` — A/B test, lỗi thống kê khi đánh giá forecast.

---

## Bảng so sánh nhanh 5 template (dùng khi ôn gấp)

| | Recommendation | Chatbot | Moderation | Fraud | Forecasting |
|---|---|---|---|---|---|
| **Latency mục tiêu** | 100-200 ms | TTFT 1-2 s | 200 ms-2 s | < 100 ms | Batch < 2 h |
| **Pattern chủ đạo** | Online serving 2-stage | Streaming + cache + router | Queue + classify + threshold | Sync scoring + rules | Nightly batch |
| **Model mặc định** | Two-tower + GBDT ranker | LLM vendor + small router | Multi-label transformer | GBDT + rules | Global GBDT/ML + baseline |
| **Bẫy kinh điển** | Feedback loop, train/serve skew | Chi phí/token, no fallback | Precision vs recall, adversarial | Delayed labels, imbalance | Leakage qua time, MAPE |
| **Metric chính** | Recall@K, NDCG, CTR | TTFT, cost/req, hit rate | Recall@critical, FP rate | Recall@review-budget, calibration | WMAPE vs baseline, pinball |
| **Fallback** | Popular items | Model nhỏ / template | Human review | Fail-open + rules | Seasonal naive |
| **AIBook chính** | 05 câu 3, 04, 28.3 | 05 câu 2&4, 04, 26, 27 | 03, 16, 14, 23, 28.5 | 03, 07, 22.5, 10 | 15.x, 20.x, 28.2 |

---

## Checklist cuối mỗi buổi mock system design

- [ ] Đã **clarify requirements** (scale, latency, budget, sai lầm đắt nhất) trước khi vẽ?
- [ ] Có **con số ước lượng** (QPS, storage, GPU) với giả định nêu rõ?
- [ ] Sơ đồ có tách **offline vs online**?
- [ ] Có **latency budget** breakdown cho hot path?
- [ ] Có **fallback/degradation path**?
- [ ] Có **metric + baseline** để chứng minh system tốt hơn?
- [ ] Nêu được **2-3 trade-off có chủ đích** (biết mình hy sinh gì)?
- [ ] Có **feedback loop** (label, retrain, monitoring drift)?
- [ ] Liên hệ được **bài học / câu hỏi phỏng vấn AIBook** liên quan khi interviewer đào sâu?

---

**Tài liệu liên quan trong repo:**
- `ai_engineer_interview/` — 10 file, 116 câu hỏi phỏng vấn (file `05_ai_system_design.md` là câu hỏi ngắn; file này là template trình bày dài cho vòng design 45 phút)
- `ai_engineer_interview/README.md` — mục lục series theo level junior/mid/senior




