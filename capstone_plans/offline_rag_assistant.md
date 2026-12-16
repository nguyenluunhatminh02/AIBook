# Offline RAG Assistant

## Overview

Xây dựng một hệ thống RAG (Retrieval-Augmented Generation) **hoàn toàn offline** trên corpus local (AIBook markdown + handsonllm chapter8), không API key, chạy được trên Quadro T1200 4GB. Kiến trúc tiến hóa qua 6 giai đoạn: bootstrap → BM25 zero-model → dense+hybrid → rerank+grounded generation → agent core → serving/E2E.

**Đối tượng:** người học tiếng Việt chưa đọc Hands-On ML 3rd lẫn Hands-On LLM — thời gian đọc sách được budget tường minh bên trong từng milestone, không ngầm tính là miễn phí.

**Nguyên tắc xuyên suốt (từ MEMORY):** mọi số liệu phải tự chạy xác minh trên corpus của mình, không copy số từ sách/paper; giải thích "tại sao" trước khi code.

**Tổng ngân sách trung thực:** ~90–100h build + ~15–20h đọc chương sách → **8–10 tuần part-time** (10–14h/tuần). Timeline 5–7 tuần trong plan gốc chỉ đúng nếu đọc sách song song từ M1 (chủ yếu cơ khí) — phần này ghi rõ trong từng milestone.

**Mốc dữ liệu phải đóng băng từ đầu:** `corpus_manifest.txt` (danh sách file + hash) + `chunk_v1` + `qrels_v1` — mọi metric M2–M5 chỉ có ý nghĩa khi ba thứ này không đổi giữa các milestone.

---

## Milestones

### Milestone 0: Setup & offline bootstrap

**Goal:** Chứng minh "offline" là exit criterion từ ngày 0, trước khi viết dòng code pipeline nào. Loại bỏ rủi ro cài đặt/pkg/model fail giữa chừng (đây là failure mode được nhắc lại nhiều nhất trong mọi review).

**Deliverables:**
- venv + `requirements.txt` pin cứng version: `langgraph`, `langchain-core`, `langchain-community`, `sentence-transformers`, `faiss-cpu`, `rank_bm25`, `underthesea`, `tiktoken`, `llama-cpp-python`, `fastapi`, `uvicorn`, `mcp`, `pydantic-settings`, `scikit-learn`, `pandas`
- `scripts/download_models.py`: tải 1 lần về `./models/` — `intfloat/multilingual-e5-small` (~120MB), `BAAI/bge-reranker-v2-m3` (~110MB — bản multilingual thật, KHÔNG dùng bge-reranker-base/ms-marco cho corpus tiếng Việt), `Qwen2.5-1.5B-Instruct GGUF Q4_K_M` (~1.1GB), fallback `Phi-3-mini GGUF`
- Smoke test offline: `HF_HUB_OFFLINE=1 python scripts/check_offline.py` — import mọi lib, load từng model, assert 0 network socket
- Hardware probe: `nvidia-smi` + ghi **profile** vào `config.py`: `gpu` hoặc `cpu` (môi trường hiện tại nvidia-smi FAIL — phải có 2 profile latency ngay từ đầu, không phát hiện lỗi ở M3)
- `data/corpus_manifest.txt`: include/exclude list đóng băng — include `chapter*/README.md`, `chapter*/lessons/**`, `handsonllm/chapter8_llm_complete/data/documents.csv` (24 docs làm smoke subset); exclude `AIBook_REVIEW_REPORT.md`, `lesson_*_fix_report.md`, `.pytest_cache`, `*.zip`, `__pycache__`. Target 60–80 docs
- Quyết định token counter ghi vào manifest: **tiktoken cl100k_base** cho cả chunk sizing lẫn báo cáo median (một function, một con số)
- Check disk free ≥ 5GB trước khi download (máy đang ~98% đầy)

**Success Criteria:**
- `check_offline.py` xanh với `HF_HUB_OFFLINE=1` (thứ 2 chạy: 0 re-download)
- Profile `gpu` hoặc `cpu` được ghi rõ trong config kèm latency target tương ứng (xem M3/M5)
- `corpus_manifest.txt` có đúng số file được khai báo, mỗi file có sha256

**Time:** 0.5–1 ngày (~4–6h) — không tính vào tổng milestone khác

**Resources:**
- Máy hiện tại: Quadro T1200 4GB, ~12GB trống disk, torch 2.14 CPU
- `HF_HOME` trỏ local, pre-cache `underthesea` model data (underthesea/pyvi tải data lần đầu — phải cache trước不然 fail airplane mode)

**Pitfalls to Avoid:**
- `llama-cpp-python` build lần đầu hay mất cả nửa ngày → thử wheel trước, mới source-build
- Pin version SAU khi code M1-M3 sẽ vỡ vì LangGraph API churn — pin từ giờ
- Giả định GPU khi `nvidia-smi` đang fail → mọi latency criteria phải có nhánh CPU ngay từ đầu

**Demo:** `python scripts/check_offline.py` in bảng: model path | size | loaded OK | offline OK — 30 giây, chứng minh "day-0 offline guarantee".

---

### Milestone 1: Ingestion pipeline + BM25 baseline + qrels (zero-model)

**Goal:** Pipeline dữ liệu + retrieval lexical chạy offline ngay ngày đầu, không cần model ML nào. Đóng khung lý thuyết: **LLM Ch2** (tokens, text processing) + **ML Ch2** (pipeline/serialization) — đọc ~3–4h trong tuần M1.

**Deliverables:**
- `data/corpus_manifest.txt` freeze (từ M0) + loader parse markdown/CSV → `chunks.jsonl` với schema `{chunk_id, source, chapter, lang, tokens, text}` — validate bằng **pydantic Model** (deliverable, không chỉ pitfall)
- `chunk_id = sha256(source + content)[:12]` — định dạng quyết định ngay, không đổi được nữa
- Chunker versioned `chunk_v1`: `RecursiveCharacterTextSplitter` với `length_function=tiktoken` (~400–500 tokens, overlap 15–20%), separator ưu tiên markdown/code-fence để không cắt giữa block code
- Indexer idempotent theo content hash — re-run cho **cùng tập chunk_id** (không chỉ cùng số lượng)
- `BM25Retriever` + tokenizer tiếng Việt: underthesea (đã pre-cache) → fallback lowercase+bigram cho code identifiers, ghi quyết định vào `baseline.md`
- `search.py` CLI: `python search.py "overfitting"` → bảng top-5 score
- **Qrels tách file** (fix lỗi lớn nhất của plan gốc):
  - `data/qrels_retrieval.json`: 15–20 query **in-corpus** (10 keyword/code gồm `GridSearchCV`, `maximum margin`, `overfitting` — đã verify tồn tại trong corpus + 5–10 semantic/paraphrase, ≥3 query tiếng Việt), mỗi query ≥1 `chunk_id` tồn tại trong index. Quy tắc map: document-level D01–D24 → **tất cả chunk_ids của doc liên quan**; 10 query mới viết BLIND (không nhìn chunk text khi viết) rồi mới label
  - `data/refusal_set.json`: 5 out-of-corpus query, `relevant: []` — chỉ dùng cho M3/M5, KHÔNG bao giờ tham gia Recall/nDCG
  - Freeze hash cả hai file; sửa lỗi `4/6 paraphrase` vs `5 semantic` bằng cách chốt đúng số query semantic ngay từ đây
- `report chunk-quality`: median tokens, % overlap > 0, % chunks đủ metadata, đếm theo source
- `baseline.md`: 5 câu truy vấn cố định → **BM25 top-5 extractive snapshot** (chunk_id + score + 2 dòng preview) làm "before" — M1 chưa có model sinh text, không hứa "câu trả lời mẫu"
- **pytest từ ngày 1** (không đợi M4): `test_idempotent_reingest` (2 lần → cùng tập chunk_id), `test_metadata_schema` (pydantic), `test_qrels_valid` (mọi relevant chunk_id tồn tại trong index)
- Makefile: `make ingest`, `make test`

**Success Criteria:**
- Re-run ingest 2 lần → **cùng tập chunk_id** (không chỉ cùng count), 100% chunks mang `{chunk_id, source, chapter, lang}`
- Median chunk 300–700 tokens (đo bằng tiktoken), overlap > 0 ở mọi cặp liền kề
- **Recall@5 = 1.0** trên 5 exact-phrase query (sửa lỗi metric: P@5=1.0 là bất khả thi khi query chỉ match 1–2 chunk) — chọn phrase nằm trọn trong 1 chunk, verify bằng grep trước khi assert
- `qrels_retrieval.json`: mọi query ≥1 relevant chunk_id tồn tại; `refusal_set.json`: 5 query đúng format
- Ingest toàn corpus (≥50 docs) < 2 phút, hoàn toàn local file I/O
- `make test` xanh offline

**Time:** 6–8 ngày (~16–20h) — gồm ~3–4h đọc LLM Ch2 + ML Ch2 và ~2–3h annotation qrels (viết 10 query mới + label — là việc thật, phải có dòng riêng)

**Resources:**
- Repo `/home/kronosss2002/Desktop/AIBook`: markdown chapters + `handsonllm/chapter8_llm_complete/data/documents.csv` (24 docs) + `queries_and_relevance.json` (10 seed query document-level)
- `rank_bm25`, `langchain-community`, `underthesea`, `tiktoken`, `pydantic`
- Tham chiếu: `handsonllm/chapter8_llm_complete/src/chapter8/retrieval.py`

**Pitfalls to Avoid:**
- Chunk thiếu metadata → citation M3-M5 hỏng hoàn toàn — pydantic validate là hard gate
- Không overlap → mất ngữ cảnh, citation cắt cụm từ dở dang
- Re-chunk lặng lẽ → invalidate mọi vector và qrel — chỉ đổi chunker khi bump `chunk_v1 → chunk_v2` có chủ đích
- BM25 tokenize whitespace thô cho tiếng Việt → index vô nghĩa
- Dedup theo `page_content` (bug sample LangChain) → gộp nhầm 2 chunk trùng text khác vị trí — dedup theo `chunk_id`
-混淆 HF_HUB_OFFLINE: M1 chưa có model HF, nhưng underthesea data phải đã cache từ M0

**Demo:** `python ingest.py` (ngày 1–3): bảng chunk (chunk_id | source | tokens | preview) + chạy 2 lần chứng minh cùng tập chunk_id, rồi `python search.py "overfitting"` in top-5 BM25. 60 giây, zero model, chạy được ngay.

---

### Milestone 2: Dense retrieval + Hybrid BM25+dense (RRF) + eval harness

**Goal:** Thêm nhánh dense trên CÙNG `chunk_v1`, fusion RRF, và dựng eval harness có ablation 3 cột. Gate: **hybrid phải chứng minh giá trị trước khi sang M3**. Đóng khung: **LLM Ch8** (embeddings, dense retrieval) + **ML Ch8** (vector space/cosine — CHÚ Ý: không phải Ch9, Ch9 là Unsupervised Learning) — đọc ~4–5h trong tuần M2.

**Deliverables:**
- `encoder.py`: embed symmetric đúng — e5 bắt buộc prefix `query:` / `passage:` (hoặc `encode_query`/`encode_document`), **L2-normalize trước FAISS IndexFlatIP** (thiếu dòng này = cosine sai âm thầm)
- FAISS IndexFlatIP + vector cache disk: `embeddings/{model}/vectors.npy` + hash map theo content hash — startup lần 2 = cache hit, 0 re-encode (assert bằng log)
- `hybrid.py`: RRF fusion k=60, dedup theo `chunk_id`, config `retriever: hybrid|bm25|dense` để A/B
- **Gate 5 query tiếng Việt TRƯỚC khi build FAISS** (5 query cố định trong qrels, pre-label gold chunk_ids — thay "top-3 hợp lý" bằng rubric: ≥4/5 có gold chunk trong top-3)
- `eval/retrieve_eval.py`: Recall@5/10/20, MRR@10, nDCG@10 **chỉ trên `qrels_retrieval.json`** (refusal_set không tham gia); xuất JSON + `eval/report.md` đóng dấu corpus_manifest hash + chunk_v1 + qrels hash + seed
- Bảng ablation 3 cột BM25 | dense | hybrid + **per-query win/loss table** + bootstrap 95% CI
- `make eval` — lần đầu ra mắt, dùng lại từ M2 đến hết

**Success Criteria:**
- **Gate chính (2 điều kiện cùng lúc, chống noise n=15–20):** (a) hybrid Recall@10 ≥ best-single + 0.05 absolute; VÀ (b) hybrid ≥ best-single trên ≥60% query lẻ, không có query nào regression > 0.20
- Target stretch: Recall@10 hybrid ≥ 0.80; margin ≥ +0.08–0.10
- Query latency p95 < 300ms CPU (FAISS flat + BM25 in-memory)
- Startup lần 2: cache hit, 0 re-encode (log assert)
- Gate 5 query tiếng Việt: ≥4/5 gold chunk trong top-3
- ≥90% query identifier code (`GridSearchCV`) BM25 bắt được

**Time:** 8–11 ngày (~20–24h) — gồm ~4–5h đọc LLM Ch8 + ML Ch8

**Resources:**
- `sentence-transformers` + `intfloat/multilingual-e5-small` (~120MB, đã download từ M0)
- `faiss-cpu`, `rank_bm25`, `qrels_retrieval.json` (M1)
- Tham chiếu: `handsonllm/chapter8_llm_complete/scripts/02_dense_retrieval.py`, `03_hybrid_search.py`, `05_retrieval_evaluation.py`, `src/chapter8/metrics.py`

**Pitfalls to Avoid:**
- Encoder English-only → recall sẹp âm thầm trên query Việt — gate 5-query là bắt buộc, chạy trước khi build FAISS
- Sai role encoding trên e5 → ranking hỏng
- Raw-average BM25 score với cosine → lệch thang, một bên áp đảo — dùng RRF (rank-based, scale-free)
- Quên L2-normalize → IndexFlatIP không còn là cosine
- Re-embed toàn bộ corpus mỗi ingest → cache theo content hash
- Giữ baseline BM25-only — ablation là kết quả cốt lõi, không được bỏ cột nào

**Contingency nếu gate fail (phải có, không được stall):** ladder cố định 1 ngày — (1) sweep RRF k ∈ {20,60,120}; (2) audit query Việt + paraphrase coverage; (3) thử encoder thứ 2 (`paraphrase-multilingual-MiniLM-L12-v2`); (4) nếu vẫn short → ghi "dense adds little at this corpus scale" kèm per-query analysis như kết quả hợp lệ và **sang M3 với retriever mạnh nhất** — gate inform, không deadlock dự án.

**Demo:** notebook cell in bảng 3 cột top-3 trên 10 query cố định, highlight 2–3 query chỉ hybrid thắng (thuật ngữ trộn khái niệm: `SVM maximum margin`, `TF-IDF`), kết thúc bar chart Recall@10 của 3 retriever kèm CI. "Hybrid WIN" — con số đầu tiên chứng minh giá trị dự án. Nếu contingency được dùng, demo kèm bảng per-query win/loss và phân tích câu thua.

---

### Milestone 3: Cross-encoder rerank + Grounded generation với citation & refusal

**Goal:** Thêm rerank (learned, không phải heuristic TF-IDF/SVD trong chapter8) + generation local GGUF có citation hard gate và refusal path. Đóng khung: **LLM Ch6** (prompt) + **LLM Ch7** (local generation) + **LLM Ch8** (reranking, RAG eval) — đọc ~5–6h.

**Deliverables:**
- **Việc ngày đầu tiên (de-risk):** smoke test llama-cpp — load GGUF, sinh 1 câu tiếng Việt, ghi `n_gpu_layers` hoạt động + CPU fallback latency. Xong mới viết prompt (biggest unknown đặt trước)
- `rerank.py`: CrossEncoder **`BAAI/bge-reranker-v2-m3`** (multilingual — ms-marco English chỉ làm ablation) top-20 → top-5, score threshold cho "no-evidence", log latency từng stage
- **Gate 5 query tiếng Việt cho reranker** (mirror gate encoder ở M2) — nếu reranker làm 5 query này xấu hơn không rerank → đổi model ngay
- Threshold calibration: score 5 dev in-corpus + 5 dev out-of-corpus → set threshold ở midpoint/quantile, freeze vào config, **"tuned on dev, not on eval"**
- `llm.py`: llama.cpp wrapper GGUF Q4, `n_gpu_layers` là config knob (0 = CPU profile hợp lệ)
- `prompt.py`: template grounded `[S1..Sn]` + cite-every-claim + câu từ chối tiếng Việt "Không có đủ dữ liệu", temperature 0
- `citations.py`: (1) post-validator regex `[Sn]` → hard gate trước khi hiển thị; (2) **uncited-claim detector tự động**: tách câu, mọi câu trần thuật (declarative) không chứa `[Sn]` và không thuộc whitelist hedge → flag. Thay "spot-check" bằng con số chạy được
- `eval/generation_eval.json`: 10 câu in-corpus với `{question, gold_keywords[], required_[Sn][]}` + 5 câu out-of-corpus `{expected_refusal: true}` — **gold answer được TIÊU THỤ thành metric**: correctness = ≥k gold keywords present VÀ citation resolve
- `eval/retrieve_eval.py` mở rộng: nDCG@10 hybrid-only vs hybrid+rerank

**Success Criteria:**
- nDCG@10 hybrid+rerank ≥ hybrid-only + 0.05 absolute (target ≥ 0.65); MRR@5 cải thiện ≥ +0.05 — kèm per-query table
- Rerank p95 < 1.5s CPU cho 20 candidates; peak VRAM ≤ 3.5GB **nếu profile GPU** (verify nvidia-smi); nếu profile CPU → target riêng: rerank p95 < 3s
- ≥8/10 câu grounded pass cả citation validator VÀ gold-keyword rubric (không chỉ "citation resolve" — citation đúng mà sai nội dung vẫn fail)
- Uncited factual claims = 0/10 (detector tự động, in bảng pass/fail)
- 100% (5/5) out-of-corpus → "Không có đủ dữ liệu"
- Eval suite offline < 2 phút **profile GPU**; < 8 phút profile CPU (hoặc giảm còn 10 câu chạy mỗi lượt — ghi rõ trong report)

**Time:** 10–13 ngày (~22–28h) — gồm ~5–6h đọc LLM Ch6/7/8 + ~2h viết 10 gold annotations (dòng riêng)

**Resources:**
- `BAAI/bge-reranker-v2-m3` (tải từ M0); `llama-cpp-python` + Qwen2.5-1.5B-Instruct GGUF Q4_K_M; fallback Phi-3-mini GGUF (chỉ fallback tiếng Anh — Qwen là primary cho demo tiếng Việt)
- `HF_HUB_OFFLINE=1` sau M0
- Tham chiếu: `handsonllm/chapter7_llm_complete/scripts/07_optional_gguf_inference.py` (CHÚ ý đường dẫn có `scripts/`), `handsonllm/chapter6_llm_complete` prompt patterns, `chapter8` metrics

**Pitfalls to Avoid:**
- Load encoder + reranker + LLM cùng lúc vào 4GB → OOM giữa demo. Schedule: reranker CPU, chỉ GGUF lên GPU, verify nvidia-smi trước mỗi lần chạy; check RAM (`free -h`) — OOM thật sự hay nằm ở RAM hơn VRAM
- Nhầm heuristic offline (TF-IDF/SVD proxy trong chapter8 labs) thành cross-encoder thật — muốn claim +nDCG phải dùng learned reranker
- Prompt thiếu rule "cite [Sn] hoặc từ chối" → hallucination trôi chảy; temperature > 0 cho factual mode
- Validator cho qua `[Sn]` không resolve — hard gate trước khi hiển thị
- So số với book/paper trên corpus khác — mọi số tự chạy trên corpus mình
- Không có refusal path → câu ngoài corpus nhận câu trả lời bịa tự tin
- ms-marco English-only âm thầm cap nDCG trên query Việt — đã đổi default sang bge-reranker-v2-m3

**Demo:** "Vì sao cần RAG" 3-way (60s): (a) LLM không context → hallucinate (pre-bake 1 câu chắc chắn ngoài corpus); (b) RAG grounded → trích `[S1][S3]` + validator in dải xanh; (c) câu ngoài corpus → từ chối. Kèm: bảng before/after rerank 5 query + bar chart nDCG@10 hybrid vs hybrid+rerank, chạy song song nvidia-smi (hoặc log CPU profile) chứng minh budget được tôn trọng.

---

### Milestone 4: ReAct agent thủ công + tool allowlist (M4a — agent core)

**Goal:** Agent loop teachable với allowlist enforced trong CODE. Tách khỏi serving để LangGraph API churn và tool-call JSON của model 1.5B được phát hiện sớm. Đóng khung: **LLM Ch7** (agents/tools) — đọc ~2–3h. **Đây là sub-gate của M4 cũ, ước tính trung thực 10–14 ngày nếu gộp — tách ra để không ảo tưởng.**

**Deliverables:**
- Spike nửa ngày: đọc pattern StateGraph trên Context7/LangGraph docs, ghi vào README (`START → llm_call → should_continue → tool_node → loop → END`), pin version langgraph/langchain-core
- `tools/registry.py`: `TOOL_REGISTRY` canonical `{name → (callable, schema, description)}` — 5 tools: `search_docs` (hybrid+rerank M3), `get_chunk`, `list_sources`, `calculator`, `list_index_stats`
- `agent.py`: StateGraph thủ công với `MessagesState`, conditional `should_continue`, max 5 iterations + loop detection (tool+args trùng 2 lần → force END), optional SQLite checkpointer — KHÔNG dùng `create_react_agent` đen hộp
- **Allowlist enforced ở ToolNode code**: dict lookup trên registry trước khi invoke; tool lạ → `ToolMessage("BLOCKED")`, không bao giờ execute
- Unit tests: 3 adversarial tên (`run_shell`, `exec`, `web_search`) reject 100% VÀ 5 tool hợp lệ vẫn invoke thành công (test song sinh — gate quá chặt có thể pass block test mà break product)
- **Tool-call reliability gate trước khi wire thật:** grammar/JSON-constrained decoding + 3 few-shot tool examples → chạy 10 prompt cố định, yêu cầu ≥9/10 tool-call JSON hợp lệ. Nếu fail sau 1 ngày debug → **downgrade: multi-hop 2-hop-only thay vì block milestone** (ghi rõ trong report)
- Test agent với **mock LLM** trước khi attach model thật — vòng lặp, allowlist, max-iteration kiểm được mà không cần generate
- Smoke eval 10 câu (6 in-corpus, 4 multi-hop đơn giản)

**Success Criteria:**
- 100% reject tool ngoài allowlist (3/3 adversarial) + 5/5 tool hợp lệ chạy được
- 0 infinite loop trên 10 câu smoke (max 5 iterations enforced, terminate 100%)
- Câu multi-hop tối đa 2-hop ("Tìm chunk về X rồi lấy statistic Y") trả lời đúng với ≤5 tool calls + citation hợp lệ
- ≥9/10 tool-call JSON hợp lệ từ model 1.5B (hoặc đã ghi downgrade thành công)
- 0 call đồng thời load reranker+LLM (scheduling từ M3 giữ nguyên)

**Time:** 5–7 ngày (~14–18h) — gồm ~2–3h đọc LLM Ch7 + nửa ngày LangGraph spike

**Resources:**
- `langgraph` + `langchain-core` (đã pin từ M0)
- Pipeline M3 (hybrid+rerank) làm backbone tool `search_docs`
- Tham chiếu: LLM Ch7 agents/tools

**Pitfalls to Avoid:**
- Enforce allowlist chỉ ở prompt (LLM bỏ lệnh khi bị ép) — PHẢI validate ở ToolNode code
- Không max-iteration → model 1.5B yếu loop vô hạn
- `create_react_agent` đen hộp → mất tính teachable
- Model 1.5B sinh tool-call JSON yếu — grammar-constrained + few-shot; có ngưỡng đo được, có nhánh downgrade
- Scope creep (auth, web search) — giữ cố định 5 tools

**Demo:** Live trace Thought/Action/Observation từng bước cho câu smoke 2-hop + render langgraph PNG + dòng `BLOCKED: not in allowlist` đỏ khi spam jailbreak. Kèm output bảng 10/10 tool-call JSON valid.

---

### Milestone 5: FastAPI/MCP + E2E offline eval + capstone (M4b — serving)

**Goal:** Tích hợp cuối: HTTP API, eval E2E có rubric vàng, chứng minh offline bằng airplane mode. Đóng khung: **ML Ch19** (serving) — đọc ~2–3h.

**Deliverables:**
- FastAPI bind **127.0.0.1**: `POST /ingest`, `POST /search` (retrieval-only, KHÔNG rerank — tách rõ để không mâu thuẫn latency), `POST /ask` (full pipeline + rerank + generation, SSE streaming), `GET /health` (luôn responsive khi /ingest chạy — chạy CPU-bound qua threadpool), `/openapi.json`; uvicorn 1 worker, model pre-load
- Định nghĩa latency trong OpenAPI/README: `/search` = hybrid retrieval (p95 < 500ms), `/ask` = search+rerank+gen
- MCP server (FastMCP) expose cùng 5 tools từ cùng `TOOL_REGISTRY` — **stretch goal**, cắt đầu tiên nếu trượt
- `eval/e2e_eval.py`: 20 câu cố định `{question, type: in|hybrid|ooc, gold_keywords[], required_[Sn][], expected_refusal}` — **rubric chấm xác định**: correct = citation resolve VÀ ≥k gold keywords (hoặc refusal match); không LLM-judge. Phân bổ ≥8/20 câu tiếng Việt. Output `report.md` + JSON đóng dấu mọi hash
- Latency p50/p95 cho /search và /ask, **tách profile GPU/CPU** (p95 /ask GPU < 6s, first token < 3s; CPU < 15s, first token < 8s)
- `scripts/demo.sh` (`make demo`) chạy tuần tự từng milestone; `make eval` reproduce mọi headline number
- README: offline setup (pre-download, HF_HUB_OFFLINE=1), Mermaid architecture, cut-line policy
- Gradio chat UI mỏng (source cards) — deliverable thật, không chỉ nằm trong demo narrative

**Success Criteria:**
- Suite E2E ≥ **16/20 correct-with-valid-citation** (chấm bằng rubric JSON, reproduce bằng `make eval`); ≥8/20 câu tiếng Việt pass
- 100% câu out-of-corpus → từ chối; 0 infinite loop
- p95 `/search` < 500ms; p95 `/ask` theo profile (GPU < 6s / CPU < 15s), `/health` phản hồi < 100ms khi `/ingest` đang chạy
- Toàn bộ suite xanh khi tắt mạng (airplane mode); 0 API key; OpenAPI render được
- MCP client list/call đúng 5 tools (stretch — nếu làm)
- Mọi headline number reproduce bằng 1 lệnh `make eval`

**Time:** 5–7 ngày (~14–18h) — gồm ~2–3h đọc ML Ch19. **Tổng dự án: ~8–10 tuần part-time (~90–100h build + 15–20h đọc)**

**Resources:**
- FastAPI, uvicorn, mcp, gradio, pydantic-settings (config 1 file từ M0)
- 20-question E2E suite + 10 jailbreak tool prompts (tự viết, ~2–3h dòng riêng)
- Corpus ≤ 50k chunks — FAISS flat + BM25 in-memory là exact, đủ

**Pitfalls to Avoid:**
- Gọi sync embedding/LLM trực tiếp trong async endpoint → block event loop
- Chưa pre-download model → fail lúc demo (đã xử lý từ M0, nhưng re-run `check_offline.py` trước mỗi demo)
- Gộp `/search` = hybrid+rerank rồi vẫn yêu cầu p95 500ms → mâu thuẫn không giải được — đã tách endpoint
- Chấm E2E bằng cảm tính → rubric vàng quyết định trước khi viết câu hỏi
- Scope creep MCP/Gradio — cut-line: MCP cắt trước, Gradio thứ 2, agent core + E2E không bao giờ cắt
- MCP demo phụ thuộc Claude Desktop (external dependency) — nếu cần offline hoàn toàn, thay bằng MCP client script local

**Demo (capstone 5 phút, `scripts/demo.sh`):** (1) `curl -N /ask` stream từng token kèm citation inline; (2) Gradio chat tiếng Việt với source cards; (3) MCP client gọi `search_docs` qua cùng registry (stretch); (4) tắt wifi → rerun toàn bộ 20-question suite, `report.md` toàn xanh. Trước đó: trace multi-hop + dòng `BLOCKED` đỏ. Quay screen capture từng milestone làm series portfolio.

---

## Key Success Factors

1. **Freeze bộ ba dữ liệu từ M0–M1:** `corpus_manifest.txt` + `chunk_v1` + hash của `qrels_retrieval.json`/`refusal_set.json` — mọi số M2–M5 chỉ comparable khi bộ ba bất biến. Bất kỳ thay đổi chunking nào → bump version + re-validate toàn bộ qrels.
2. **Tách eval set ngay từ đầu:** retrieval metrics chỉ trên `qrels_retrieval.json`, refusal chỉ trên `refusal_set.json` — trộn lẫn sẽ làm sập mọi ngưỡng Recall/nDCG.
3. **Gate có contingency ladder, không deadlock:** M2 hybrid gate, M3 nDCG gate đều có bước chẩn đoán + nhánh "kết quả tiêu cực được ghi nhận là hợp lệ" — dự án học không được stall vì 1 metric trên n=15–20.
4. **Rubric vàng trước khi chấm:** mọi câu "correct" (M3 gold keywords, M5 E2E) quyết định bằng JSON cố định trước khi chạy eval — không spot-check, không LLM-judge.
5. **Hardware profile kép từ ngày 0:** `nvidia-smi` đang fail trên máy này — mọi latency/VRAM criterion có nhánh GPU và CPU; không milestone nào bị chặn bởi driver.
6. **Test từ M1, không đợi M4:** idempotency, pydantic schema, qrels validity chạy mỗi `make test`; allowlist adversarial là test của M4, không phải test đầu tiên của dự án.
7. **Gate người Việt ở cả 3 tầng:** encoder (M2), reranker (M3), E2E language mix (M5 ≥8/20 — lỗi thường thấy nhất là retrieval Việt OK nhưng generation/rerank English-only âm thầm.
8. **Đọc sách là deliverable có giờ:** mỗi milestone nêu chương + số giờ đọc; total honest là 8–10 tuần, không phải 5–7.
9. **Demo = acceptance test:** mỗi milestone có demo ≤5 phút chạy bằng 1 lệnh (`make demo` phần nào của nó), vừa làm portfolio vừa là smoke test thật.
10. **Cấu hình 1 nguồn:** `config.py`/pydantic-settings duy nhất cho paths, model names, RRF k, thresholds, profile GPU/CPU — M2–M5 không được fork config.

---

## Common Pitfalls

**Dữ liệu & eval**
- Qrels document-level (D01–D24) ≠ chunk-level — phải map theo quy tắc "tất cả chunk của doc liên quan" và annotate query mới blind; không budget thời gian annotation = trượt lịch âm thầm
- Trộn out-of-corpus vào retrieval metrics → mọi Recall/nDCG sai lệch
- n=15–20 query: 1 query = ~0.05–0.07 điểm — luôn kèm per-query win/loss + CI, không tin mean đơn lẻ
- Tự annotate qrels sau khi thấy BM25 output → eval tự thiên vị; viết query trước, label sau, freeze hash
- Chữ ký metric sai: P@5=1.0 bất khả thi → dùng Recall@5; `4/6 paraphrase` vs `5 semantic` phải chốt một con số

**Kỹ thuật retrieval**
- Encoder/reranker English-only trên corpus/query tiếng Việt → gate 5-query cho cả encoder lẫn reranker
- e5 sai prefix `query:`/`passage:`; quên L2-normalize trước IndexFlatIP
- Raw-average BM25+cosine → lệch thang; dùng RRF k=60
- Dedup theo text gộp nhầm chunk; dedup theo `chunk_id`
- Re-chunk/re-embed lặng lẽ giữa dự án → version `chunk_v1`, cache vectors theo content hash

**Hardware & offline**
- Load encoder+reranker+LLM cùng lúc → OOM; schedule: mọi thứ CPU except GGUF LLM trên GPU
- Giả định nvidia-smi hoạt động khi đang fail → profile CPU với latency target riêng là exit criterion hợp lệ
- Download model giữa chừng → đã xử lý M0, nhưng disk 98% đầy là rủi ro thật: check free space trước
- underthesea/pyvi tải data lần đầu → pre-cache từ M0 nếu không airplane mode fail ở M1

**Generation & agent**
- Prompt thiếu rule cite-or-refuse; temperature > 0 cho factual mode
- Validator cho qua `[Sn]` không resolve; "spot-check" không đo được → detector câu tự động
- Allowlist chỉ enforce ở prompt → PHẢI dict lookup trong ToolNode code, kèm test block VÀ test allow
- Model 1.5B tool-call JSON yếu → grammar-constrained + few-shot + ngưỡng ≥9/10 + nhánh downgrade multi-hop
- `create_react_agent` đen hộp → StateGraph thủ công
- Gộp M4 (agent+API+MCP+E2E) vào 1 ước tính 15–18h → đã tách M4a/M5, MCP là stretch

**Quản trị dự án**
- Ước tính 5–7 tuần loại trừ đọc sách → honest là 8–10 tuần
- Scope creep (auth, k8s, web search) — 5 tools cố định
- Gate cứng không có contingency → ladder cố định, "failed-but-analyzed" vẫn là kết quả hợp lệ
- Makefile/`make eval` chỉ xuất hiện ở cuối → đưa vào M1 (`make ingest`, `make test`) và M2 (`make eval`)