# 05 - Câu hỏi phỏng vấn AI Engineer: Thiết kế hệ thống AI

Thiết kế hệ thống AI là phần phân biệt ứng viên junior với senior trong mọi phỏng vấn AI Engineer năm 2026: khi model đã trở thành commodity, giá trị của kỹ sư nằm ở chỗ bọc model vào một hệ thống chạy được với latency, chi phí và độ tin cậy phù hợp. Interviewer không chỉ muốn nghe bạn mô tả kiến trúc, mà muốn thấy bạn tự đặt câu hỏi về số liệu (QPS, SLA, ngân sách chi phí) và biết hy sinh cái gì khi trade-off.

## Câu hỏi 1 - Real-time hay batch inference? (danh giá độ khó: 1 sao)

**Câu hỏi:** Khi nào chọn real-time inference, khi nào chọn batch inference? Cho ví dụ cụ thể cho từng trường hợp.

**Tình huống:** Bạn đang làm tại một sàn thương mại điện tử. Product team đề xuất 3 use case: (1) gợi ý sản phẩm ngay khi user mở app, (2) phát hiện giao dịch gian lận trong ngày, (3) gửi email personalized hàng tuần cho 2 triệu user. Mỗi use case có yêu cầu độ trễ và chi phí khác nhau hoàn toàn.

**Điểm nhà phỏng vấn mong đợi:**
- Nêu được tiêu chí phân loại: yêu cầu latency, tần suất, chi phí tính toán, tính chính xác có được phép trễ không
- Ví dụ đúng: real-time cho gợi ý/duyệt nội dung/raud detection cần quyết < 100ms; batch cho ETL, weekly email, retraining, báo cáo
- Nhắc đến streaming như điểm trung gian (gần real-time, xử lý theo micro-batch)
- Liên hệ chi phí: batch có thể dùng spot instances, gộp batch lớn → GPU utilization cao hơn
- Biết đặt câu hỏi ngược: dữ liệu đến từ đâu, bao nhiêu QPS, độ trễ tối đa chấp nhận được

**Gợi ý trả lời:**
- **Real-time:** yêu cầu phản hồi < vài trăm ms, quyết định theo từng request (ranking, moderation, fraud score ngay lúc giao dịch)
- **Batch:** dữ liệu lũy kế theo ngày/tuần, chấp nhận trễ (tái tạo embedding nightly, weekly digest, model retrain)
- **Micro-batch/streaming:** cửa sổ 1-10 giây (Flink/Spark Structured Streaming), cân bằng giữa chi phí và độ trễ
- Quy tắc: hỏi SLA latency trước → nếu < 1s thì real-time, nếu hàng giờ trở lên thì batch, ở giữa thì xem xét streaming
- Trade-off: real-time luôn tốn kém hơn (phải giữ resource dự phòng cho peak), batch tận dụng được chi phí thấp

**Câu hỏi follow-up:**
- Làm thế nào để cùng một model phục vụ được cả 2 chế độ mà không phải maintain 2 codebase?
- Nếu batch job trễ 2 giờ do cluster lỗi, hệ thống downstream xử lý thế nào?

**Dấu hiệu sai (common wrong answers):**
- Trả lời cứng nhắc "real-time luôn tốt hơn vì user experience" → không cân nhắc chi phí và độ phức tạp vận hành
- Không nêu được con số cụ thể về ngưỡng latency cho use case được hỏi

## Câu hỏi 2 - Ước lượng dung lượng cho chatbot cơ bản (danh giá độ khó: 1 sao)

**Câu hỏi:** Ứng dụng chatbot LLM của bạn có 100.000 user/ngày, mỗi user gửi 10 tin nhắn trung bình. Bạn cần bao nhiêu GPU để phục vụ? Hãy ước lượng.

**Tình huống:** Startup của bạn vừa launch chatbot hỗ trợ khách hàng. Bạn là AI Engineer đầu tiên, cần trình bày ước lượng capacity thô với CTO để xin ngân sách hạ tầng trước khi có số liệu thực tế. CTO hỏi: "em ước lượng kiểu gì khi chưa có production data?"

**Điểm nhà phỏng vấn mong đợi:**
- Phân rã bài toán thành: requests/ngày → QPS → số model replica → số GPU
- Nêu được giả định rõ ràng (token/request, thời gian sinh mỗi token, số GPU cho mỗi replica)
- Hiểu throughput của LLM bị đo bằng tokens/s chứ không phải requests/s
- Biết cách làm tròn và đặt safety margin (peak/average ratio)
- Thừa nhận ước lượng thô là bình thường, sẽ refine bằng số liệu sau 1-2 tuần chạy

**Gợi ý trả lời:**
- Traffic: 100.000 × 10 = 1M tin/ngày; giả định 16 giờ hoạt động rải rác → trung bình ~17 QPS, peak nhân 3-5 → ~60-85 QPS
- Mỗi request: prompt 1.000 token + output 200 token; model nhỏ (7B-13B) sinh ~50 token/s trên 1 GPU A100
- Thời gian xử lý mỗi request ~4-5s (prefill + decode) → 1 GPU xử lý ~0,2-0,25 request/s
- Số GPU ≈ peak QPS / throughput mỗi GPU = 80 / 0,25 = 320 GPU... → quá cao → suy nghĩ lại: batching cho phép nhiều request chung GPU, hiệu suất thực tế cao hơn nhiều; với continuous batching, 1 A100 có thể phục vụ vài chục request đồng thời
- Điểm quan trọng: nêu pipeline ước lượng, không phải con số tuyệt đối; mention cần đo bằng benchmark nội bộ (benchmark throughput với model + hardware cụ thể)

**Câu hỏi follow-up:**
- Nếu chi phí GPU vượt gấp 3 ngân sách, bạn cắt giảm ở đâu trước tiên (model nhỏ hơn? tăng cache? cắt token output?)
- Làm sao ước lượng được peak-to-average ratio khi chưa có data?

**Dấu hiệu sai (common wrong answers):**
- Đưa một con số "chốt" không có giả định nào được nêu rõ
- Vô thức nhầm throughput tokens/s với QPS, hoặc quên continuous batching làm thay đổi hoàn toàn con số

## Câu hỏi 3 - Thiết kế hệ thống recommendation end-to-end (danh giá độ khó: 2 sao)

**Câu hỏi:** Thiết kế hệ thống gợi ý sản phẩm (recommendation system) end-to-end cho sàn thương mại điện tử: từ dữ liệu người dùng đến ranking cuối cùng hiển thị trên app.

**Tình huống:** Sàn có 50 triệu sản phẩm, 20 triệu user hoạt động tháng. Team trước chỉ dùng collaborative filtering đơn giản trên batch hàng đêm,CTR đang rớt từ 3,2% xuống 2,1% sau 6 tháng. Giám đốc sản phẩm muốn tăng CTR trở lại và yêu cầu bạn thiết kế lại toàn bộ pipeline.

**Điểm nhà phỏng vấn mong đợi:**
- Kiến trúc multi-stage: candidate retrieval (hàng trăm nghìn) → ranking (hàng trăm) → business rules/re-ranking
- Phân biệt rõ 2 nhánh offline/online: huấn luyện offline, serve online với feature store
- Đề cập negative sampling, cold start (user mới/item mới), explore-exploit
- Đánh giá bằng offline metric (recall@K, NDCG) và online A/B (CTR, conversion, revenue)
- Nêu được vì sao CTR giảm có thể do dữ liệu (feature drift, dữ liệu tương tác cũ) chứ không chỉ do model

**Gợi ý trả lời:**
- **Data layer:** event stream (click, view, purchase) → data warehouse; feature store (Redis/Feast) cho feature realtime (view gần nhất) + feature batch (lịch sử 30 ngày)
- **Retrieval:** two-tower model (user tower + item tower, embedding cosine similarity) + ANN index (FAISS/HNSW) để lấy top ~1.000 candidate trong vài ms
- **Ranking:** gradient boosting hoặc neural ranker (deep & cross) với hundreds of features, huấn luyện bằng logistic regression / pairwise loss; điểm = P(click)
- **Re-ranking:** diversity, business rules (không trùng seller), filter đã mua
- **Cold start:** item mới → dùng content features (title, image embedding); user mới → popularity + demographic
- **Evaluation:** offline recall@100 của retrieval, NDCG@10 của ranking; online A/B CTR, GMV/user
- **Refresh:** embedding item refresh khi catalog đổi (liên kết câu hỏi 7)

**Câu hỏi follow-up:**
- Bạn làm thế nào để tránh feedback loop (model chỉ gợi ý thứ đã popular, item mới chết)?
- Hai-tower model khi nào cần retrain, và làm sao đảm bảo embedding index không lệch với model mới?

**Dấu hiệu sai (common wrong answers):**
- Chỉ nói "dùng embedding + vector DB" mà không phân biệt retrieval và ranking stage
- Không đề cập cách đo lường: không có metric thì không biết system có tốt hơn không

## Câu hỏi 4 - Thiết kế LLM chatbot ở quy mô lớn (danh giá độ khó: 2 sao)

**Câu hỏi:** Thiết kế kiến trúc cho chatbot LLM phục vụ 50.000 user đồng thời, với yêu cầu streaming token, chi phí kiểm soát và không sập khi traffic spike.

**Tình huống:** Bạn vừa nhận chức AI Engineer tại công ty SaaS. Chatbot support đang chạy trên 1 vendor API, tháng trước chi phí là 40.000 USD và tăng 35%/tháng. Black Friday tuần trước traffic gấp 6 lần bình thường, 12% request bị timeout, người dùng phàn nàn chatbot "câm" 20 giây rồi mới trả lời. Sếp yêu cầu bạn thiết kế lại hệ thống.

**Điểm nhà phỏng vấn mong đợi:**
- Streaming (SSE/WebSocket) để user thấy token ngay, không đợi full response
- Layered caching: semantic cache (câu hỏi tương tự → response đã có), prompt cache từ provider, CDN cho static
- Rate limiting theo user/tier (token bucket) + queue khi vượt capacity
- Fallback: model chính fail → model nhỏ hơn/nội bộ; timeout → trả lời template
- Chi phí: cắt bằng cache hit rate, prompt tối giản, distillation sang model nhỏ cho intent đơn giản
- Autoscaling + load shedding để giữ SLO

**Gợi ý trả lời:**
- **Request flow:** client → API gateway (auth, rate limit) → orchestrator → retrieval (nếu RAG) → LLM (streaming SSE) → guardrail output → client
- **Streaming:** token-by-token qua SSE; client render từng token; đặt timeout cho time-to-first-token (TTFT) khác với total latency
- **Cache:** (1) exact-match cache trên normalized prompt, (2) semantic cache với embedding similarity > 0,95, hit rate mục tiêu 30-50% cho support bot; (3) provider prompt caching cho prefix system prompt dài
- **Rate limit:** token bucket per user (ví dụ 60 request/phút, 200K token/phút cho tier Pro); 429 + Retry-After rõ ràng; queue ưu tiên theo tier
- **Cost:** ước tính cost/request = (input_tokens × giá_in + output_tokens × giá_out) / 1M tokens; cache hit giảm thẳng cost tương ứng; route câu hỏi đơn giản sang model nhỏ
- **Resilience:** circuit breaker trên vendor API, timeout 10s, fallback sang model dự phòng, degraded mode trả lời "vui lòng thử lại"

**Câu hỏi follow-up:**
- Semantic cache có rủi ro gì (trả nhầm câu trả lời cũ cho context mới)? Bạn mitigate thế nào?
- Làm sao phân bổ rate limit công bằng khi 1% user tiêu thụ 40% token?

**Dấu hiệu sai (common wrong answers):**
- Chỉ nói "dùng Redis cache" mà không phân biệt exact vs semantic cache và không nêu ngưỡng similarity
- Bỏ qua streaming, hoặc không phân biệt TTFT với total latency trong SLO

## Câu hỏi 5 - Thiết kế hệ thống kiểm duyệt nội dung (danh giá độ khó: 2 sao)

**Câu hỏi:** Thiết kế content moderation system cho nền tảng đăng tải 2 triệu bài viết/ngày, phát hiện hate speech, spam, ảnh NSFW với latency tối đa 200ms.

**Tình huống:** Mạng xã hội của bạn vừa bị báo chí nêu tên vì 3 video bạo lực viral 6 tiếng mới bị gỡ. Trong khi đó, team policy phàn nàn hệ thống cũ false-positive quá cao: 8% bài viết bị flag sai, nhiều creator nghỉ đăng bài vì "bị chặn oan". Bạn cần thiết kế lại: giảm miss (false negative) cho nội dung nguy hiểm, đồng thời giảm false positive, trong ngân sách 200ms.

**Điểm nhà phỏng vấn mong đợi:**
- Multi-stage pipeline: model rẻ/nhẹ lọc trước, model nặng sau, chỉ deep-scan phần đáng ngờ
- Phân biệt moderation theo loại nội dung: text, image, video (video cần sample frame)
- Chiến lược threshold khác nhau theo mức độ nghiêm trọng (strict cho violence, tolerant cho borderline)
- Human-in-the-loop cho uncertain cases; feedback loop để cải thiện model
- Trade-off precision/recall được thể hiện bằng F1, và vì sao không phải lúc nào cũng maximize F1

**Gợi ý trả lời:**
- **Stage 1 (fast, < 20ms):** keyword/rules + small classifier (DistilBERT) loại bỏ spam rõ ràng, cho qua nội dung sạch
- **Stage 2 (< 100ms):** mô hình multimodal mạnh hơn cho phần bị nghi ngờ; image: NSFW/violence classifier; video: sample 1 frame/2s rồi classify
- **Stage 3:** uncertain zone (điểm giữa ngưỡng) → queue human review, không chặn ngay
- **Metric:** F1 = 2PR/(P+R); nhưng với violence nên ưu tiên recall, với spam ưu tiên precision → đặt ngưỡng khác nhau, không dùng chung 1 ngưỡng
- **Labeling:** dataset cân bằng từ appeal/override của human reviewer; hard-negative mining
- **Drift:** theo dõi daily flag rate đột biến (có thể do sự kiện thời sự hoặc do model drift), PSI/chi-squared trên feature distribution

**Câu hỏi follow-up:**
- Bạn chọn ngưỡng như thế nào? Đưa ra cách tối ưu ngưỡng trên validation set dựa trên chi phí false positive vs false negative.
- Làm sao hệ thống xử lý được nội dung ẩn nghĩa (slang, meme, mã hóa) mà keyword filter không bắt được?

**Dấu hiệu sai (common wrong answers):**
- Đề xuất một mô hình duy nhất với 1 ngưỡng cho mọi loại nội dung và mọi loại rủi ro
- Không nói gì về human review và appeal flow — interview kỳ vọng bạn biết model không phải lúc nào cũng đúng

## Câu hỏi 6 - Ngân sách latency/throughput/chi phí cho LLM (danh giá độ khó: 2 sao)

**Câu hỏi:** Product manager đặt yêu cầu: chatbot phải trả token đầu tiên dưới 500ms (p95), tổng response dưới 5 giây (p95), và chi phí mỗi cuộc hội thoại dưới 0,02 USD. Bạn phân rã bài toán này như thế nào?

**Tình huống:** Cuộc họp sprint planning. PM đưa ra 3 con số trên và hỏi "được không?". Bạn chưa từng đo hệ thống của mình. Ngân sách chi phí thực tế cho 100.000 hội thoại/ngày đang là 3.500 USD (tức 0,035 USD/hội thoại — vượt yêu cầu 75%). Bạn cần phân rã và tìm chỗ cắt.

**Điểm nhà phỏng vấn mong đợi:**
- Chia latency budget thành các phase: network + queue + prefill + decode; nêu con số ước lượng cho từng phase
- Hiểu TTFT bị chi phối bởi prefill (input tokens) và queueing; total time bị chi phối bởi output length / decode speed
- Cost/request = input_tokens × $/1M_in + output_tokens × $/1M_out, tính ra được
- Xác định được đòn bẩy lớn nhất: cắt output tokens, cache, model nhỏ hơn
- Đề cập p95 vs average, và vì sao phải tối ưu tail latency

**Gợi ý trả lời:**
- **Latency budget (p95):** network+gateway 50ms + queue 100ms + prefill 150ms + decode (200 token ở ~40 token/s = 5.000ms)... → vượt → phải giảm output hoặc tăng decode speed / dùng model nhỏ hơn
- Để đạt TTFT < 500ms: prefill nhanh (GPU optimized, prompt ngắn, prompt caching), không queue lâu (đủ replicas)
- **Cost math ví dụ:** model tier cao 3 USD/1M input, 15 USD/1M output; hội thoại 5 lượt, mỗi lượt 1.000 input + 150 output → input 5.000 token = 0,015 USD, output 750 token = 0,011 USD → ~0,026 USD/hội thoại → vượt budget → cắt: (a) system prompt/shared prefix qua prompt caching (giảm input cost nhiều lần cho prefix chung), (b) tóm tắt history thay vì gửi full, (c) route sang model rẻ
- **Throughput:** GPU utilization, continuous batching, request coalescing
- Theo dõi: dashboard p50/p95/p99, cost per 1.000 hội thoại, cache hit rate

**Câu hỏi follow-up:**
- Nếu chỉ được chọn 1 đòn bẩy để cắt 30% chi phí, bạn chọn gì và vì sao?
- p99 cao gấp 4 lần p50 thường do nguyên nhân gì? Bạn chẩn đoán từ đâu?

**Dấu hiệu sai (common wrong answers):**
- Đưa ra budget mà không phân rã thành từng phase có con số, không kiểm tra tính khả thi
- Chỉ nói "tối ưu chi phí" mà không nêu công thức cost theo token

## Câu hỏi 7 - Thiết kế pipeline refresh embedding (danh giá độ khó: 3 sao)

**Câu hỏi:** Thiết kế pipeline refresh embedding cho 50 triệu tài liệu trong hệ thống RAG/search: khi nào refresh toàn bộ, khi nào incremental, và làm sao không làm lệch index trong lúc đang phục vụ?

**Tình huống:** Hệ thống search nội bộ dùng embedding 768 chiều + vector DB. Mỗi đêm job full re-embed 50 triệu tài liệu mất 9 giờ và tốn 1.200 USD compute; có đêm job chưa xong thì người dùng đã tra cứu với index nửa vời. Worse: tuần trước bạn upgrade embedding model, nhưng chỉ embed được 30% tài liệu trước khi bị dừng, dẫn đến 2 phiên bản embedding trộn lẫn — top-5 kết quả trả về gần như vô nghĩa vì cosine similarity giữa 2 model không tương thích. Bạn cần thiết kế lại.

**Điểm nhà phỏng vấn mong đợi:**
- Phân biệt: embedding model đổi (bắt buộc full rebuild, không trộn được) vs dữ liệu đổi (incremental được)
- Versioning embedding trong metadata; index mới song song với index cũ, atomic swap
- Backfill theo shard/parallelize để giảm cửa sổ rebuild
- Staleness SLA: tài liệu mới phải searchable trong bao lâu (ví dụ 15 phút)
- Điểm mấu chốt: vector từ 2 model khác nhau không giao tiếp được qua cosine similarity — candidate phải cùng model/version

**Gợi ý trả lời:**
- **Phân loại thay đổi:**
  - Dữ liệu đổi (thêm/sửa tài liệu): incremental — embed document mới/đổi, upsert, delete vector cũ
  - Model đổi: full rebuild bắt buộc — không trộn 2 version
- **Kiến trúc versioned index:** mỗi index gắn `embedding_model_version` + `model_hash`; build index `v2` song song với `v1` đang serve; khi xong → validate → atomic alias swap (alias trỏ từ v1 sang v2 trong 1 request); rollback = swap ngược
- **Incremental pipeline:** CDC từ DB → queue → embed (batch qua inference service) → upsert; staleness SLA 15 phút
- **Full rebuild hiệu quả:** partition theo shard, chạy song song nhiều worker, resume checkpoint được; ưu tiên document đổi mới nhất trước (ít nhất quan trọng nhất sớm available)
- **Refresh theo hành vi:** document không đổi thì embedding model đổi vẫn phải embed lại; TTL re-embed định kỳ cho dữ liệu nhạy thời gian (tin tức)
- **Đảm bảo không lệch:** mọi query vector phải cùng version với index; router theo version; không bao giờ so sánh vector cross-version

**Câu hỏi follow-up:**
- Trong lúc swap index, có 10.000 request đang query. Bạn làm sao để không có request nào gặp index chưa hoàn chỉnh?
- Làm sao đo được chất lượng của index mới trước khi swap (không chỉ là "build xong")?

**Dấu hiệu sai (common wrong answers):**
- Đề xuất "re-embed dần dần vào index cũ" cho việc đổi model → đây chính là bug đang gặp trong tình huống
- Không nhắc đến versioning/atomic swap, chỉ nói "chạy job hàng đêm"

## Câu hỏi 8 - Ước lượng capacity có số cho hệ thống 10 triệu DAU (danh giá độ khó: 3 sao)

**Câu hỏi:** Ướ lượng chi tiết (capacity estimation) cho hệ thống AI moderation xử lý 10 triệu user hoạt động hằng ngày: QPS, số instance, băng thông, và chi phí hạ tầng mỗi tháng.

**Tình huống:** Bạn vừa được giao bài toán sizing trước khi ký hợp đồng cloud. Giới hạn: mỗi moderation request xử lý text trung bình 500 token, model nội bộ 7B chạy trên 1 GPU A100 (40GB), throughput thực đo 800 request/giây với batching, nhưng bạn phải để dự phòng cho peak. Ngân sách tối đa 20.000 USD/tháng cho inference. Sếp hỏi: "10 triệu DAU thì cần bao nhiêu máy, hết bao nhiêu tiền?"

**Điểm nhà phỏng vấn mong đợi:**
- Phân rã DAU → requests/user/ngày → QPS trung bình → peak QPS (với ratio rõ giả định)
- Tính số replica = peak QPS / throughput mỗi replica, thêm N+1 dự phòng
- Tính GPU-hours → giờ chạy/tháng → chi phí từ đơn giá (nêu rõ đơn giá bạn giả định)
- So sánh với ngân sách, nêu cách cắt giảm nếu vượt
- Đặt safety margin và phân biệt average vs peak

**Gợi ý trả lời:**
- **Traffic:** 10M DAU × 8 request/ngày = 80M request/ngày; giờ cao điểm ~4 giờ chứa 40% traffic
- QPS trung bình = 80M / 86.400 ≈ 926; peak = 40% × 80M / (4×3600) ≈ 2.222 QPS → làm tròn, giả định peak-to-average ~2,4x
- **Replica:** 1 GPU xử lý 800 req/s (batching) → replica cho peak = 2.222 / 800 ≈ 3; +1 dự phòng (N+1) = 4 GPU; thêm headroom 50% → 6 GPU
- **Chi phí ví dụ (giả định đơn giá — luôn nói rõ đây là giả định):** 6 GPU × 24 giờ × 30 ngày = 4.320 GPU-hours; nếu 2 USD/giờ (cloud GPU đời mới, số thực tế do bạn điền theo mức thị trường bạn biết) → ~8.640 USD/tháng → nằm trong ngân sách 20.000 USD
- **Check khác:** băng thông: 80M request × 1KB ≈ 80 GB/ngày → không đáng kể so với GPU
- **Cách cắt nếu vượt:** batching lớn hơn, GPU dùng đúng chỗ (không idle giữa peak), model nhỏ hơn cho tier thấp, chuyển batch không khẩn cấp sang spot instances

**Câu hỏi follow-up:**
- Nếu traffic tăng 10x sau một chiến dịch marketing, bạn scale bằng cách nào trong 24 giờ (chưa kịp mua GPU mới)?
- Bạn sẽ monitor tín hiệu nào để biết hệ thống đang tiến gần giới hạn capacity?

**Dấu hiệu sai (common wrong answers):**
- Bỏ qua peak, sizing theo QPS trung bình → sập vào giờ cao điểm
- Đưa chi phí mà không nhân với số giờ chạy thực tế, hoặc dùng đơn giá không rõ nguồn nhưng lại trình bày như số chắc chắn

## Câu hỏi 9 - Chọn kiến trúc cho fraud detection (danh giá độ khó: 2 sao)

**Câu hỏi:** Hệ thống phát hiện gian lận thanh toán nên real-time hay batch? Nếu là cả hai, kiến trúc hybrid hoạt động như thế nào?

**Tình huống:** Fintech có 500.000 giao dịch/ngày. Yêu cầu nghiệp vụ: (a) chặn giao dịch đáng ngờ trong vòng 100ms, (b) phát hiện ring lừa đảo hoạt động tích lũy theo tuần (dấu hiệu chỉ hiện ra khi nhìn 50 giao dịch cùng lúc), (c) ngân sách engineering nhỏ — team chỉ có 4 người, không thể maintain 2 hệ thống hoàn toàn tách biệt.

**Điểm nhà phỏng vấn mong đợi:**
- Nhận ra 2 yêu cầu (a) và (b) thuộc 2 tầng latency khác nhau → kiến trúc hybrid
- Real-time: features online (số dư, velocity 1 giờ gần nhất) + model điểm số trong 100ms
- Batch/mini-batch: graph features, aggregation theo tuần, model nặng hơn
- Làm sao 2 tầng dùng chung data platform và không duplicate feature logic
- Nêu cách đưa kết quả batch quay lại (batch score → update user risk tier → ảnh hưởng real-time threshold)

**Gợi ý trả lời:**
- **Real-time path (100ms):** event → stream processing (Flink) tính velocity features → online feature store (Redis) → model nhẹ (GBDT/logistic) trả fraud score → rule engine quyết định chặn/chấp nhận/challenge (3DS)
- **Batch path (hàng ngày/tuần):** chạy graph analytics (các tài khoản cùng thiết bị/IP), aggregation features, model nặng hơn; output ghi vào feature store làm "risk tier" cho user
- **Hybrid:** batch đóng vai trò cập nhật state (risk tier, known ring), real-time đọc state đó và kết hợp với signal tức thời → chặn được cả 2 loại fraud
- **Data sharing:** cùng 1 feature store/feature definitions, tránh 2 team viết 2 phiên bản feature lệch nhau
- **Evaluation:** precision/recall theo fraud rate thấp (imbalance); dùng AUC/PR-AUC, và business metric = tiền fraud được ngăn / tiền chặn nhầm

**Câu hỏi follow-up:**
- Fraud rate chỉ 0,2% — accuracy 99,8% có nghĩa là model dự đoán "không fraud" mọi thứ. Bạn đánh giá model kiểu gì?
- Làm sao tránh chặn nhầm khách hàng tốt khi model sai (false positive cost cao hơn)?

**Dấu hiệu sai (common wrong answers):**
- Chọn 1 trong 2 mà bỏ qua yêu cầu còn lại trong tình huống
- Dùng accuracy làm metric chính cho bài toán imbalance

## Câu hỏi 10 - Chẩn đoán sự cố: cache hit rate và chất lượng đầu ra (danh giá độ khó: 3 sao)

**Câu hỏi:** Sau khi deploy, hệ thống RAG của bạn: cache hit rate giảm từ 45% xuống 12%, latency p95 tăng từ 1,8s lên 4,6s, và đội support phàn nàn câu trả lời "sai ngữ cảnh" nhiều hơn. Bạn điều tra và xử lý như thế nào?

**Tình huống:** Thứ Hai đầu tuần, sau khi team deploy phiên bản mới cuối tuần (đổi system prompt + upgrade embedding model + thêm 3 nguồn dữ liệu mới), 3 số liệu trên xấu đi cùng lúc. Có 25% user báo chatbot trả lời sai. Bạn là on-call AI Engineer. Giám đốc hỏi: "rollback hay sửa tiếp?" — bạn cần trả lời trong 30 phút với dữ liệu.

**Điểm nhà phỏng vấn mong đợi:**
- Phương pháp điều tra có hệ thống: xác định regression bằng cách so sánh trước/sau deploy, chia theo cohort
- Nhận ra 3 triệu chứng có thể cùng 1 root cause (ví dụ đổi prompt/embedding làm semantic cache miss + retrieval sai)
- Phân biệt latency tăng do cache miss (tăng load model) vs do queueing
- Chiến lược: rollback nhanh để phục vụ user trước, điều tra sau (blameless)
- Có kế hoạch thử nghiệm từng thay đổi (điều tra theo A/B từng biến)

**Gợi ý trả lời:**
- **Bước 1 — stop the bleeding:** so sánh metric trước/sau mốc deploy (deployment marker trên dashboard); nếu 3 metric đổi đúng lúc 1 commit → nghi ngờ chính xác. Rollback hoặc feature flag tắt thay đổi → xem metric có quay về không
- **Bước 2 — phân tích cache:** hit rate 45%→12% — kiểm tra xem có phải đổi system prompt làm exact-match cache miss (cache key đổi hết)? Hay đổi embedding làm semantic cache (cosine similarity với ngưỡng cũ không còn đúng vì vector model mới) → cả 2 đều giải thích hit rate
- **Bước 3 — phân tích latency:** cache miss 33 điểm phần trăm → nhiều request hơn phải gọi model → queue dài hơn → p95 tăng. Kiểm tra decomposition: TTFT, queue time, decode time trên dashboard
- **Bước 4 — chất lượng:** đổi embedding model mà không rebuild full index → vấn đề câu hỏi 7 xảy ra → retrieval trả tài liệu sai → câu trả lời sai ngữ cảnh. Kiểm tra version index có trộn không
- **Root cause khớp nhau:** 1 thay đổi (upgrade embedding + đổi prompt) gây ra cả 3 triệu chứng → không phải 3 bug độc lập
- **Phòng ngừa:** canary deploy 5% traffic, chạy golden set 200 câu hỏi trước khi swap, giữ index cũ có thể swap về ngay

**Câu hỏi follow-up:**
- Bạn xây dựng bộ kiểm thử nào để phát hiện sự cố kiểu này TRƯỚC khi lên production?
- Giả sử rollback không được (thay đổi đã có trong migration data), bạn patch bằng cách nào?

**Dấu hiệu sai (common wrong answers):**
- Ngay lập tức đổ lỗi cho "model dở" mà không trace theo timeline deploy
- Chẩn đoán 3 vấn đề là 3 bug riêng biệt, không tìm mối liên hệ giữa chúng

## Câu hỏi 11 - Chiến lược fallback khi hệ thống AI gặp sự cố (danh giá độ khó: 2 sao)

**Câu hỏi:** Thiết kế fallback strategy cho hệ thống AI: khi model chính down, khi latency vượt ngưỡng, khi đầu ra gây rủi ro. Bạn phân tầng graceful degradation thế nào?

**Tình huống:** Vendor LLM chính của bạn có sự cố lớn 40 phút (rate limit hàng loạt + timeout 50%). Trong 40 phút đó: chatbot trả lỗi 500 cho toàn bộ user, bot hỗ trợ hoàn toàn chết, và một số request treo 60 giây rồi fail. Sếp yêu cầu: lần sau, user phải luôn nhận được câu trả lời hữu ích, và hệ thống không bao giờ "treo" — chỉ chậm hơn hoặc đơn giản hơn.

**Điểm nhà phỏng vấn mong đợi:**
- Fallback phân tầng (tiers), không phải binary "hoạt động hoặc chết"
- Circuit breaker: phát hiện lỗi nhanh, fail fast thay vì đợi timeout, half-open để phục hồi
- Rủi ro đầu ra: guardrail chặn câu trả lời nguy hiểm → template/thuật toán thay thế
- Ví dụ concrete: model chính → model dự phòng nhỏ hơn → cache → rule-based → "tôi không thể trả lời ngay"
- Telemetry: đo tỷ lệ fallback, cảnh báo khi fallback tier cao bất thường

**Gợi ý trả lời:**
- **Tier 0 — bình thường:** model chính, full quality
- **Tier 1 — degraded:** latency vượt 3s hoặc lỗi rate > 5% → chuyển model dự phòng (vendor thứ 2 hoặc model nhỏ tự host); circuit breaker mở sau N lỗi liên tiếp (fail fast trong vài trăm ms)
- **Tier 2 — cache:** model dự phòng cũng fail → serve câu trả lời từ semantic cache vẫn còn hạn
- **Tier 3 — deterministic:** rule/FAQ matching cho các câu hỏi hot (top 100 câu support trả lời được bằng template)
- **Tier 4 — honest fail:** trả thông điệp rõ ràng + retry sau, KHÔNG bao giờ treo request; timeout mọi tầng (ví dụ tier chính 10s, tier dự phòng 5s)
- **Rủi ro output:** guardrail check (việt hóa toxic, PII leak, prompt injection) trước khi trả; fail → dùng template an toàn
- **Ops:** dashboard tỷ lệ requests theo tier; alert khi tier ≥2 quá 1% traffic; game day luyện sự cố định kỳ

**Câu hỏi follow-up:**
- Làm sao tránh tình huống fallback tier cao quá lâu mà không ai biết (silent degradation)?
- Khi nào nên từ chối phục vụ hoàn toàn thay vì trả lời bằng model yếu hơn?

**Dấu hiệu sai (common wrong answers):**
- Chỉ có 1 tầng fallback (vendor B) mà quên mất vendor B cũng có thể cùng sự cố / cùng region
- Không đặt timeout cụ thể cho từng tier → lỗi "treo 60 giây" như trong tình huống
