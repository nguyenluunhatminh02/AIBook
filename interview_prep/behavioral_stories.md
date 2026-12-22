# 10 câu chuyện STAR — Behavioral Stories cho phỏng vấn AI Engineer

Tài liệu này gồm **10 câu chuyện STAR** (Situation – Task – Action – Result) xây dựng từ các dự án và bài học trong **AIBook**. Mỗi câu chuyện bám sát một chủ đề behavioral mà nhà phỏng vấn thường hỏi, kèm tham chiếu lesson cụ thể để bạn đào sâu kỹ thuật đằng sau.

## Mục lục

| # | Chủ đề | Câu chuyện | Độ khó |
|---|--------|------------|--------|
| 1 | Debugging production model | AUC sụt 0.91 → 0.84 vì null rate tăng 5 lần | ⭐⭐ |
| 2 | Optimizing inference latency | p99 latency 850ms → 190ms cho API dự đoán | ⭐⭐⭐ |
| 3 | Handling data drift | PSI cảnh báo drift trên spam detector | ⭐⭐ |
| 4 | Collaborating with stakeholders | Báo cáo 87% thay vì 94% "đẹp mắt" | ⭐⭐⭐ |
| 5 | Making technical trade-offs | Chọn TF-IDF + LogisticRegression thay vì LLM | ⭐⭐ |
| 6 | Leading a project | Dẫn dắt offline RAG assistant qua 6 milestone | ⭐⭐⭐ |
| 7 | Handling failure | CI/CD xanh trên local, fail trên production | ⭐⭐ |
| 8 | Mentoring | Dạy junior đọc kết quả evaluation | ⭐⭐ |
| 9 | Conflict resolution | Disagreement về việc có nên retrain không | ⭐⭐⭐ |
| 10 | Ethical dilemma | Phát hiện bias trong model screening | ⭐⭐⭐ |

## Cách dùng tài liệu này

1. **Đọc như câu chuyện, không như đáp án**: nhà phỏng vấn muốn nghe bạn *suy nghĩ* thế nào, không phải bạn thuộc lòng.
2. **Nhớ cấu trúc STAR** — mỗi phần có giới hạn thời gian tự nhiên:
   - **Situation**: 15–20% thời lượng, bối cảnh + con số cụ thể.
   - **Task**: 10%, bạn được giao trách nhiệm gì.
   - **Action**: 50–60%, các bước cụ thể bạn làm (đây là phần nhà phỏng vấn quan tâm nhất).
   - **Result**: 20%, kết quả đo lường được + bài học.
3. **Tự personal hóa**: đổi số liệu, tên hệ thống cho khớp kinh nghiệm thật của bạn — nhưng giữ nguyên cấu trúc suy luận.
4. **Chuẩn bị follow-up**: mỗi câu chuyện có mục "Câu hỏi đào sâu" — tập trả lời thành lời, không chỉ đọc.

---

## Câu chuyện 1 — Debugging production model: AUC sụt từ 0.91 xuống 0.84

**Chủ đề:** Debugging production model
**Tham chiếu AIBook:** `ai_engineer_interview/10_model_debugging.md`, Bài 22.4 (Evaluation Report: Failure Analysis), Bài 22.6 (Runbook, Rollback & Blameless Postmortem), Bài 20.6 (Data Quality & Indexing)

### Situation

Mô hình chấm điểm tín dụng chạy production, AUC trên holdout = **0.91**. Tuần đầu sau deploy ổn định. Sang tuần thứ hai, dashboard báo **AUC = 0.84** và số khoản vay bị từ chối tăng **12%**. Log cho thấy **15% giá trị feature bị null** thay vì 2% như bình thường. Product Manager hỏi: "Fix trong hôm nay được không?"

### Task

Tôi là ML engineer trực tiếp on-call. Trách nhiệm: (1) tìm root cause trong hạn chót cuối ngày, (2) ngăn thiệt hại tiếp tục cho khách hàng, (3) viết postmortem để sự cố không lặp lại — không chỉ "fix cho qua".

### Action

**Bước 1 — Phân loại sự cố trước khi chạm vào model.** Tôi tách ba khả năng: `training-serving skew`, `concept drift`, hay `data quality bug`. Triết lý: *"model yếu đi" ≠ "data đổi" ≠ "label đổi"* — sửa nhầm tầng thì tốn thời gian nhất mà ít khả năng đúng nhất.

**Bước 2 — Kiểm tra data pipeline trước tiên.** So sánh distribution feature tuần 1 vs tuần 2. Null rate nhảy từ 2% → 15% là tín hiệu data quality bug ở upstream service, không phải model tự nhiên "yếu đi". Kiểm tra `git log`, schema version, feature store config, dependency version trong 14 ngày gần nhất.

**Bước 3 — Slice analysis theo segment.** Tôi tính lại AUC theo từng nhóm khách hàng — nhóm nào sụt nặng nhất? Kết quả: nhóm có null feature tập trung, xác nhận hypothesis data corruption chứ không phải distribution shift toàn cục.

**Bước 4 — Hành động ngắn hạn.** Rollback model cũ (version trước còn served) qua TF Serving version rollout — damage đã lớn, cần dừng bleeding trước khi điều tra sâu. Bật cảnh báo `null_rate > 5%` ngay.

**Bước 5 — Hành động dài hạn.** Thêm data quality check khi ingest (Bài 20.6), ghi runbook chi tiết các bước đã đi qua (Bài 22.6), tổ chức blameless postmortem — tập trung vào "process nào đã cho phép null rate tăng 5 lần mà không ai biết", không tập trung vào "ai commit code đó".

### Result

- **Trong 2 giờ**: rollback hoàn tất, AUC về mức baseline, số từ chối quay lại bình thường.
- **Trong 1 tuần**: thêm data quality gate chặn ingest khi `null_rate > 5%`, thêm dashboard alert, viết runbook cho 3 loại sự cố data-related.
- **Bài học**: Khi production model sụt metric, **data pipeline là nghi phạm số một**, không phải model. Tôi ghi nhớ nguyên tắc: *"check the data before you touch the model"*.

### Câu hỏi đào sâu

- Nếu chỉ có 15% null nhưng AUC chỉ giảm 0.07 — bạn giải thích thế nào về khoảng cách đó, và có cần retrain ngay không?
- Làm sao phân biệt `concept drift` (mô hình cũ không còn đúng) với `data quality bug` (dữ liệu vào bị hỏng)?

---

## Câu chuyện 2 — Optimizing inference latency: từ p99 850ms xuống 190ms

**Chủ đề:** Optimizing inference latency
**Tham chiếu AIBook:** Bài 26.2 (Metrics & SLOs: p50/p95/p99 Latency), Bài 26.3 (Token Cost Engineering: Caching & Batching), Bài 26.4 (Quantization Pareto trên llama.cpp), Bài 26.6 (Load Testing), Bài 28.1 (Model Compression & Quantization), Bài 21.4 (Dockerfile Multi-stage cho ML Service)

### Situation

API dự đoán phục vụ ~2000 requests/phút, nhưng **p99 latency = 850ms** — vượt SLO 300ms đã cam kết với khách hàng enterprise. p50 chỉ 120ms, nghĩa là tail latency rất tệ: 5% request chậm nhất đang kéo trải nghiệm xuống. Business đang đàm phán contract mới, latency là điều kiện ký.

### Task

Tôi được giao giảm p99 xuống dưới 300ms trong 2 tuần, **không hy sinh accuracy quá ngưỡng chấp nhận** (tối đa 0.5 điểm % AUC), và phải chứng minh bằng load test, không phải benchmark lý thuyết.

### Action

**Bước 1 — Đo trước, tối ưu sau.** Tôi không đoán. Chạy load test (Bài 26.6) lấy baseline: p50=120ms, p95=400ms, p99=850ms. Phân rã latency bằng tracing (Bài 26.1): 45% thời gian ở preprocessing, 40% model forward, 15% overhead Python/serialization. **Phân rã bằng chứng** quyết định tôi tối ưu chỗ nào, không tối ưu theo cảm tính.

**Bước 2 — Tấn công preprocessing (45%).** Feature extraction đang chạy đồng bộ từng request. Tôi chuyển sang caching feature đã tính (key = hash của input) và precompute batch — giảm 45% đó xuống còn ~10%.

**Bước 3 — Tấn công model (40%).** Model PyTorch float32. Tôi thử `torch.compile` + half precision (FP16): latency forward giảm ~40%, AUC giảm 0.2 điểm % — nằm trong ngưỡng chấp nhận. Với quantization (Bài 28.1), tôi chạy thử INT8: nhanh hơn nữa nhưng AUC giảm 0.8 điểm % — **vượt ngưỡng**, nên tôi từ chối và ghi lại lý do trong ADR (Bài 22.3).

**Bước 4 — Tấn công overhead (15%).** Gunicorn sync worker → `uvicorn` + `--workers` phù hợp, chuyển sang Docker multi-stage image (Bài 21.4) giảm cold start.

**Bước 5 — Load test lại.** Chạy cùng kịch bản load test trước đó, lặp lại 3 lần lấy median. Không tin một lần chạy duy nhất.

### Result

- **p99: 850ms → 190ms** (giảm 78%), vượt SLO 300ms với margin rộng.
- **Accuracy**: AUC giảm 0.2 điểm % (trong ngưỡng, ghi rõ trong report).
- **Không chọn INT8** dù nhanh hơn — trade-off accuracy vượt ngưỡng; giải thích được trong ADR tại sao chọn FP16 thay vì INT8.
- Contract enterprise ký được với SLO mới p99 < 300ms.

**Bài học**: Latency optimization là **quá trình đo → phân rã → tối ưu bottleneck lớn nhất → đo lại**, không phải áp dụng một kỹ thuật "hot" tùy tiện. Và luôn định lượng trade-off accuracy trước khi quyết định.

### Câu hỏi đào sâu

- Nếu sau tất cả optimization, p99 vẫn 350ms — bạn thương lượng SLO hay tiếp tục tối ưu? Tiêu chí quyết định?
- `torch.compile` có thể làm tăng cold start — bạn xử lý chuyện này trong production ra sao?

---

## Câu chuyện 3 — Handling data drift: PSI cảnh báo trên spam detector

**Chủ đề:** Handling data drift
**Tham chiếu AIBook:** Bài 22.5 (Drift Detection: PSI & Isolation Forest), `capstone_plans/toxic_spam_detector_with_drift_monitor.md`, Bài 22.2 (MLflow Model Registry), Bài 22.6 (Runbook, Rollback & Blameless Postmortem)

### Situation

Tôi xây spam classifier (TF-IDF + LogisticRegression) trên SMS Spam Collection, F1-spam = 0.94, đã deploy qua FastAPI. Ba tháng sau, drift monitor tự viết bằng **PSI** (Population Stability Index) phát hiện: PSI của feature `msg_length` vượt ngưỡng 0.2 trong 2 tuần liên tiếp, và tỷ lệ spam dự đoán trong traffic tăng từ 13% lên 21%. Support hỏi: "Model có còn đáng tin không?"

### Task

Tôi cần: (1) xác nhận đây là drift thật hay false alarm, (2) phân biệt `data drift` (input đổi) với `concept drift` (quan hệ input-label đổi), (3) hành động đúng — không retrain mù quáng, không bỏ qua cảnh báo.

### Action

**Bước 1 — Xác minh cảnh báo bằng multiple signals.** PSI > 0.2 là ngưỡng shift đáng kể (`PSI = Σ (p_i - q_i) · ln(p_i / q_i)`), nhưng một mình PSI chưa đủ. Tôi kiểm tra thêm: distribution của top spam keywords, tỷ lệ null/empty message, và Isolation Forest (Bài 22.5) trên feature space để bắt outlier cluster mới.

**Bước 2 — Phân loại drift.** So sánh labeled sample nhỏ (tôi annotate 200 tin mới): tỷ lệ spam thật trong traffic **có tăng thật** (13% → ~19%). Đây không phải model sai — **đã có spam campaign mới** gửi tin nhắn quảng cáo có cấu trúc khác (dài hơn, nhiều link ngắn hơn). `Data drift` thực sự, nhưng `concept drift` nhẹ: relationship giữa `n_urls` và label vẫn đúng, chỉ marginal distribution đổi.

**Bước 3 — Quyết định có retrain không.** Tôi không retrain ngay. Thay vào đó: (a) giữ model hiện tại vì labeled evaluation trên 200 tin mới cho thấy F1-spam vẫn 0.92 — drift chưa làm model hỏng, (b) tăng tần suất monitor sang daily thay vì weekly, (c) chuẩn bị retrain pipeline sẵn để chạy khi F1 ước lượng tụt dưới 0.88.

**Bước 4 — Khi F1 ước lượng tụt dưới ngưỡng** (tuần thứ 5): retrain với data mới, log experiment lên MLflow (Bài 22.2), so sánh với model cũ trên cùng holdout, promote qua Model Registry với gating. Rollback plan ghi sẵn trong runbook.

**Bước 5 — Viết lại runbook.** Ghi rõ ngưỡng: PSI > 0.2 trong 2 kỳ → investigate; PSI > 0.2 + F1 ước lượng < 0.88 → retrain; PSI > 0.5 → rollback consideration ngay lập tức.

### Result

- **Không retrain thừa** (tiết kiệm ~4 giờ compute + review) vì chứng minh được model vẫn khỏe ở tuần 1–4.
- **Không bỏ lỡ drift thật**: retrain đúng lúc tuần 5, F1-spam quay lại 0.93.
- Runbook 3 ngưỡng trở thành reference cho team; monitor chạy tự động, không cần người hỏi "model còn đáng tin không?" nữa.

**Bài học**: Drift monitor không phải cờ hiệu "retrain ngay" — nó là **cơ chế để bạn đưa ra quyết định có bằng chứng**. Luôn cross-check PSI với labeled sample và business signal trước khi hành động.

### Câu hỏi đào sâu

- Làm sao phân biệt data drift vô hại (marginal distribution đổi nhưng relationship giữ nguyên) với concept drift nguy hiểm (model không còn đúng)?
- Nếu không có label mới để kiểm tra — bạn đánh giá model còn đáng tin bằng cách nào?

---

## Câu chuyện 4 — Collaborating with stakeholders: báo cáo 87% thay vì 94%

**Chủ đề:** Collaborating with stakeholders
**Tham chiếu AIBook:** `ai_engineer_interview/08_scenario_behavioral.md` (Câu hỏi 4), Bài 22.3 (ADR - Architecture Decision Records), Bài 22.4 (Evaluation Report: Baseline vs Improvement)

### Situation

Demo với khách hàng lớn vào thứ Sáu. Test set chính thức cho **accuracy 87%**. Product Manager yêu cầu tôi ghi trong báo cáo **94%** — bằng cách loại 120 mẫu "borderline" khỏi evaluation. Sếp nói: "Những mẫu đó không phải lỗi model, loại ra là hợp lý, và khách hàng không cần biết." Tôi là người viết báo cáo.

### Task

Tôi cần xử lý tình huống mà: (1) không viết số liệu sai vào tài liệu chính thức, (2) không làm sếp và team mất mặt trước khách hàng, (3) giữ được credibility dài hạn của cả team.

### Action

**Bước 1 — Hiểu áp lực, không phản ứng ngay.** Tôi hỏi lại để hiểu: "120 mẫu này là corrupted data hay genuinely hard cases?" — vì câu trả lời quyết định everything.

**Bước 2 — Phân biệt hai khái niệm.** Nếu 120 mẫu là **corrupted data** (text rỗng, label sai, duplicate) → loại có thể hợp lý, nhưng phải: (a) chứng minh bằng tiêu chí objective, (b) áp dụng nhất quán cho mọi experiment, (c) ghi rõ exclusion criteria **trước khi** nhìn kết quả. Nếu là **hard cases** → loại ra là research misconduct, vì hard cases chính là nơi model cần giỏi nhất.

**Bước 3 — Đề xuất phương án win-win.** Tôi trình bày với sếp bằng ngôn ngữ kinh doanh, không moralizing:
- Slide kỹ thuật: **87% overall** (minh bạch, có CI).
- Slide tổng kết: **"87% overall, 94% excluding corrupted samples (n=120, criteria: ...)"** — vẫn có câu chuyện tích cực, nhưng không có gì giấu giếm.
- Kèm theo: lỗi trên 120 mẫu corrupted đó là lỗi data pipeline, không phải model — và tôi đang fix nó.

**Bước 4 — Ghi lại bằng văn bản.** Tôi gửi email tóm tắt quyết định evaluation protocol (pre-registered metric), lưu vào ADR (Bài 22.3). Nếu bị ép cứng hơn, tôi có escalation path: tech lead → ethics. **Không bao giờ ký tên vào số liệu sai.**

**Bước 5 — Sau demo.** Khách hàng hài lòng với sự minh bạch (họ phát hiện ra team biết mình đang measure gì). Data pipeline fix giảm corrupted samples từ 120 xuống 18.

### Result

- Báo cáo giữ được cả hai con số, đúng cách tính, khách hàng ký contract.
- Evaluation protocol thành văn bản — mọi experiment sau phải tuân theo, không còn "loại mẫu cho số đẹp".
- Sếp sau đó chủ động hỏi tôi trước khi quyết định cách report — trust được xây dựng từ sự thẳng thắn có phương án.

**Bài học**: Phản đối stakeholder hiệu quả không phải là nói "không", mà là **"không — và đây là phương án tốt hơn cho cả hai bên"**. Đưa rủi ro bằng ngôn ngữ business, không bằng ngôn ngữ đạo đức.

### Câu hỏi đào sâu

- Nếu sếp nói "đây là quyết định của tôi, em cứ làm" — email escalation của bạn viết thế nào?
- Trong tình huống model bias đang deploy, bạn báo cáo rủi ro thế nào để không bị coi là "cản trở tiến độ"?

---

## Câu chuyện 5 — Making technical trade-offs: chọn TF-IDF + LogisticRegression thay vì LLM

**Chủ đề:** Making technical trade-offs
**Tham chiếu AIBook:** `capstone_plans/toxic_spam_detector_with_drift_monitor.md`, Bài 26.3 (Token Cost Engineering), Bài 27.4 (LLM Cost Optimization), Bài 22.3 (ADR), Bài 20.5 (PostgreSQL vs SQLite: Khi nào phải chuyển)

### Situation

Team muốn build spam detector cho 50.000 tin/ngày. Có hai hướng: (A) fine-tune LLM nhỏ để phân loại, (B) TF-IDF + LogisticRegression truyền thống. Senior engineer đề xuất LLM vì "AI mới, accuracy sẽ tốt hơn". Ngân sách cloud của team giới hạn, và Quadro T1200 4GB là máy dev duy nhất.

### Task

Tôi cần đưa ra recommendation có bằng chứng cho tech lead, không phải opinion. Tiêu chí: accuracy, latency, cost, maintainability, và khả năng chạy offline trên phần cứng hiện có.

### Action

**Bước 1 — Định nghĩa tiêu chí trước khi so sánh.** Tôi viết ADR (Bài 22.3) liệt kê tiêu chí + weight: accuracy (30%), cost/1k tin (25%), p99 latency (20%), maintainability (15%), hardware feasibility (10%). Định nghĩa trước → không "chọn rồi biện minh".

**Bước 2 — Benchmark thực tế, không phải đọc marketing.** Tôi chạy cả hai hướng trên cùng test set:
- **TF-IDF + LR**: F1-spam = 0.94, latency 3ms/request, cost ≈ $0 (chạy CPU), offline hoàn toàn.
- **LLM (Qwen2.5-1.5B GGUF Q4)**: F1-spam = 0.96, latency 800ms/request (CPU), cost tính theo token — với 50k tin/ngày ≈ $12/ngày ≈ **$360/tháng**.

**Bước 3 — Phân tích Pareto.** LLM hơn **0.02 F1** nhưng đắt hơn và chậm hơn **~260 lần**. Với bài toán spam — nơi false positive (blocking tin thật) có chi phí cao — tôi tính `Expected cost = C_FP·FP + C_FN·FN`: chi phí business của việc trả thêm $360/tháng cho 0.02 F1 **không tương xứng**, vì đã có human review cho edge cases.

**Bước 4 — Đề xuất phương án hybrid (không phải binary).** Dùng TF-IDF + LR làm primary (fast, cheap), chỉ route **uncertain samples** (probability trong khoảng 0.4–0.6) sang LLM để re-rank — ~5% traffic, cost giảm 95% nhưng giữ accuracy ở vùng khó.

**Bước 5 — Ghi quyết định + kill criteria.** ADR ghi: "Chọn (B) + hybrid routing. Revisit nếu: F1 của baseline tụt < 0.90, hoặc cost LLM giảm 10x, hoặc latency budget nới lên > 1s."

### Result

- Recommendation được tech lead duyệt, triển khai trong 1 tuần.
- Cost thực tế: **$18/tháng** (chỉ 5% traffic qua LLM), thay vì $360.
- F1-spam thực tế = 0.945 (gần mức pure-LLM 0.96), latency p99 = 45ms.
- ADR trở thành reference cho các quyết định tech sau — team học được cách **định nghĩa tiêu chí trước, benchmark sau, ghi kill criteria**.

**Bài học**: Technical trade-off không phải "cái nào hay hơn" mà là **"cái nào tốt nhất cho ràng buộc của tôi, và khi nào tôi sẽ thay đổi quyết định"**. Luôn có kill criteria viết sẵn — không có nó, decision trở thành dogma.

### Câu hỏi đào sâu

- Nếu sếp vẫn muốn LLM vì "marketing muốn nói có AI trong sản phẩm" — bạn thương lượng thế nào?
- Làm sao chọn weight cho các tiêu chí mà không bị bias vào kết quả mình mong muốn từ đầu?

---

## Câu chuyện 6 — Leading a project: offline RAG assistant qua 6 milestone

**Chủ đề:** Leading a project
**Tham chiếu AIBook:** `capstone_plans/offline_rag_assistant.md`, Bài 22.1 (Experiment Tracking), Bài 23.1 (Golden Sets & Eval Harness), Bài 23.2 (RAG Retrieval Metrics)

### Situation

Tôi được giao dẫn dắt dự án RAG assistant **hoàn toàn offline** trên corpus AIBook (~60–80 docs), chạy trên Quadro T1200 4GB, không API key. Quy mô: ~90–100h build + 15–20h đọc sách, 8–10 tuần part-time. Có 2 junior engineers tham gia, mỗi người 1.5h/ngày. Project plan gốc hẹn 5–7 tuần — nhưng tính kỹ thì thiếu realistic.

### Task

Lãnh đạo dự án sao cho: (1) deliver đúng hạn với nguồn lực ít ỏi, (2) junior được học chứ không chỉ được sai, (3) mọi số liệu reproducible (nguyên tắc AIBook: *"mọi số liệu tự chạy xác minh, không copy số"*), (4) không để project "treo" vì một milestone khó.

### Action

**Bước 1 — Chia milestone theo rủi ro, không theo thứ tự đẹp.** Tôi reorder plan: milestone khó nhất (hybrid retrieval + rerank) được **đặt giữa timeline với buffer bảo vệ**, không phải cuối cùng. Milestone 0 (offline bootstrap + smoke test) làm ngày đầu — *"loại bỏ rủi ro cài đặt fail giữa chừng, failure mode được nhắc lại nhiều nhất trong mọi review"*.

**Bước 2 — Đóng băng data ngay từ đầu.** `corpus_manifest.txt` (file + sha256), `chunk_v1`, `qrels_v1` — mọi metric M2–M5 chỉ có ý nghĩa khi ba thứ này không đổi. Tôi review manifest cùng cả team trước khi ai viết dòng code pipeline nào.

**Bước 3 — Weekly sync 30 phút với format cố định.** Mỗi người trả lời: (1) tuần qua làm gì, có số liệu gì, (2) tuần tới làm gì, (3) blockers. Tôi block time giải quyết blocker trong 24h — junior hay bị treo nhiều ngày vì một dependency nhỏ mà không dám hỏi.

**Bước 4 — Pair programming cho milestone khó.** Junior A làm retrieval logic, tôi pair 2 buổi/tuần; Junior B làm eval harness (Bài 23.1) với golden set tôi review kỹ. Nguyên tắc: *tôi không viết code thay — tôi đặt câu hỏi để họ tự tìm*.

**Bước 5 — Giữ evaluation discipline.** Mọi metric phải chạy trên golden set đóng băng, có seed, có mean±std (Bài 23.5). Khi một junior báo "recall@10 = 0.85", tôi hỏi lại: *"chạy mấy lần? mean±std là bao nhiêu? baseline là bao nhiêu?"* — thói quen đó theo họ cả project.

**Bước 6 — Điều chỉnh plan trung thực.** Tuần 4 tôi phát hiện plan gốc thiếu reading budget (15–20h đọc sách không được tính). Tôi công khai revise timeline lên 8–10 tuần với stakeholder thay vì âm thầm crunch — crunch chỉ che giấu vấn đề, không giải quyết nó.

### Result

- **Project delivered đúng revised timeline** (tuần 9): BM25 → dense+hybrid → rerank+grounded generation → agent core → serving, mọi milestone có eval report.
- Junior A tự tin đọc được retrieval metrics và propose experiment riêng ở tuần 6; Junior B viết được eval harness có regression test (Bài 23.6).
- Mọi số liệu reproducible: `pytest` xanh trên máy khác, seed cố định, golden set không đổi.
- Stakeholder chấp nhận revise timeline vì thấy plan trung thực hơn plan optimistic — trust tăng.

**Bài học**: Leadership trong ML project = **quản lý rủi ro + giữ kỷ luật evaluation + bảo vệ nguồn lực của team**. Kế hoạch trung thực với buffer được chấp nhận dễ hơn kế hoạch đẹp rồi missed deadline.

### Câu hỏi đào sâu

- Nếu junior liên tục trễ deadline vì underestimate — bạn xử lý thế nào mà không micromanage?
- Làm sao cân bằng giữa "để junior học bằng cách sai" và "project không được trễ"?

---

## Câu chuyện 7 — Handling failure: CI/CD xanh trên local, fail trên production

**Chủ đề:** Handling failure
**Tham chiếu AIBook:** Bài 21.7 (CI/CD với GitHub Actions), Bài 21.6 (Testing ML API với pytest), Bài 21.5 (docker-compose + Healthcheck + Smoke Test), Bài 22.6 (Runbook, Rollback & Blameless Postmortem)

### Situation

Tôi thêm feature mới vào ML API, `pytest` xanh (87 tests pass), CI trên GitHub Actions xanh, tôi merge vào main. **15 phút sau** production container crash-loop: `/predict` trả về 500 cho 100% request. On-call Slack ping tôi. Root cause sau đó: dependency `scikit-learn` version bị resolve khác nhau — local và CI dùng 1.4.1 (pin trong requirements.txt), nhưng Docker build cache cũ giữ image với sklearn 1.3.0, và model pickle **không tương thích cross-version**.

### Task

Tôi cần: (1) restore service trong vài phút, (2) tìm root cause thật sự (không phải "rebuild là hết"), (3) sửa process để failure mode này không thể lặp lại.

### Action

**Bước 1 — Stop the bleeding trước tiên.** Rollback container sang image version trước (đã có trong registry). Service phục hồi trong 3 phút. Tôi học được bài học từ Bài 22.6: *"rollback là hành động mặc định khi chưa biết root cause, không phải dấu hiệu thất bại"*.

**Bước 2 — Điều tra root cause có hệ thống.** Không đổ lỗi "Docker cache". Tôi trace: (a) `docker history` image cho thấy layer nào cũ, (b) so sánh `pip freeze` trong container vs requirements.txt, (c) xác nhận pickle sklearn version mismatch bằng error log cụ thể.

**Bước 3 — Sửa cả 3 tầng, không chỉ 1:**
- **Tầng code**: thêm `sklearn.__version__` assertion vào startup check — nếu version trong image ≠ version trong requirements.txt → fail fast ngay khi boot, không chờ request đầu tiên.
- **Tầng CI**: thêm smoke test (Bài 21.5) — CI phải **build Docker image và chạy 1 request thật**, không chỉ chạy pytest trên host. Pytest xanh ≠ image chạy được.
- **Tầng process**: bump `requirements.txt` → invalidate Docker cache bằng build arg chứa hash của requirements.txt.

**Bước 4 — Blameless postmortem.** Câu hỏi không phải *"sai ai"* mà *"process nào cho phép image cũ vượt qua CI"*. Câu trả lời: CI test code, không test image — khoảng trống process, không phải lỗi cá nhân.

**Bước 5 — Viết runbook.** Thêm mục "ML model pickle cross-version" vào runbook: triệu chứng, cách chẩn đoán, rollback command.

### Result

- **Downtime tổng: 11 phút** (từ crash đến rollback xong).
- **Trong 2 ngày**: startup version assertion + CI smoke test trên real image được thêm — failure mode này **không thể lặp lại** mà không bị chặn ở CI.
- Postmortem 1 trang, không blame cá nhân, team adopt "test the image, not just the code" thành chuẩn.

**Bài học**: Xử lý failure = **stop bleeding → find root cause → fix process, không fix người**. Và đặc biệt với ML systems: *"pytest xanh không có nghĩa là image chạy được"* — luôn test artifact cuối cùng bạn deploy.

### Câu hỏi đào sâu

- Nếu rollback cũng fail (image cũ bị xóa khỏi registry) — kế hoạch khẩn cấp của bạn là gì?
- Làm sao thuyết phục team chi thêm 10 phút CI cho smoke test trên image, khi deadline đang gấp?

---

## Câu chuyện 8 — Mentoring: dạy junior đọc kết quả evaluation

**Chủ đề:** Mentoring
**Tham chiếu AIBook:** Bài 22.4 (Evaluation Report: Baseline vs Improvement, Failure Analysis), Bài 23.5 (Statistical Rigor: seeds, mean±std, ablation), Bài 23.7 (Human Eval & Rubrics), `TEACHING_PROTOCOL.md`

### Situation

Junior engineer (3 tháng kinh nghiệm) gửi tôi báo cáo: *"Accuracy model mới = 96%, tăng 4% so với baseline — nên promote!"*. Khi tôi mở notebook ra: accuracy tính trên tập đã **data leakage** (vectorizer fit trên toàn dataset thay vì chỉ train), không có seed, chạy 1 lần duy nhất, và accuracy cao một phần do imbalance 9:1 (all-ham cũng được ~87%).

### Task

Tôi cần: (1) không approve kết quả sai, (2) junior học được cách đọc evaluation thật sự — không chỉ lần này mà cho mọi project sau, (3) giữ motivation của bạn ấy (phá vỡ niềm tin "mình đã làm tốt" cần sự khéo léo).

### Action

**Bước 1 — Hỏi, không nói.** Thay vì *"em sai rồi"*, tôi hỏi: *"Làm sao em biết accuracy 96% là do model tốt chứ không phải do data leakage? Chạy lại 5 lần với seed khác thì mean±std là bao nhiêu?"* — để bạn ấy tự phát hiện ra khoảng trống. Đây là nguyên tắc Socratic từ protocol đào tạo của tôi: *đặt câu hỏi 9 tầng, không dập đáp án*.

**Bước 2 — Chỉ ra 3 vấn đề bằng bằng chứng, không bằng cảm tính.**
1. **Leakage**: cho chạy experiment A/B — fit vectorizer ngoài Pipeline cho F1 = 0.99+ (inflated), fit trong Pipeline cho F1 thật. Khoảng cách tự nó nói lên tất cả.
2. **Không reproducible**: thêm seed, chạy 5 lần → mean±std lộ ra (F1 dao động ±0.015, không phải "tăng 4% chắc chắn").
3. **Metric sai cho imbalance**: accuracy 87% đạt được bởi model **không học gì cả** (all-ham). Đúng metric là F1-spam + macro-F1 (Bài 22.4).

**Bước 3 — Cho template, không cho fish.** Tôi gửi Evaluation Report template (Bài 22.4): baseline table, CI, seed protocol, failure analysis theo slice. Junior tự điền lại.

**Bước 4 — Review vòng 2 với cùng một checklist.** Lần này junior tự phát hiện ra leakage trước khi tôi kịp hỏi. Tôi explicitly nhận ra progress đó: *"Em tự bắt được vấn đề leakage lần này — đó chính là kỹ năng em cần"*.

**Bước 5 — Đặt ritual cho team.** Từ đó, mọi PR có model metric phải kèm: (a) seed + mean±std, (b) baseline so sánh, (c) ghi chú data split protocol. Junior trở thành người enforce checklist này cho project sau.

### Result

- Junior sửa báo cáo, F1 thật = 0.91 (không phải 0.96), nhưng **promotion vẫn được approve** vì failure analysis tốt và baseline honest.
- **3 tuần sau**, junior tự bắt được leakage trong project của người khác và viết ADR giải thích — mentoring đã "trở thành" independent judgment.
- Evaluation checklist thành chuẩn team, giảm số PR bị reject vì metric sai.

**Bài học**: Mentoring hiệu quả không phải *"nói cho biết đáp án"*, mà là **tạo tình huống để người kia tự tìm ra, rồi trao công cụ để họ tự lặp lại**. Động lực được giữ bằng cách công nhận tiến bộ cụ thể, không phải bằng cách bỏ qua sai lầm.

### Câu hỏi đào sâu

- Junior phản ứng phòng thủ: "em đã double-check rồi" — bạn tiếp tục cuộc trò chuyện thế nào?
- Làm sao mentor khi bạn không phải là senior duy nhất trong team, và người đó có sếp khác?

---

## Câu chuyện 9 — Conflict resolution: disagreement về việc có nên retrain không

**Chủ đề:** Conflict resolution
**Tham chiếu AIBook:** Bài 22.5 (Drift Detection), Bài 22.3 (ADR), Bài 23.6 (Regression Detection & Statistical Power), Bài 22.2 (Model Registry)

### Situation

Sau khi drift monitor báo PSI > 0.2, tranh luận nổ ra trong team: **Data Engineer** muốn retrain ngay vì "data đã đổi, model cũ vô dụng". **ML Engineer kia** (có quyền propose nhưng tôi là tech lead quyết định) phản đối: "Retrain với data mới mà chưa verify label quality = garbage in garbage out, và retrain tốn 6 giờ compute". Meeting sắp hết giờ, cả hai sides khá căng, và stakeholder đang chờ câu trả lời.

### Task

Tôi cần: (1) đưa ra quyết định đúng về kỹ thuật, (2) không làm ai cảm thấy bị ép buộc hay bị hạ thấp, (3) biến xung đột thành process tốt hơn thay vì để nó lặp lại.

### Action

**Bước 1 — Tách người khỏi vấn đề.** Tôi viết lại cả hai quan điểm lên whiteboard **bằng lời của họ, trung lập**:
- P1 (Data Engineer): "PSI > 0.2 nghĩa là marginal distribution đổi → risk model perform kém."
- P2 (ML Engineer): "PSI không nói gì về label quality; retrain vội có thể worse."

Cả hai đều đúng — họ đang tranh luận về **mức đủ bằng chứng để hành động**, không phải về đạo đức cá nhân. Gọi đúng vấn đề làm căng thẳng giảm ngay.

**Bước 2 — Đưa ra testable disagreement.** Thay vì ai to tiếng hơn thắng, tôi đề xuất: *"Chúng ta đều có thể sai. Hãy đặt câu hỏi empirical: model hiện tại còn perform không?"* — annotate 200 sample mới (bước mà cả hai bên đều đồng ý là feasible trong 1 ngày), tính F1 ước lượng.

**Bước 3 — Quyết định có điều kiện, ghi thành ADR.** Kết quả: F1 ước lượng = 0.92 (vẫn khỏe). Quyết định: **chưa retrain**, nhưng:
- Data Engineer **đúng** về việc cần monitor chặt hơn → tăng tần suất daily.
- ML Engineer **đúng** về việc chưa đủ bằng chứng retrain → nhưng tôi ghi kill criterion: *"F1 ước lượng < 0.88 trong 1 chu kỳ → retrain ngay, không cần họp"*.
- Cả hai góp phần vào runbook mới.

**Bước 4 — Follow-up cá nhân sau meeting.** Tôi nói riêng với Data Engineer: *"Em nêu đúng direction — đúng là data đổi, anh chỉ muốn verify trước khi tốn compute. Empirical test của em lần sau nên là bước đầu tiên."* Và với ML Engineer tương tự. Không ai bị public hạ thấp.

**Bước 5 — Đóng conflict vào process.** Từ đó, disagreement về hành động ML được chuẩn hóa: mỗi side viết 1 câu testable prediction + kill criterion vào ADR → quyết định dựa trên evidence, không dựa trên thâm niên hay tiếng nói lớn.

### Result

- Quyết định đúng (không retrain thừa), F1 vẫn 0.92, tiết kiệm 6 giờ compute + review.
- **Không ai rời meeting cảm thấy thua**: cả hai quan điểm được ghi nhận và đi vào runbook.
- Process "testable disagreement + ADR" được team adopt — 2 tháng sau, một conflict tương tự được giải quyết trong 15 phút thay vì 2 cuộc họp.

**Bài học**: Conflict resolution trong kỹ thuật không phải ai thắng — mà là **chuyển bất đồng thành câu hỏi empirical có thể trả lời**. Tách người khỏi vấn đề, ghi lại quan điểm trung lập, rồi để dữ liệu quyết định.

### Câu hỏi đào sâu

- Nếu stakeholder ép quyết định trước khi có empirical test (không đủ 1 ngày) — bạn chọn phương án nào, và giải thích ra sao?
- Khi một senior trong team không đồng ý với process mới — bạn làm thế nào để họ adopt chứ không phải chống đối?

---

## Câu chuyện 10 — Ethical dilemma: phát hiện bias trong model screening

**Chủ đề:** Ethical dilemma
**Tham chiếu AIBook:** `ai_engineer_interview/08_scenario_behavioral.md` (Câu hỏi 5), Bài 28.5 (AI Safety & Alignment: Red teaming, Guardrails), Bài 24.5 (Security Regression Test Suite), Bài 22.4 (Evaluation Report)

### Situation

Hệ thống sàng lọc CV dùng điểm từ resume, sắp release vào tuần sau. Tôi audit model và phát hiện: **nhóm nữ có recall thấp hơn 23 điểm %** so với nam ở cùng threshold. Product Manager nói: *"Bias này chưa từng bị khiếu nại, đừng chặn release"* — marketing đã gửi email "tính năng AI mới nhất" cho 4000 khách hàng. Tôi phát hiện ra vấn đề 3 ngày trước release.

### Task

Tôi cần: (1) đánh giá bằng chứng bias một cách rigorous, (2) ngăn hại xảy ra cho applicant mà không vi phạm process company, (3) không để mình trở thành "kẻ cản trở tiến độ" hay im lặng cho qua, (4) giữ được career và credibility dài hạn.

### Action

**Bước 1 — Xác minh bias, không vội kết luận.** Tôi kiểm tra: `recall_gap = TPR_nam - TPR_nữ = 0.23` — nhưng cần: (a) statistical significance (n nhóm nữ có đủ lớn?), (b) confounders (seniority, ngành nghề, years of experience có khác không?), (c) có phải do applicant pool khác biệt chứ không phải model bias? Kết quả: sau khi kiểm confounders, gap còn **0.18** — vẫn significant, vẫn là model bias thật.

**Bước 2 — Đánh giá tác động bằng business language.** Số lượng applicant nữ/năm × tỷ lệ recall gap = bao nhiêu ứng viên xứng đáng bị loại oan. Tôi tính ra ~340 ứng viên/năm bị ảnh hưởng — con số này nói bằng chứng, không phải cảm tính.

**Bước 3 — Truyền đạt bằng memo 1 trang, không bằng meeting căng thẳng.** Tôi gửi PM + tech lead + HR joint memo:
- **Facts**: recall gap 0.18 sau confounder adjustment, statistical significance, số ứng viên bị ảnh hưởng.
- **Risk**: potential violation luật anti-discrimination tùy jurisdiction; reputational risk khi bị audit.
- **Options** (3 lựa chọn, không phải 1):
  - (a) Hold release, sửa bias trước (timeline +3 tuần);
  - (b) Release nhưng pilot nội bộ, tắt recommendation tự động;
  - (c) Release kèm human-in-the-loop bắt buộc cho mọi reject.

**Bước 4 — Không tự quyết một mình, nhưng cũng không im lặng.** Tôi escalate có structured path: tech lead → head of ML → (nếu cần) legal/ethics. Tôi ghi mọi bằng chứng vào email (decision log) — bảo vệ cả tôi lẫn công ty. Tôi **không tự ý gỡ model** (sai quy trình, có thể vi phạm SLA), nhưng tôi **không ký vào release approval** khi chưa có mitigation.

**Bước 5 — Đề xuất giải pháp kỹ thuật.** Trong lúc chờ quyết định: (a) threshold analysis theo nhóm — nhưng tôi cảnh báo group threshold có thể vi phạm pháp luật ở một số nơi, luôn hỏi legal; (b) reweighing training data; (c) thêm fairness metric (equal opportunity, equalized odds) vào evaluation suite như regression test (Bài 24.5) — để bias không quay lại im lặng.

### Result

- Stakeholder chọn **option (b) + (c)**: pilot nội bộ + human-in-the-loop, release delayed 1 tuần thay vì 3.
- Fairness metrics được thêm vào evaluation suite — model mới reduce recall gap từ 0.18 xuống 0.06 (còn gap, nhưng có monitoring).
- HR + legal chủ động tham gia review từ đầu — lần sau, fairness check trở thành **pre-release checklist**, không phải discovery cá nhân.
- Tôi giữ được credibility: stakeholder sau đó chủ động hỏi tôi về risk trước khi quyết định.

**Bài học**: Ethical dilemma không có phương án hoàn hảo — có **phương án ít hại nhất, có bằng chứng, có documentation**. Nguyên tắc của tôi: *verify → quantify risk → propose options với mitigation → escalate có structured path → không bao giờ im lặng, không bao giờ tự quyết vượt quyền*. Fairness không phải "nice to have" — nó là regression test như mọi test khác.

### Câu hỏi đào sâu

- Nếu bias do historical data và không thể sửa nhanh — chiến lược nào khả thi trong khi vẫn deploy?
- Làm sao chọn fairness criterion khi các fairness notion mâu thuẫn nhau (impossibility theorem)?

---

## Bảng tổng hợp — mapping chủ đề → lesson AIBook

| # | Chủ đề | Lesson / tài liệu AIBook liên quan |
|---|--------|-------------------------------------|
| 1 | Debugging production model | `ai_engineer_interview/10_model_debugging.md`, Bài 22.4, 22.6, 20.6 |
| 2 | Optimizing inference latency | Bài 26.1, 26.2, 26.3, 26.6, 28.1, 21.4 |
| 3 | Handling data drift | Bài 22.5, 22.2, 22.6, `capstone_plans/toxic_spam_detector_with_drift_monitor.md` |
| 4 | Collaborating with stakeholders | `ai_engineer_interview/08_scenario_behavioral.md`, Bài 22.3, 22.4 |
| 5 | Making technical trade-offs | Bài 22.3, 26.3, 27.4, 20.5, `capstone_plans/toxic_spam_detector_with_drift_monitor.md` |
| 6 | Leading a project | `capstone_plans/offline_rag_assistant.md`, Bài 22.1, 23.1, 23.2, 23.5 |
| 7 | Handling failure | Bài 21.5, 21.6, 21.7, 22.6 |
| 8 | Mentoring | Bài 22.4, 23.5, 23.7, `TEACHING_PROTOCOL.md` |
| 9 | Conflict resolution | Bài 22.3, 22.5, 23.6, 22.2 |
| 10 | Ethical dilemma | `ai_engineer_interview/08_scenario_behavioral.md`, Bài 28.5, 24.5, 22.4 |

## Checklist trước phỏng vấn behavioral

- [ ] Mỗi câu chuyện tôi nhớ được **3 con số cụ thể** (trước/sau, %, thời gian).
- [ ] Phần **Action** chiếm ~50–60% thời lượng kể, không phải Situation.
- [ ] Tôi có **bài học rõ ràng** cho mỗi câu, nói được bằng một câu.
- [ ] Tôi đã **personalize** số liệu cho khớp kinh nghiệm thật — không thuộc lòng số của AIBook.
- [ ] Tôi chuẩn bị được **1 câu follow-up** cho mỗi câu chuyện.
- [ ] Với câu ethical/conflict: tôi có **structured escalation path** (không "tự quyết" cũng không "im lặng").
