# 08 - Câu hỏi phỏng vấn AI Engineer: Tình huống & Behavioral

Trong phỏng vấn AI Engineer năm 2026, phần kỹ thuật chỉ chiếm một nửa bài; nửa còn lại là cách bạn xử lý tình huống mơ hồ, mâu thuẫn lợi ích và áp lực thực tế trong production. Nhà phỏng vấn muốn đo khả năng debug có hệ thống, phán đoán đạo đức (ethics), tinh thần sở hữu (ownership) và cách bạn giao tiếp với stakeholder — vì model sống trong sản phẩm, không sống trong notebook.

## Câu hỏi 1 - Debug model accuracy sụt giảm đột ngột (đánh giá độ khó: 2 sao)

**Câu hỏi:** Model AUC của bạn giảm từ 0.91 xuống 0.84 trong 2 tuần sau khi deploy. Bạn là người trực tiếp on-call — kế hoạch debug của bạn là gì?

**Tình huống:** Model chấm điểm tín dụng chạy production, 2 tuần trước AUC = 0.91 trên tập holdout. Tuần đầu deploy ổn, tuần thứ hai dashboard báo AUC = 0.84 và số khoản vay bị từ chối tăng 12%. Log cho thấy 15% giá trị feature bị null thay vì 2% như bình thường. PM hỏi bạn "fix trong hôm nay được không?".

**Điểm nhà phỏng vấn mong đợi:**
- Tách bạch "model yếu đi" vs "data đổi" vs "label đổi" trước khi chạm vào model
- Kiểm tra data pipeline trước: null rate, schema drift, distribution shift (PSI/KS)
- Xem lại có deploy/feature code nào thay đổi gần đây không (git log, config diff)
- Đánh giá lại trên dữ liệu time-based split thay vì random split để bắt drift
- Có kế hoạch mitigation ngắn hạn (rollback/feature flag) và dài hạn (monitoring, retrain)

**Gợi ý trả lời:**
- Bước 1 — Phân loại sự cố: `training-serving skew` hay `concept drift` hay `label lag`?
- Bước 2 — Data health: so sánh distribution feature tuần 1 vs tuần 2, tỷ lệ null 15% vs 2% → có thể upstream service lỗi
- Bước 3 — Thay đổi gần đây: `git log`, schema version, feature store config, dependency version
- Bước 4 — Slice analysis: AUC theo segment (nhóm khách hàng nào sụt nặng nhất?)
- Bước 5 — Hành động: rollback model cũ nếu damage lớn, bật cảnh báo `null_rate > 5%`, thêm data quality check khi ingest
- Công thức theo dõi drift: `PSI = Σ (p_i - q_i) · ln(p_i / q_i)`, PSI > 0.2 coi là shift đáng kể

**Câu hỏi follow-up:**
- Nếu chỉ có 15% null nhưng AUC chỉ giảm 0.07 — bạn giải thích thế nào về mức độ sai lệch đó, và có cần retrain ngay không?
- Làm sao phân biệt được concept drift (mô hình cũ không còn đúng) với data quality bug (dữ liệu vào bị hỏng)?

**Dấu hiệu đỏ:**
- "Em sẽ tune lại hyperparameter / train lại model ngay" — bỏ qua kiểm tra data, tốn thời gian nhất mà ít khả năng đúng nhất
- "Em rollback model cũ là xong" — không điều tra root cause, sự cố sẽ lặp lại

## Câu hỏi 2 - Metric cải thiện nhưng business KPI xấu đi - Goodhart (đánh giá độ khó: 3 sao)

**Câu hỏi:** Accuracy của model chatbot hỗ trợ khách hàng tăng từ 82% lên 91%, nhưng số ticket bị escalat lên nhân viên tăng 18% và CSAT giảm. Bạn giải thích và xử lý ra sao?

**Tình huống:** Đội của bạn tối ưu intent-classification bằng cách gán nhãn "other" cho các câu hỏi mơ hồ — nhiều câu hỏi trước đây bị trả lời sai nay được đẩy sang lớp "other", nên accuracy tăng. Nhưng pipeline chuyển "other" sang agent trả lời, khiến nhân viên nhận thêm việc, khách hàng chờ lâu hơn và CSAT từ 4.3 xuống 3.9/5 trong một tháng.

**Điểm nhà phỏng vấn mong đợi:**
- Nhận ra Goodhart's Law: khi một measure trở thành mục tiêu, nó ngừng là measure tốt
- Trace metric proxy → hành vi thực tế của hệ thống → KPI kinh doanh
- Đề xuất thay metric bằng thứ sát với giá trị thật (resolution rate, CSAT, time-to-answer)
- Phân tích confusion matrix theo hướng "cost-sensitive": false positive "other" có giá bao nhiêu?
- Phải chịu trách nhiệm ownership: không đổ lỗi cho "metric sai" mà chủ động sửa incentive

**Gợi ý trả lời:**
- Nguyên lý Goodhart: tối ưu proxy ≠ tối ưu mục tiêu cuối
- Chẩn đoán: xem confusion matrix — lớp "other" phình to, precision của "other" giảm
- Định lượng: 1 ticket escalat ≈ 8 phút agent → 18% escalat ≈ bao nhiêu giờ/tháng (lấy số liệu thật từ team ops)
- Thay đổi objective: tối ưu `Expected cost = C_FP·FP + C_FN·FN + C_escalate·E` thay vì accuracy thuần
- Thêm guardrail metric: accuracy phải tăng NHƯNG escalat-rate không được tăng quá 2 điểm %
- A/B test lại với objective mới, không tin vào offline metric một mình

**Câu hỏi follow-up:**
- PM nói "KPI của team em là accuracy, em cứ tối ưu accuracy là được" — bạn phản hồi thế nào?
- Làm sao chọn được threshold cho lớp "other" để cân bằng escalat và accuracy? (gợi ý: chọn threshold tối ưu hóa expected utility, vẽ precision-recall theo ngưỡng)

**Dấu hiệu đỏ:**
- "Metric của em không sai, business team dùng sai" — chối trách nhiệm, không thấy mình là một phần của hệ thống incentive
- Nói chung chung "cần cân bằng các metric" mà không chỉ ra được metric nào thay thế, ngưỡng nào

## Câu hỏi 3 - Labeler disagreement và noisy labels (đánh giá độ khó: 2 sao)

**Câu hỏi:** 3 labeler annotation cùng 1000 mẫu dữ liệu review, chỉ 64% cả ba đồng ý hoàn toàn. Bạn xử lý xung đột nhãn thế nào trước khi train?

**Tình huống:** Bạn đang build mô hình phân loại toxicity cho nội dung tiếng Việt. Ba cộng tác viên được hướng dẫn qua 15 phút, sau đó annotate 1000 mẫu. Khi audit, thấy agreement giữa cặp labeler dao động 61%-70%, và riêng các câu mỉa mai (sarcasm) gần như random (kappa ≈ 0.2). Bạn cần quyết định: dùng nhãn nào, có cần guideline mới, và bao nhiêu % dữ liệu là "noise chấp nhận được".

**Điểm nhà phỏng vấn mong đợi:**
- Đo inter-annotator agreement bằng Cohen's/Fleiss' kappa chứ không chỉ % đồng ý
- Phân loại nguồn xung đột: guideline mơ hồ vs mẫu khó thật sự vs labeler thiếu năng lực
- Kỹ thuật xử lý: majority vote, soft labels (tần suất bầu), hoặc mô hình học từ noisy labels
- Không vội train khi guideline còn mơ hồ — sửa pipeline annotation trước
- Báo cáo độ tin cậy nhãn khi trình bày kết quả (confidence interval trên metric)

**Gợi ý trả lời:**
- Đo agreement: `Cohen's kappa κ = (p_o - p_e) / (1 - p_e)`; κ < 0.4 = agreement kém, 0.4-0.6 = trung bình
- Fleiss' kappa cho ≥ 3 annotator; Krippendorff's alpha xử lý được cả missing label
- Phân tích xung đột theo category: mỉa mai, slang, mixed-language → guideline riêng cho từng loại
- Xử lý: (a) majority vote cho label chắc chắn; (b) soft label `p(y|x) = số phiếu / 3` để train với KL-divergence; (c) samples disagree cao → expert adjudication
- Noise-aware: co-labeling/Confident Learning để ước lượng noise transition matrix
- Ước lượng sức mạnh tín hiệu: với 64% triple-agreement, noise ~10-20% vẫn train được nếu model đủ mạnh, nhưng nên thêm `label smoothing` hoặc early stopping

**Câu hỏi follow-up:**
- Nếu 64% đồng ý nhưng 2/3 số mâu thuẫn nằm ở một nhóm annotator duy nhất — bạn làm gì?
- Soft label khác hard label ở đâu về mặt gradient khi train cross-entropy?

**Dấu hiệu đỏ:**
- "Cứ majority vote là xong" — không đo kappa, không biết agreement có phải do trùng hợp ngẫu nhiên không
- Labeler nào trả lời nhanh nhất thì lấy nhãn của người đó — sai hoàn toàn về methodology

## Câu hỏi 4 - Stakeholder yêu cầu "làm đẹp" số liệu (đánh giá độ khó: 3 sao)

**Câu hỏi:** Giám đốc sản phẩm yêu cầu bạn ghi trong báo cáo rằng model đạt 94% accuracy, trong khi số thật trên test set là 87%, và nói "chỉ cần đổi cách tính là tới 94%". Bạn xử lý tình huống này thế nào?

**Tình huống:** Demo với khách hàng lớn vào thứ Sáu. Test set chính thức cho accuracy 87%, nhưng nếu loại 120 mẫu "borderline" khỏi evaluation thì lên 94%. Sếp nói: "Những mẫu đó không phải lỗi model, loại ra là hợp lý, và khách hàng không cần biết". Bạn là người viết báo cáo.

**Điểm nhà phỏng vấn mong đợi:**
- Từ chối rõ ràng nhưng chuyên nghiệp: không ghi số không đúng cách tính vào tài liệu chính thức
- Phân biệt "loại có lý do kỹ thuật minh bạch" với "loại để số đẹp" — latter là research misconduct
- Đề xuất phương án thay thế: report cả hai, giải thích exclusion criteria trước khi nhìn kết quả
- Nêu rủi ro: khi khách hàng audit hoặc model gặp vấn đề, credibility của cả team sụp đổ
- Vượt lên cá nhân: tạo escalation path (tech lead, ethics) thay vì một mình chống lại

**Gợi ý trả lời:**
- Nguyên tắc: evaluation protocol phải cố định TRƯỚC khi nhìn kết quả (pre-registered metric), không phải ngược lại
- Nếu 120 mẫu bị loại thật sự là outlier (e.g. corrupted data) → phải chứng minh bằng tiêu chí objective, áp dụng nhất quán cho mọi experiment, và ghi rõ trong báo cáo
- Cấu trúc phản hồi: (1) hiểu áp lực, (2) trình bày rủi ro bằng ngôn ngữ kinh doanh, (3) đề xuất phương án win-win
- Phương án win-win: slide kỹ thuật ghi 87% ± CI, slide tổng kết ghi "87% overall, 94% excluding corrupted samples (n=120, criteria: ...)" — minh bạch nhưng vẫn có câu chuyện tích cực
- Nếu bị ép cứng: escalate bằng văn bản (email ghi lại), không bao giờ ký tên vào số liệu sai

**Câu hỏi follow-up:**
- Nếu sếp nói "đây là quyết định của tôi, em cứ làm" — email escalation của bạn viết thế nào?
- Trong tình huống model bias đang deploy, bạn báo cáo rủi ro thế nào để không bị coi là "cản trở tiến độ"?

**Dấu hiệu đỏ:**
- Đồng ý ngay "dạ em sửa số" — red flag đạo đức, nhà phỏng vấn ghi nhận là deal-breaker
- Cãi sếp ngay trong meeting bằng giọng moralizing, không có phương án thay thế — đúng nhưng không hiệu quả

## Câu hỏi 5 - Ethical dilemma: model bias đang được deploy (đánh giá độ khó: 3 sao)

**Câu hỏi:** Bạn phát hiện mô hình tuyển dụng của công ty có bias giới tính (nhóm nữ có recall thấp hơn 23 điểm % so với nam ở cùng threshold), nhưng sprint release đã được marketing công bố. Bạn làm gì?

**Tình huống:** Hệ thống sàng lọc CV dùng điểm từ resume. Bạn audit và phát hiện nhóm nữ có recall thấp hơn 23 điểm % ở cùng threshold. Product manager nói "bias này chưa từng bị khiếu nại, đừng chặn release". Marketing đã gửi email "tính năng AI mới nhất" cho 4000 khách hàng. Bạn là ML engineer phát hiện ra vấn đề 3 ngày trước release.

**Điểm nhà phỏng vấn mong đợi:**
- Nhận diện mức độ nghiêm trọng: bias tuyển dụng có thể vi phạm luật lao động tùy jurisdiction
- Đánh giá bằng chứng: kiểm tra statistical significance, confounding (có phải do difference trong applicant pool không?)
- Phân rã hành động theo mức độ: chặn release, giới hạn scope, hoặc deploy kèm mitigation
- Chủ động giao tiếp: tech lead + legal + HR, không giữ im lặng, không tự quyết một mình
- Cải thiện về mặt kỹ thuật: reweighing, threshold theo nhóm (có giới hạn pháp lý), fairness metric

**Gợi ý trả lời:**
- Bước 1 — Xác minh: `recall_gap = TPR_nam - TPR_nữ = 0.23`, kiểm tra CI (n có đủ lớn?), kiểm tra confounder (seniority, ngành nghề)
- Bước 2 — Đánh giá tác động: nhóm nào bị ảnh hưởng, số lượng applicant/năm, jurisdiction có luật anti-discrimination không
- Bước 3 — Truyền đạt bằng dữ liệu, không bằng cảm tính: gửi memo 1 trang cho PM + lead, nêu risk + options
- Options: (a) hold release, sửa bias trước; (b) release nhưng chỉ pilot nội bộ, tắt recommendation tự động; (c) release kèm human-in-the-loop bắt buộc
- Fairness metric tham chiếu: equal opportunity (`TPR` bằng nhau giữa nhóm), equalized odds (TPR + FPR bằng nhau)
- Lưu ý cân bằng kỹ thuật: `group threshold` có thể vi phạm luật ở một số nơi — luôn hỏi legal
- Ghi chép lại toàn bộ: email, decision log — bảo vệ cả bạn lẫn công ty

**Câu hỏi follow-up:**
- Nếu audit cho thấy bias do dữ liệu lịch sử (historical bias) và không thể sửa nhanh — chiến lược nào khả thi?
- Làm sao chọn fairness criterion khi các fairness notion mâu thuẫn với nhau (impossibility theorem)?

**Dấu hiệu đỏ:**
- "Em không quan tâm, đó là việc của legal" — thiếu ownership, thiếu đạo đức nghề nghiệp
- Tự ý gỡ model khỏi production mà không báo ai — đúng tinh thần nhưng sai quy trình, có thể vi phạm SLA

## Câu hỏi 6 - Bỏ lỡ deadline: tradeoff giữa chất lượng và tiến độ (đánh giá độ khó: 1 sao)

**Câu hỏi:** Bạn cam kết deliver model RAG cho internal search vào thứ Sáu, nhưng hiện mới có 60% dữ liệu được ingest và retrieval accuracy mới đạt 0.62 (mục tiêu 0.80). Bạn báo cáo và xử lý thế nào?

**Tình huống:** Sprint 3 tuần, thứ Sáu tuần này là demo với giám đốc công nghệ. Hiện tại: 400k/700k tài liệu đã ingest, pipeline indexing còn lỗi retry, và retrieval hit@5 = 0.62 so với target 0.80. Ba ngày còn lại, bạn ước tính cần thêm 5 ngày để đạt target. Team có 2 người, và có một sprint khác bắt đầu tuần sau.

**Điểm nhà phỏng vấn mong đợi:**
- Báo cáo sớm bằng data, không đợi tới thứ Sáu rồi mới nói "không kịp"
- Phân tích nguyên nhân: ước lượng ban đầu sai hay scope phình (scope creep)?
- Đề xuất options cụ thể với rủi ro từng lựa chọn, để leadership quyết
- Tái cam kết với mốc có thể đạt được (phần nào demo được, phần nào cần thêm thời gian)
- Sở hữu lỗi ước lượng: không đổ cho "dữ liệu khó hơn dự kiến" mà không tự nhìn lại planning

**Gợi ý trả lời:**
- Báo cáo ngay khi phát hiện (early escalation), kèm 3 options:
  - Option A: Demo với 0.62, nói rõ gap và roadmap → rủi ro: CTO thất vọng
  - Option B: Giảm scope (chỉ search docs loại X, target hit@5 = 0.70) → có thể đạt trong 3 ngày
  - C: Hoãn 1 tuần, giữ target 0.80 → xung đột sprint sau
- Định lượng: `time_remaining = 3 days`, `gap = 0.18`, velocity thực tế từ 2 sprint gần nhất → ước lượng trung thực
- Kỹ thuật tăng hit@5 nhanh (không cần retrain): reranking với cross-encoder, filter metadata, chunk size tuning, hybrid BM25 + vector
- Ghi nhận nguyên nhân planning: ví dụ đã không spike thử pipeline indexing trước khi cam kết → cải thiện bằng "definition of ready" cho sprint

**Câu hỏi follow-up:**
- Nếu sếp chọn Option A nhưng khách hàng hỏi "sao accuracy thấp thế" — bạn trả lời ra sao?
- Ở retrospective, bạn rút ra bài học gì để lần sau ước lượng đúng hơn?

**Dấu hiệu đỏ:**
- Im lặng đến thứ Sáu rồi đổ lỗi cho dữ liệu — mất niềm tin vĩnh viễn
- Nói "không được đâu, em không làm kịp" mà không đưa ra phương án nào — không thể giúp leadership quyết định

## Câu hỏi 7 - STAR: xung đột kỹ thuật với đồng nghiệp (đánh giá độ khó: 1 sao)

**Câu hỏi:** Kể một tình huống bạn bất đồng kỹ thuật với đồng nghiệp và kết quả thế nào. (Câu hỏi STAR behavioral kinh điển)

**Tình huống:** Bạn muốn chuyển sang mô hình bi-encoder + ANN cho retrieval vì latency 320ms đang vượt SLO 200ms. Đồng nghiệp senior muốn giữ BM25 vì "đơn giản, debug được". Hai người tranh luận 2 tuần, sprint bị đình trệ, tech lead yêu cầu cả hai trình bày proposal trong 1 buổi.

**Điểm nhà phỏng vấn mong đợi:**
- Cấu trúc STAR rõ ràng: Situation, Task, Action, Result — có số liệu cụ thể
- Cho thấy bạn tranh luận bằng data và experiment, không bằng authority hay cảm tính
- Công nhận điểm mạnh của quan điểm đối lập (đồng nghiệp đúng ở đâu)
- Result có lesson learned vận dụng được, không phải "cuối cùng em đúng"

**Gợi ý trả lời:**
- S: latency 320ms > SLO 200ms, BM25 giữ precision nhưng không cải thiện được sau tuning
- T: đưa retrieval về SLO trong 1 sprint, không làm gián đoạn ranking hiện có
- A: (1) thiết kế benchmark dataset 500 query có nhãn, (2) chạy head-to-head BM25 vs bi-encoder vs hybrid, (3) trình bày bằng số: P@5, latency p95, chi phí infra
- Result: hybrid (BM25 + rerank) đạt p95 = 140ms, P@5 = 0.78 vs BM25 0.71 — cả hai giữ được điểm mạnh
- Lesson: đồng nghiệp đúng ở chỗ "đơn giản debug được" — nên giữ BM25 làm fallback khi ANN service lỗi
- Ngôn ngữ STAR gọn: mỗi phần 3-5 câu, nhấn vào hành động CỦA BẠN (không phải team chung chung)

**Câu hỏi follow-up:**
- Nếu experiment cho thấy bạn SAI hoàn toàn — bạn kể câu chuyện đó thế nào trong phỏng vấn?
- Bạn làm sao để tranh luận không trở thành xung đột cá nhân?

**Dấu hiệu đỏ:**
- Kể dài dòng mà không có số liệu, không có vai trò rõ ràng của mình ("chúng em quyết định...")
- Nói xấu đồng nghiệp cũ ("anh kia bảo thủ lắm") — red flag về teamwork

## Câu hỏi 8 - STAR: sở hữu sự cố production (đánh giá độ khó: 2 sao)

**Câu hỏi:** Kể một lần bạn sở hữu một sự cố hoặc sai sót nghiêm trọng. Bạn đã làm gì từ lúc phát hiện đến khi khắc phục?

**Tình huống:** Đêm thứ Bảy, alert báo model recommendation trả về giá sai cho 4% đơn hàng (feature "discount_rate" bị tính sai do join sai với bảng khuyến mãi mới). Bạn là on-call. Trong 90 phút đầu, bạn đã rollback thay vì debug root cause, và bị leader hỏi vì sao không phân tích kỹ hơn trước khi rollback.

**Điểm nhà phỏng vấn mong đợi:**
- Thể hiện ownership: "tôi" chứ không phải "team" hay "hệ thống tự nhiên"
- Cân bằng giữa mitigation nhanh và root-cause analysis — biết lúc nào việc nào trước
- Trình bày incident theo timeline rõ ràng, có metric (số đơn ảnh hưởng, thời gian MTTR)
- Không đổ lỗi cho cá nhân khác, tập trung vào hệ thống
- Nêu được improvement cụ thể đã sinh ra từ sự cố (postmortem → hành động có owner)

**Gợi ý trả lời:**
- Timeline STAR: 22:00 alert → 22:05 xác nhận 4% đơn giá sai → 22:15 rollback model version → 22:40 giá trở lại đúng → 23:00 root cause: join key thiếu `promotion_id`
- Định lượng: affected_orders = 4% × ~12k đơn/đêm ≈ 480 đơn, MTTR = 40 phút
- Quyết định tradeoff: rollback trước vì rủi ro tiền tệ cao (customer harm), debug sau — giải thích được WHY
- Postmortem: thêm data contract test cho join, alert theo `feature null rate`, shadow deploy cho feature changes
- Điểm leader nhắc: có thể vừa rollback vừa thu thập evidence (log snapshot trước khi thay đổi) — bạn học được gì
- Tone: accountable nhưng không tự đổ — "đây là lỗi của tôi trong review, và đây là hệ thống đã thiếu guardrail"

**Câu hỏi follow-up:**
- Bạn viết postmortem không blame thế nào khi rõ ràng có người review sai?
- Nếu sự cố xảy ra lần nữa với cùng root cause — hệ thống monitoring nào bạn đã thêm mà đáng lẽ phải chặn từ đầu?

**Dấu hiệu đỏ:**
- "Em không làm gì sai cả, hệ thống phức tạp mà" — không có ownership
- Kể toàn bộ timeline nhưng không rút ra được improvement nào — mất điểm nặng

## Câu hỏi 9 - Data privacy khi dùng dữ liệu khách hàng train model (đánh giá độ khó: 1 sao)

**Câu hỏi:** Bạn cần dữ liệu conversation thật để fine-tune model hỗ trợ, nhưng team legal nói dữ liệu chứa PII. Bạn thiết kế pipeline xử lý thế nào?

**Tình huống:** Bộ phận CS muốn cải thiện model trả lời bằng 200k conversation quý trước. Legal yêu cầu: không lưu PII, không train trên dữ liệu người dùng đã từ chối, logs phải xoá sau 30 ngày. Bạn có 2 tuần để đề xuất kiến trúc được legal duyệt, và chi phí annotator bên ngoài đang đắt ($0.08/nhãn).

**Điểm nhà phỏng vấn mong đợi:**
- Đề xuất pipeline redaction có thể kiểm chứng (PII detection + masking + audit)
- Phân biệt anonymization vs pseudonymization, và tại sao pseudonymization chưa đủ
- Xử lý opt-out của người dùng, data retention policy ngay từ design
- Cân nhắc kỹ thuật thay thế: synthetic data, differential privacy, federated learning — và tradeoff của từng loại
- Làm việc với legal/privacy officer như partner, không phải rào cản

**Gợi ý trả lời:**
- Pipeline: raw → PII detector (regex + NER model, e.g. email/phone/name) → mask/replace → human spot-check (sample 1-5%) → training set
- Đo hiệu quả redaction: `precision/recall của PII detector` phải cao (recall > 99% cho email/phone), dùng canary strings để test
- Quyền người dùng: danh sách opt-out → filter trước khi ingest, không phải sau khi train
- Techniques thay thế: (a) synthetic conversation từ template + LLM với PII-free seed; (b) DP-SGD với epsilon budget; (c) chỉ train trên data đã consent
- Privacy-utility tradeoff: DP giảm accuracy khoảng vài điểm % tùy epsilon — trình bày bằng số nếu có benchmark nội bộ
- Audit trail: version dataset, retention job, access control — cho legal thấy được

**Câu hỏi follow-up:**
- Nếu PII detector chỉ bắt được 92% email (do viết kiểu "a.tung at gmail") — bạn làm sao nâng recall?
- Different privacy budgets: `epsilon = 1` vs `epsilon = 10` ảnh hưởng thế nào tới model và rủi ro?

**Dấu hiệu đỏ:**
- "Em xóa tên là được" — pseudonymization không đủ, còn linkable với dữ liệu khác
- Bỏ qua opt-out list vì "mất data để train" — vi phạm niềm tin người dùng và có thể vi phạm pháp luật

## Câu hỏi 10 - Chọn metric và sample size cho A/B test (đánh giá độ khó: 1 sao)

**Câu hỏi:** Bạn muốn A/B test mô hình mới cho feed recommendation. Metric chính là gì, và bạn cần bao nhiêu sample để phát hiện cải thiện 2% với significance 95%?

**Tình huống:** Model mới cải thiện offline NDCG@10 từ 0.41 lên 0.43 (5% relative). Bạn muốn test online với 10% traffic. Baseline CTR = 4.5%, team marketing muốn kết quả trong 1 tuần (traffic ~50k user/ngày). Bạn cần quyết định: metric nào, duration nào, và có bao nhiêu power?

**Điểm nhà phỏng vấn mong đợi:**
- Chọn primary metric gắn với giá trị thật (session CTR, time spent, retention) thay vì proxy offline
- Biết cách ước lượng sample size cho binary metric (CTR)
- Phân biệt MDE, statistical power, và thực tế vận hành (novelty effect, peeking)
- Guardrail metrics: latency, churn, revenue — không chỉ metric chính
- Quyết định dựa trên power analysis, không phải "chạy 1 tuần cho đủ"

**Gợi ý trả lời:**
- Sample size cho 2 proportions (approximate, two-sided α=0.05, power=80%):
  `n ≈ (Z_{1-α/2} + Z_{1-β})² · (p₁(1-p₁) + p₂(1-p₂)) / (p₁ - p₂)²`
  Với p₁ = 0.045, p₂ = 0.0459 (+2% relative): `n ≈ 7.85 · (0.045·0.955 + 0.0459·0.954) / (0.0009)² ≈ 0.681 / 8.1e-7 ≈ 841,000` user/nhóm (số thực tế cần chạy power calculation chính xác; cùng thứ tự 840k-841k với Z = 1.96 + 0.84)
- Ý nghĩa: 1 tuần × 50k user/ngày × 10% traffic = 35k user tổng cho test, chia 2 arm → ≈ 17.5k/group → KHÔNG đủ power cho +2% CTR (yêu cầu ≈ 841k/group) — phải tăng traffic %, kéo dài, hoặc chấp nhận MDE lớn hơn
- Metric: primary = CTR hoặc session-length; guardrail = p95 latency, unsubscribe rate
- Tránh peeking: quyết định trước duration hoặc dùng sequential testing (e.g. mSPRT) — kiểm tra liên tục làm α phình ra
- Phân tích segment trước, nhưng correction cho multiple comparisons

**Câu hỏi follow-up:**
- Nếu kết quả có ý nghĩa thống kê nhưng doanh thu giảm 1% — bạn quyết định roll-out hay không?
- Novelty effect làm week-1 CTR cao nhưng week-3 về baseline — bạn thiết kế test thế nào để bắt điều này?

**Dấu hiệu đỏ:**
- "Chạy 1 tuần rồi xem p-value < 0.05 là ship" — peeking, MDE không được tính, không có power
- Chọn offline metric làm primary vì "dễ đo" — không phản ánh hành vi người dùng thật

## Câu hỏi 11 - Xử lý yêu cầu cắt giảm chi phí inference (đánh giá độ khó: 2 sao)

**Câu hỏi:** CFO yêu cầu giảm 40% chi phí inference trong quý tới mà không giảm chất lượng dịch vụ. Bạn tiếp cận thế nào?

**Tình huống:** Service chatbot xử lý 2M request/ngày, chi phí GPU inference = $18k/tháng (batch GPU, model 7B). SLA: p95 latency < 800ms, quality (human eval) = 4.1/5. CFO gửi email "từ quý sau, cắt 40%". Bạn có 6 tuần và cần giữ SLA.

**Điểm nhà phỏng vấn mong đợi:**
- Đánh giá levers theo cost-per-token và cost-per-request, không phải cắt một cách mù quáng
- Phân loại request theo độ khó (cascade routing) — câu hỏi đơn giản không cần model lớn
- Các kỹ thuật: quantization, batching, caching, distillation, KV-cache optimization, Spot instances
- Đặt lại SLA/quality với stakeholder nếu tradeoff là bắt buộc — bằng số liệu
- Đo trước khi cắt: cost breakdown từng thành phần

**Gợi ý trả lời:**
- Cost breakdown: GPU hours × price, % thời gian idle, tokens/request trung bình
- Cascade: 60% request đơn giản → model nhỏ/rule-based (giảm ~60% cost của nhóm đó), 40% khó → model lớn
- Quantization: FP16 → INT8/INT4 (e.g. AWQ, GPTQ) — giảm memory ~2-4×, quality loss thường 0-2 điểm % (phải đo lại)
- Prompt caching + semantic cache: hit rate ~20-30% cho FAQ-type → giảm calls tương ứng
- Batching & continuous batching: tăng GPU utilization từ ~40% lên 80%+ → giảm cost/request gần gấp đôi
- Distillation: train smaller model trên outputs của model lớn, giữ quality ở use-case hẹp
- Ước lượng trung thực: cascade (30%) + quantization (15%) + caching (10%) ≈ 40-50% — trình bày plan từng lever với số liệu pilot
- Nếu không đủ: đàm phán "30% trong quý này, 40% sang quý sau" kèm bằng chứng pilot

**Câu hỏi follow-up:**
- Quantization làm mất 3 điểm % accuracy ở nhóm câu hỏi y tế — bạn chấp nhận hay từ chối, và trình bày thế nào cho CFO?
- Làm sao đo "quality" khi cắt cost, khi mà human eval tốn tiền?

**Dấu hiệu đỏ:**
- "Em đổi sang model nhỏ hơn là xong" — không đo quality, có thể phá SLA và trải nghiệm
- Cắt GPU count trước mà không xem utilization — latency p95 vọt lên 2s, mất khách hàng

## Câu hỏi 12 - Thiết kế quy trình khi model có thể gây hại (đánh giá độ khó: 2 sao)

**Câu hỏi:** Bạn được giao ra mắt tính năng "AI chẩn đoán sơ bộ từ ảnh da liễu" cho app sức khoẻ. Bạn thiết kế quy trình kiểm soát rủi ro gì trước khi release?

**Tình huống:** Công ty muốn feature "upload ảnh da, AI gợi ý bệnh" ra mắt trong 1 tháng để kịp chiến dịch marketing. Model internal đạt AUC = 0.89 trên test set bệnh viện A, nhưng chưa test trên da sẫm màu (chỉ 3% dữ liệu training) và chưa có clinical validation. Product manager cho rằng "AI chỉ gợi ý, không phải chẩn đoán, nên không cần quy trình y tế".

**Điểm nhà phỏng vấn mong đợi:**
- Phân loại rủi ro: medical-adjacent = high-stakes, cần governance nghiêm ngặt bất kể label "chỉ gợi ý"
- Đánh giá bias theo subgroup (skin tone): kiểm tra AUC/TPR theo Fitzpatrick scale
- Thiết kế lớp bảo vệ: disclaimer rõ ràng, confidence threshold, forced human referral, log để audit
- Nêu regulatory consideration (tùy jurisdiction: medical device rules có thể áp dụng dù là "suggestive")
- Đề xuất phased rollout: internal → limited beta với monitoring → full launch, có kill switch

**Gợi ý trả lời:**
- Risk assessment: tính severity × probability, vẽ harm scenario (bệnh ác tính bị bỏ sót → người dùng trì hoãn khám)
- Bias test: slice AUC theo skin tone nhóm, `ΔTPR` giữa nhóm sáng/sẫm phải < 5 điểm % nếu muốn ship
- Guardrails bắt buộc: (1) disclaimer "không phải chẩn đoán, tham khảo bác sĩ"; (2) threshold cao + referral bắt buộc khi confidence thấp; (3) không hiển thị tên bệnh cụ thể cho ca nghi ngờ nặng — chuyển thẳng "hãy gặp bác sĩ"
- Validation: external test set đa trung tâm, clinical review panel, post-market monitoring với adverse event reporting
- Phased rollout: 1% traffic → 10% → 100% với kill switch khi `false_negative_rate` vượt ngưỡng
- Documentation: model card nêu rõ intended use, out-of-scope, subgroup performance
- Nói chuyện với PM: "chỉ gợi ý" không giảm severity của harm — reduced risk ≠ zero risk; cùng nhau viết runbook

**Câu hỏi follow-up:**
- Nếu trong beta, một user báo đã bỏ khám vì tin AI "không có gì đáng lo" — incident response của bạn?
- Làm sao chọn threshold khi chi phí bỏ sót bệnh (FN) khác chi phí báo động sai (FP)?

**Dấu hiệu đỏ:**
- "AUC 0.89 là cao rồi, ship thôi" — AUC aggregate che giấu subgroup bias, và không nói gì về calibration
- Tự quyết định thêm feature safety mà không involve clinical/legal — đúng hướng nhưng sai quy trình, khó được duyệt

## Tổng kết nhanh cho phỏng vấn

- **Debug (Q1):** data → pipeline → model, luôn có mitigation song song với root-cause
- **Metric & đạo đức (Q2, Q4, Q5, Q10):** Goodhart, pre-registered metric, từ chối số sai có phương án thay thế
- **Nhãn & dữ liệu (Q3, Q9):** kappa trước khi train, privacy by design
- **Behavioral STAR (Q7, Q8):** Situation-Task-Action-Result, số liệu, lesson learned, ownership bằng "tôi"
- **Thương lượng (Q6, Q11, Q12):** luôn đưa options + rủi ro, để leadership quyết định có dữ kiện
