# 06 - Câu hỏi phỏng vấn AI Engineer: MLOps & Triển khai

MLOps và triển khai là phần quyết định ứng dụng AI có sống được trong thực tế hay không, nên trong các vòng phỏng vấn AI Engineer năm 2026 nhà tuyển dụng luôn kiểm tra khả năng đưa model từ notebook ra production một cách an toàn, có thể quan sát và dễ rollback. Người trả lời tốt không chỉ biết dùng công cụ (BentoML, TFServing, vLLM, DVC, MLflow) mà còn giải thích được trade-off giữa latency, throughput, chi phí và rủi ro khi deploy.

## Câu hỏi 1 - Khi nào chọn batch serving, khi nào chọn online serving? (dánh giá độ khó: 1 sao)

**Câu hỏi:** Bạn sẽ chọn batch serving hay online serving cho một bài toán cụ thể, và tiêu chí nào để quyết định?

**Tình huống:** Công ty bạn có hai yêu cầu: (1) chấm điểm 10 triệu khách hàng hàng đêm để gửi email khuyến mãi vào 8 giờ sáng hôm sau; (2) chặn giao dịch gian lận trong vòng dưới 200ms ngay tại thời điểm thẻ quẹt. Bạn sẽ thiết kế kiến trúc serving cho từng bài toán ra sao?

**Điểm nhà phỏng vấn mong đợi:**
- Phân biệt rõ hai mô hình: batch (xử lý theo lô, chi phí thấp, độ trễ tính bằng giờ) vs online (gọi đồng bộ theo request, độ trễ tính bằng ms)
- Liên hệ với yêu cầu nghiệp vụ: SLA thời gian, tần suất thay đổi của dữ liệu, hậu quả của kết quả muộn
- Nêu được công cụ phù hợp: batch → Spark/Airflow + model batch scoring; online → BentoML, TensorFlow Serving, Triton, KServe
- Chạm tới chi phí và độ phức tạp: batch chạy trên GPU spot/cheaper, online cần replication, autoscaling, kết nối tới database

**Gợi ý trả lời:**
- Batch: dữ liệu tĩnh theo lô, chấp nhận độ trễ (ngày/giờ), kết quả ghi vào warehouse/CRM → scoring qua Airflow job, ghi predictions vào BigQuery/Postgres
- Online: yêu cầu phản hồi tức thì (fraud, recommendation real-time, chat) → model đóng gói thành service REST/gRPC, giữ warm trên GPU
- Tiêu chí quyết định: SLA latency, tần suất data cập nhật, chi phí GPU (batch có thể dùng spot instances chạy tắt bật), tính chịu lỗi
- Hybrid: dùng online cho real-time, batch để retrain định kỳ và backfill; có khi vừa predict real-time vừa ghi vào feature store để train

**Câu hỏi follow-up:**
- Nếu hệ thống online phải xử lý 5.000 request/giây nhưng bạn chỉ có 1 GPU, bạn làm gì?
- Bài toán chấm điểm tín dụng cho khách hàng mới mở tài khoản (cần quyết định trong 3 giây) nên xếp vào nhóm nào?

**Dấu hiệu yếu (common wrong answers):**
- Trả lời "online lúc nào cũng tốt hơn vì nhanh" mà không xét chi phí và thực tế bài toán
- Không phân biệt được độ trễ tính bằng giờ (batch) với độ trễ bằng milli-giây (online), hoặc nghĩ batch là "chạy tay bằng script"

## Câu hỏi 2 - Model registry và versioning gồm những gì? (dánh giá độ khó: 1 sao)

**Câu hỏi:** Một model được đăng ký vào model registry thì cần lưu những metadata gì để team khác có thể dùng lại và rollback an toàn?

**Tình huống:** Team bạn vừa train model chấm điểm tín dụng v3 và muốn đưa vào production. Một đồng nghiệp hỏi: "Lấy model nào để deploy? Model nào đang chạy trên production? Vì sao chọn model đó?" — bạn sẽ tổ chức registry thế nào để trả lời được ngay?

**Điểm nhà phỏng vấn mong đợi:**
- Liệt kê được các thành phần: phiên bản model, artifact (weights, SavedModel, ONNX), mã nguồn/commit, dữ liệu dùng train (data version), hyperparameters, metric đánh giá, môi trường (library versions, CUDA)
- Nêu được vai trò của registry: single source of truth, truy vết (traceability), promote model qua các stage (Staging → Production → Archived)
- Nhắc tới công cụ: MLflow Model Registry, W&B Artifacts, SageMaker Model Registry, Kubeflow
- Phân biệt versioning của model với versioning của code (Git) và versioning của dữ liệu (DVC)

**Gợi ý trả lời:**
- Mỗi registered model = tên model + version + stage + metadata: metrics (F1, AUC trên test set), data hash/commit, code commit, training config, hình dạng input/output schema, framework và phiên bản
- Stage lifecycle: None → Staging → Production → Archived; chỉ promote được model vượt qua gate kiểm thử
- Lý do cần versioning: rollback khi model mới lỗi, so sánh A/B giữa các version, trả lời audit ("model nào đã ra quyết định cho khách hàng X?")
- Artifacts lưu ở object storage (S3/GCS), registry chỉ giữ pointer + metadata

**Câu hỏi follow-up:**
- Model v3 tốt hơn v2 trên offline test nhưng tệ hơn khi chạy production, bạn điều tra theo hướng nào?
- Làm sao để chắc chắn model đang deploy trùng khớp 100% với artifact đã đăng ký trong registry?

**Dấu hiệu yếu (common wrong answers):**
- Chỉ lưu file model mà không lưu dữ liệu huấn luyện và code commit → không tái lập được, không biết model được train trên gì
- Nghĩ versioning chỉ là đổi tên file `model_final_v2_new.h5`

## Câu hỏi 3 - Làm sao để tái lập (reproducibility) một experiment training? (dánh giá độ khó: 1 sao)

**Câu hỏi:** Bạn cần những gì để người khác chạy lại đúng kết quả experiment của bạn sau 6 tháng?

**Tình huống:** Bạn báo cáo model mới có AUC 0.91. Sáu tháng sau, một đồng nghiệp muốn kiểm chứng nhưng chạy lại chỉ được 0.87, và dữ liệu train lúc đó đã bị ghi đè. Bạn đã thiếu sót gì, và từ giờ sẽ chuẩn hóa pipeline ra sao?

**Điểm nhà phỏng vấn mong đợi:**
- Đặt seed cho mọi nguồn ngẫu nhiên: `random`, `numpy`, framework (PyTorch/TensorFlow), và cả seed cho data split
- Versioning dữ liệu bằng DVC (hoặc lakeFS, Git LFS) thay vì ghi đè file CSV
- Chốt môi trường: lock file (`requirements.txt` ghim phiên bản, `poetry.lock`, conda env, Docker image digest)
- Ghi lại mọi thông số: hyperparameters, cấu trúc model, metric script — ưu tiên dùng experiment tracker (MLflow, W&B)

**Gợi ý trả lời:**
- Seed: `random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`; với GPU cần cân nhắc `torch.use_deterministic_algorithms(True)` (đổi lấy một chút tốc độ)
- Dữ liệu: `dvc init` + `dvc add data/` + `dvc push`, mã commit Git giữ pointer `data.dvc`; mọi run đọc đúng version qua `dvc checkout`
- Môi trường: Docker image ghim digest, `pip freeze`/lock file, ghim phiên bản CUDA/cuDNN
- Ghi log: experiment tracker lưu params + metrics + artifact, code bám theo Git commit

**Câu hỏi follow-up:**
- Trên GPU, cùng seed mà kết quả vẫn khác nhau giữa hai lần chạy — vì sao và bạn xử lý thế nào?
- Kết quả reproducibility tuyệt đối có đáng phải đánh đổi hiệu năng không? Bạn dừng ở mức nào?

**Dấu hiệu yếu (common wrong answers):**
- Chỉ nói "set seed là xong" mà quên dữ liệu, môi trường và phiên bản thư viện
- Lưu dữ liệu bằng cách đổi tên file (`data_v1.csv`, `data_final.csv`) thay vì hệ thống versioning thật

## Câu hỏi 4 - Dynamic batching hoạt động như thế nào? (dánh giá độ khó: 2 sao)

**Câu hỏi:** Giải thích dynamic batching trong inference server, vì sao nó làm tăng throughput, và đổi lại ta đánh đổi điều gì?

**Tình huống:** Serving API của bạn nhận khoảng 50 request/giây, mỗi request có chuỗi input dài ngắn khác nhau (từ 20 đến 1.500 token). Nếu xử lý từng request một, GPU chỉ hoạt động 20% công suất; nếu gộp cứng thành batch 64 thì p95 latency tăng vọt. Bạn sẽ cấu hình server ra sao?

**Điểm nhà phỏng vấn mong đợi:**
- Giải thích được bottleneck: GPU tính theo ma trận nên xử lý 1 request hay 8 request cùng lúc tốn gần như nhau → gộp request để lấp đầy GPU
- Dynamic batching = server tự chờ tích lũy request trong một cửa sổ thời gian/độ dài nhất định rồi gộp thành batch, thay vì client tự gộp hay mỗi request một batch
- Nêu được tham số điển hình của server (Triton/BentoML/vLLM): `max_batch_size`, `batch_timeout` (µs), `preferred_batch_size`
- Trade-off rõ ràng: batch lớn hơn → throughput cao hơn, nhưng request phải xếp hàng → tăng latency; timeout quá lớn thì request ít bị trễ

**Gợi ý trả lời:**
- Nguyên tắc: xếp hàng vào queue, gom tới `max_batch_size` hoặc hết `batch_timeout`, rồi forward một lần trên GPU
- Cửa sổ timeout (ví dụ 2–5ms) cân bằng giữa việc đủ gom batch và không để request đợi quá lâu
- Với mô hình có độ dài input biến thiên: padding trong batch tốn compute thừa → kết hợp với bucketing độ dài hoặc continuous batching
- Đo lường bằng 3 chỉ số: throughput (req/s), p50/p95 latency, GPU utilization

**Câu hỏi follow-up:**
- Khi traffic giảm còn 2 request/giây lúc 3 giờ sáng, dynamic batching còn hữu ích không, server xử lý ra sao?
- Nếu p95 latency vượt SLA sau khi tăng `max_batch_size`, bạn chỉnh tham số nào trước và vì sao?

**Dấu hiệu yếu (common wrong answers):**
- Phân biệt sai dynamic batching với micro-batching cố định của client (ví dụ: client tự gộp 32 request rồi gửi)
- Chỉ nói "batch cho nhanh" mà không nêu được chi phí: hàng đợi → latency tăng

## Câu hỏi 5 - So sánh canary và blue-green deployment cho model ML (dánh giá độ khó: 2 sao)

**Câu hỏi:** Bạn sẽ chọn canary hay blue-green khi deploy một model mới, và quy trình rollback cụ thể của bạn là gì?

**Tình huống:** Model chấm điểm tín dụng v3 sắp thay v2. Yêu cầu: nếu model mới gây lỗi thì phải rollback về v2 trong vòng dưới 1 phút, không được để mất quá 1% traffic vào model lỗi. Đội vận hành không muốn downtime, và hạ tầng thêm một cụm GPU đầy đủ thì quá tốn kém. Bạn đề xuất chiến lược nào?

**Điểm nhà phỏng vấn mong đợi:**
- Mô tả được hai chiến lược: blue-green = 2 môi trường đầy đủ, switch toàn bộ traffic 1 lần; canary = chia traffic theo tỷ lệ tăng dần (5% → 25% → 100%)
- Chọn canary trong tình huống trên với lý do: quan sát được model mới trên traffic thật với rủi ro giới hạn, không cần gấp đôi hạ tầng GPU
- Nêu được tín hiệu giám sát khi canary: error rate, latency, business metric (approval rate, fraud catch rate), drift của output distribution
- Rollback: đổi route/traffic weight về version cũ (feature flag, Istio traffic split, endpoint weight), giữ warm model cũ để rollback tức thì

**Gợi ý trả lời:**
- Canary: deploy song song v3, split 5–10% traffic, chạy 24–48h, qua mọi gate metric mới tăng dần; rollback = hạ weight v3 về 0
- Blue-green: deploy v3 vào môi trường green, switch DNS/load balancer toàn bộ; rollback = switch lại blue; phù hợp khi cần thay đổi cả hạ tầng/config
- Với ML cần thêm gate offline: model phải vượt F1 = 2PR/(P+R) trên holdout và không lệch output distribution so với v2 trước khi nhận traffic
- Giữ cả hai version warm để rollback < 1 phút; log prediction kèm `model_version` để truy vết

**Câu hỏi follow-up:**
- Nếu chỉ sau 2 giờ canary, AUC production (ước tính từ label trễ) của v3 thấp hơn v2 0.04 — bạn làm gì tiếp?
- Blue-green có vấn đề gì với stateful service (model có cache, kết nối feature store)? Xử lý thế nào?

**Dấu hiệu yếu (common wrong answers):**
- Cho rằng blue-green = "deploy 2 model cùng lúc chia 50/50" (đó là A/B testing, không phải blue-green)
- Không có tiêu chí quantified để quyết định rollback, chỉ nói "xem metric rồi tính"

## Câu hỏi 6 - Thiết kế CI/CD pipeline cho một dự án ML (dánh giá độ khó: 2 sao)

**Câu hỏi:** Một pipeline CI/CD cho ML khác CI/CD phần mềm thông thường ở điểm nào? Bạn thiết kế các stage ra sao?

**Tình huống:** Team có 4 kỹ sư, mỗi ngày 2–3 lần merge code train. Hiện tại: mỗi lần muốn lên production lại chạy tay notebook, có lần deploy nhầm model train trên dữ liệu chưa được làm sạch (12% giá trị null), và không ai biết model nào đang chạy. Bạn sẽ dựng pipeline thế nào?

**Điểm nhà phỏng vấn mong đợi:**
- Nhận ra CI/CD cho ML phải kiểm tra thêm: dữ liệu, chất lượng model, reproducibility — không chỉ test code
- Liệt kê stage: lint/unit test → data validation → training job → model validation gate → register → deploy staging → canary → production
- Nêu công cụ: GitHub Actions/GitLab CI, Great Expectations/Deequ cho data checks, MLflow/W&B cho tracking, TFX/Kubeflow Pipelines/Argo cho orchestration
- Có gate quantified: model không đạt ngưỡng metric thì pipeline fail, không được promote

**Gợi ý trả lời:**
- Test code: unit test cho feature engineering, test schema đầu vào/ra
- Data validation: schema check, null rate (ví dụ fail nếu null > 5%), distribution drift so với snapshot train
- Training: chạy trong container, seed + DVC pin data, log mọi run vào registry
- Model validation gate: F1 = 2PR/(P+R) ≥ ngưỡng agreed (ví dụ 0.80), latency inference p95 ≤ 100ms trên mẫu test
- Deploy: staging smoke test → canary 10% → promote; mọi bước tự động, chỉ cần approval cho production
- Rollback tự động nếu canary error rate tăng quá ngưỡng

**Câu hỏi follow-up:**
- Bạn kiểm thử gì cho feature pipeline để tránh training-serving skew?
- Pipeline training mất 40 phút, team muốn feedback dưới 10 phút — bạn cắt giảm ở đâu?

**Dấu hiệu yếu (common wrong answers):**
- Quên hẳn bước kiểm tra dữ liệu và gate model quality, chỉ transplant CI của web app sang
- "Deploy là upload file model lên server" — không có staging, không có rollback plan

## Câu hỏi 7 - Feature store giải quyết vấn đề gì? (dánh giá độ khó: 2 sao)

**Câu hỏi:** Khi nào bạn cần feature store, và nó giải quyết vấn đề gì mà việc tự tính feature trong code không làm được?

**Tình huống:** Model recommendation train offline đạt recall@10 = 0.42 nhưng lên production chỉ còn 0.31. Sau khi điều tra, bạn phát hiện: khi train, `avg_purchase_30d` được tính từ bảng giao dịch theo batch đêm; khi online, service tính feature bằng query real-time trên dữ liệu chưa đồng bộ (trễ 6 giờ) và có lúc null. Bạn xử lý thế nào?

**Điểm nhà phỏng vấn mong đợi:**
- Nhận diện đúng bệnh: training-serving skew — logic feature khác nhau giữa hai môi trường, hoặc data không đồng bộ
- Giải thích feature store: offline store (cho training, historical, point-in-time correct) + online store (low-latency serving, Redis/DynamoDB), cùng một định nghĩa feature dùng chung
- Nêu lợi ích: tái sử dụng feature giữa teams, point-in-time join chống leakage, đảm bảo train và serve dùng cùng giá trị
- Nêu công cụ: Feast, Tecton, Hopsworks; và khi nào không cần (feature đơn giản, ít team)

**Gợi ý trả lời:**
- Nguyên nhân case: train dùng dữ liệu batch đêm (đủ, đúng), online dùng dữ liệu real-time trễ/null → lệch phân phối input → recall tụt
- Feature store chuẩn hóa: định nghĩa feature một chỗ (`@feature_view`), offline store trả historical giá trị đúng thời điểm label (chống data leakage), online store trả cùng giá trị đó trong vài ms khi predict
- Điểm mấu chốt: cùng một feature definition → train/serve nhất quán; có versioning feature theo thời gian
- Khi không cần: team nhỏ, feature tĩnh, logic tính trong một service duy nhất — đừng over-engineer

**Câu hỏi follow-up:**
- Làm sao tránh data leakage khi join feature với label theo thời gian (point-in-time correctness)?
- Feature store có phải luôn bắt buộc cho hệ thống real-time không, hay có thể thay bằng view vật lý đồng bộ?

**Dấu hiệu yếu (common wrong answers):**
- Nghĩ feature store chỉ là "nơi lưu dữ liệu feature", không hiểu vai trò offline/online consistency
- Đề xuất mọi thứ đều realtime tính lại từ database mà không xét latency và chi phí

## Câu hỏi 8 - Tính mẫu cho A/B test khi so sánh hai model (dánh giá độ khó: 2 sao)

**Câu hỏi:** Trước khi chạy A/B test hai model, bạn tính số mẫu cần cho mỗi nhóm như thế nào? Cho ví dụ tính toán cụ thể.

**Tình huống:** Model click-through mới kỳ vọng cải thiện CTR từ 12.0% lên 13.5% (độ lệch δ = 1.5 điểm phần trăm). Với α = 0.05 (hai bên) và power = 80%, bạn cần bao nhiêu user cho mỗi nhóm để kết luận có ý nghĩa thống kê, và công thức tính là gì?

**Điểm nhà phỏng vấn mong đợi:**
- Nêu được công thức cỡ mẫu cho hai nhóm độc lập: n = 2(z₁₋α/₂ + z₁₋β)²σ²/δ² cho mỗi nhóm, hoặc quy tắc xấp xỉ n ≈ 16σ²/δ² (với α = 0.05, power 80%)
- Chèn được số liệu vào công thức và ra kết quả đúng bậc magnitude
- Discussed các giả định: power, ý nghĩa thống kê, hiệu ứng mong đợi δ phải dựa trên ước tính kinh doanh, không phải số đẹp
- Bổ sung thực tế: multiple testing, novelty effect, cần chạy đủ lâu theo vòng lặp người dùng

**Gợi ý trả lời:**
- Công thức tổng quát mỗi nhóm: n = 2(z_{1−α/₂} + z_{1−β})² · σ² / δ²; với α = 0.05 hai bên → z = 1.96, power 80% → z = 0.84
- Quy tắc xấp xỉ phổ biến: n ≈ 16σ²/δ² mỗi nhóm
- Ví dụ: nếu lấy σ = 12 (đơn vị điểm %) và δ = 3 → n ≈ 16 × 144 / 9 = 256 user/nhóm; nếu σ = 32 và δ = 1.5 → n ≈ 16 × 1024 / 2.25 ≈ 7.282 user/nhóm
- Thực hành: chọn δ từ lợi ích kinh doanh tối thiểu chấp nhận được, ước σ từ dữ liệu lịch sử, làm tròn lên và cộng dự phòng cho variance drift
- Chạy đủ chu kỳ tuần (tránh bias ngày trong tuần), theo cả guardrail metric (latency, churn)

**Câu hỏi follow-up:**
- Nếu sau 3 ngày test bạn nhìn dashboard rồi dừng sớm vì "có vẻ thắng", rủi ro thống kê là gì?
- Đo cải thiện trên CTR nhưng business cần tăng doanh thu — bạn chọn metric chính nào và vì sao?

**Dấu hiệu yếu (common wrong answers):**
- Chọn c mẫu theo cảm tính ("10.000 user là nhiều rồi") mà không liên kết α, power, σ, δ
- Confusion giữa ý nghĩa thống kê và ý nghĩa kinh doanh, hoặc dừng test sớm khi p < 0.05 sau vài giờ

## Câu hỏi 9 - Data drift khác concept drift thế nào, và xử lý ra sao? (dánh giá độ khó: 3 sao)

**Câu hỏi:** Phân biệt data drift và concept drift, cách phát hiện từng loại, và quy trình phản ứng khi drift được phát hiện trong production.

**Tình huống:** Model chấm điểm tín dụng deploy được 6 tuần. Tuần thứ 5–6: AUC trên log có label trễ giảm từ 0.91 xuống 0.84; monitoring cho thấy 15% giá trị của feature `income` là null (trước đó 2%), phân phối `age` lệch KS-test p < 0.001 so với train, nhưng mô hình vẫn dự đoán mượt — chỉ là rank khách hàng sai nhiều hơn. Bạn điều tra theo hướng nào, và hành động cụ thể từng bước là gì?

**Điểm nhà phỏng vấn mong đợi:**
- Định nghĩa rõ: data drift = P(X) thay đổi (input đổi phân phối); concept drift = P(Y|X) thay đổi (mối quan hệ label với input đổi)
- Chẩn đoán được tình huống: null income tăng = data drift do pipeline upstream; rank sai nhiều hơn = dấu hiệu có thể kèm concept drift hoặc label leakage/sai lệch đo lường
- Nêu phương pháp phát hiện: PSI, KS test/Chi-square trên từng feature, theo dõi distribution của prediction (score), và kiểm tra performance khi label về (delayed feedback)
- Quy trình phản ứng: alert → kiểm tra pipeline dữ liệu → retrain với dữ liệu mới → fallback/rollback → cập nhật ngưỡng cảnh báo; phân biệt "fix data" vs "retrain model"

**Gợi ý trả lời:**
- Phát hiện data drift: so sánh P(X) production với P(X) train theo cửa sổ thời gian — PSI = Σ (p_i − q_i) · ln(p_i/q_i); ngưỡng thực tế thường PSI > 0.25 là cần hành động, 0.1–0.25 theo dõi; KS test cho feature liên tục, chi-square cho feature phân loại
- Phát hiện concept drift: theo dõi performance metric khi ground truth về (AUC/F1 trượt trong khi input distribution ổn định), hoặc kiểm tra lỗi theo time window; drift nhãn muộn khiến phát hiện chậm
- Case trên: 15% null `income` → ưu tiên kiểm tra upstream (ETL hỏng, form đổi) trước khi đổ lỗi model; null rate là data quality incident, không chỉ drift
- Phản ứng: (1) mở incident, log example null; (2) nếu lỗi dữ liệu → sửa pipeline, backfill, model có thể tự phục hồi; (3) nếu phân phối thay đổi bền vững → retrain trên dữ liệu mới, đăng ký version mới, canary deploy; (4) giữ fallback model v2 và đặt alert theo ngưỡng PSI + performance trễ
- Theo dõi cả output drift: phân phối score lệch mạnh mà input ổn → nghi vấn concept drift hoặc feature computation lỗi

**Câu hỏi follow-up:**
- Nếu label chỉ có sau 30 ngày, làm sao có tín hiệu drift sớm hơn chờ AUC?
- Retrain định kỳ hàng tuần có phải lúc nào cũng đúng không? Khi nào nên retrain theo event thay vì theo lịch?

**Dấu hiệu yếu (common wrong answers):**
- Dùng chung một thuật ngữ "drift" cho cả hai loại mà không phân biệt P(X) với P(Y|X)
- Đề xuất "retrain mỗi ngày cho chắc" mà không điều tra root cause — nếu bug ở pipeline dữ liệu thì model mới vẫn học data sai

## Câu hỏi 10 - Tối ưu GPU utilization cho inference (dánh giá độ khó: 3 sao)

**Câu hỏi:** Bạn đo được GPU utilization thấp, bạn chẩn đoán bằng chỉ số gì và tối ưu theo lộ trình nào?

**Tình huống:** Bạn có 8×A100 chạy inference cho service phân loại văn bản. Dashboard cho thấy GPU utilization trung bình chỉ 35%, nhưng p95 latency vẫn là 800ms trong khi target 300ms; queue dài lúc cao điểm (1.200 req/s) và chi phí GPU chiếm 60% tổng chi phí vận hành. Bạn điều tra và tối ưu theo từng bước ra sao?

**Điểm nhà phỏng vấn mong đợi:**
- Phân biệt các chỉ số: GPU utilization (thời gian SM bận) không đồng nghĩa với hiệu năng — cần nhìn SM efficiency, memory utilization, batch size thực tế, occupancy
- Nhận ra nghẽn có thể không phải GPU: CPU preprocessing, serialization, network, queue chờ — nên profile end-to-end trước
- Đề xuất được chuỗi tối ưu: tăng batch/dynamic batching → mixed precision (FP16/BF16) → tối ưu graph (CUDA graphs, TensorRT/ONNX Runtime) → quantization (INT8) → right-size cụm (autoscaling, MIG cho multi-tenant)
- Cân nhắc trade-off latency vs throughput: batch lớn làm tăng throughput nhưng có thể làm p95 latency vượt target

**Gợi ý trả lời:**
- Chẩn đoán: `nvidia-smi dmon`/DCGM để xem SM active, memory; log batch size trung bình; trace request (preprocess → queue → inference → postprocess); nếu GPU idle mà queue dài → nghẽn CPU/IO
- Bước 1: dynamic batching + tăng batch size tới khi latency p95 còn dưới 300ms — thường mang lại phần lớn cải thiện
- Bước 2: mixed precision BF16/FP16 (giảm memory bandwidth, tăng throughput trên GPU Ampere trở lên), tắt tính không cần thiết
- Bước 3: tối ưu đồ thị & kernel: TensorRT/ONNX Runtime, CUDA graphs, tránh graph rebuild mỗi request
- Bước 4: quantization INT8/FP8 cho model chịu được (đo lại chất lượng trước)
- Bước 5: hạ tầng — autoscaling theo queue depth, chia GPU (MIG) nếu nhiều model nhỏ, hoặc dùng GPU nhỏ hơn cho model nhỏ
- Theo dõi bằng throughput/req/s/GPU và chi phí per 1k request, không chỉ %

**Câu hỏi follow-up:**
- Batch size tăng làm p95 latency từ 250ms lên 450ms, vượt SLA — bạn xử lý bằng cách nào (không tăng hạ tầng)?
- Làm sao so sánh công bằng giữa chạy model FP16 và INT8 về chất lượng trước khi đưa INT8 lên production?

**Dấu hiệu yếu (common wrong answers):**
- Chỉ nhìn "GPU utilization thấp = cần mua thêm GPU" mà không tìm bottleneck hay tăng batch
- Tối ưu đủ mọi thứ cùng lúc, không có baseline và metric để biết bước nào thực sự cải thiện

## Câu hỏi 11 - Phục vụ LLM production với vLLM: cấu hình và đánh đổi (dánh giá độ khó: 3 sao)

**Câu hỏi:** Bạn thiết kế hạ tầng phục vụ một LLM 7B cho chatbot sao cho đạt SLA, và giải thích các cơ chế như continuous batching, PagedAttention ảnh hưởng thế nào?

**Tình huống:** Chatbot dùng LLM 7B (FP16, ~14GB trọng số) phải phục vụ 2.000 request/phút giờ cao điểm với SLA: time-to-first-token (TTFT) p95 < 1.5s và mỗi user nhận ≥ 40 token/s. Hạ tầng hiện tại: 4×A100 40GB, serving kiểu "mỗi request một forward, gộp cứng batch 8", và bạn thấy GPU memory đầy do KV cache, có request bị OOM. Bạn kiến trúc lại ra sao?

**Điểm nhà phỏng vấn mong đợi:**
- Hiểu được inference LLM có hai pha: prefill (tính KV cache cho prompt, compute-bound) và decode (sinh từng token, memory-bandwidth-bound) — và tại sao TTFT gắn với prefill, token/s gắn với decode
- Giải thích continuous batching: request mới có thể vào batch đang chạy ngay khi có slot trống, thay vì chờ cả batch xong — tăng throughput, giảm hàng đợi
- Giải thích PagedAttention (vLLM): KV cache được quản lý theo trang như memory paging, giảm lãng nhớ do fragmentation/padding → phục vụ được nhiều sequence hơn trên cùng GPU
- Nêu được trade-off: max_model_len/prompt dài chiếm KV cache, số beam/sampling params, ưu tiên priority, và cân bằng TTFT vs throughput

**Gợi ý trả lời:**
- Chọn serving engine có continuous batching + paged KV cache (vLLM/TensorRT-LLM) thay vì vòng lặp batch cố định
- Cấu hình: `gpu_memory_utilization` (ví dụ 0.90), `max_num_seqs` cho số batch đồng thời, `max_model_len` hợp lý; kiểm tra KV cache capacity = (VRAM − trọng số − activations) / kích thước cache mỗi token
- Tách nhóm theo nhu cầu: prompt dài (agent/RAG) nên queue riêng hoặc priority để không chiếm hết KV cache
- Đo SLA đúng cách: TTFT p95 (prefill + hàng đợi) và output token/s (decode); throughput tổng = req/s × trung bình token
- Nén/triệu để giảm bộ nhớ: FP8/INT8 KV cache, quantization trọng số (AWQ/GPTQ) — đo lại chất lượng output trước
- Dự phòng: autoscaling theo hàng đợi, rate limit theo user, degradation khi vượt ngưỡng (rút ngắn prompt, giảm max tokens)

**Câu hỏi follow-up:**
- Prompt của user dài 30.000 token (RAG) làm TTFT vượt 4s, còn user chat ngắn thì ổn — bạn xử lý bằng cách nào (không mua GPU mới)?
- Làm sao chứng minh phiên bản quantized của model không làm giảm chất lượng trả lời một cách đáng kể trước khi đưa lên production?

**Dấu hiệu yếu (common wrong answers):**
- Chỉ tăng số GPU mà không hiểu bottleneck KV cache và prefill/decode, nên chi phí tăng nhưng SLA vẫn trượt
- Đánh đồng throughput cao với UX tốt — nhiều req/s nhưng TTFT 5s thì chatbot vẫn kém
