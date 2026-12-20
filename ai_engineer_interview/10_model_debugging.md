# 10 - Câu hỏi phỏng vấn AI Engineer: Debugging mô hình & dữ liệu

Trong các buổi phỏng vấn AI Engineer 2026, nhà tuyển dụng ít khi hỏi bạn thuộc bao nhiêu kiến trúc — họ muốn xem bạn xử lý thế nào khi mô hình "tốt trên giấy nhưng sai ngoài thực tế" ra sao. Train/serve skew, data leakage, label sai, mất cân bằng lớp hay loss NaN đều là những sự cố xảy ra hàng tuần trong production, và câu trả lời thể hiện bạn đã từng trực tiếp cầm súng hay chỉ đọc tài liệu. Bộ câu hỏi này bao quát toàn bộ vòng đời debug dữ liệu — mô hình — đánh giá mà một ứng viên phải thành thạo.

## Câu hỏi 1 - Loss NaN khi train (đánh giá độ khó: 1 sao)

**Câu hỏi:** Loss của bạn suddenly là NaN từ epoch thứ 3. Bạn sẽ kiểm tra gì đầu tiên?

**Tình huống:** Bạn train một transformer nhỏ cho phân loại tin tức, learning rate 5e-4, batch size 64. Từ epoch 3, train loss nhảy từ 0.87 sang NaN và mọi metric theo sau đều vô nghĩa. Bạn chỉ có log của framework và model summary.

**Điểm nhà phỏng vấn mong đợi:**
- Phân biệt rõ: NaN thường đến từ overflow (exp của số lớn, chia cho 0, log(0)) chứ không phải "mô hình chưa hội tụ"
- Kiểm tra data trước: giá trị vô hạn/hụt trong input, label vượt ngoài dải hợp lệ
- Kiểm tra numerical stability: softmax chưa trừ max, cross-entropy chưa log-clip, division không có epsilon
- Kiểm tra hyperparameter: learning rate quá lớn, gradient clipping bị tắt, mixed precision (fp16) gây overflow
- Có phương pháp xác định nguyên nhân nhanh: tắt AMP, hạ LR thử, in gradient norm trước khi update

**Gợi ý trả lời:**
- Bước 1 — data: `np.isnan(x).any()`, `np.isinf(x)`, kiểm tra label ngoài `[0, n_classes-1]`
- Bước 2 — loss: log của xác suất 0 → dùng `log_softmax` ổn định hoặc `+1e-7`; softmax overflow → trừ max: `exp(x_i - max(x))`
- Bước 3 — optimizer: LR quá lớn (thử giảm 10x), bật gradient clipping `clip_grad_norm_(model.parameters(), 1.0)`
- Bước 4 — precision: tắt AMP/fp16 thử; nếu NaN biến mất thì chuyển fp32 cho loss computation
- Quy tắc: NaN là triệu chứng, phải truy ngược về layer/step đầu tiên xuất hiện (`torch.autograd.set_detect_anomaly(True)`)

**Câu hỏi follow-up:**
- Nếu NaN chỉ xuất hiện sau khi bạn thêm một layer mới, bạn khoanh vùng bằng cách nào?
- Gradient explosion và loss NaN khác nhau thế nào — chúng có luôn đi cùng nhau không?

**Dấu hiệu đỏ:**
- "Em tăng clip_grad lên là hết" — clip là xử lý triệu chứng, không trả lời vì sao gradient phình to
- "Em đổi seed train lại" — may mắn không phải là chiến lược debug

## Câu hỏi 2 - Overfit vs Underfit (đánh giá độ khó: 1 sao)

**Câu hỏi:** Làm sao phân biệt overfit và underfit chỉ từ đường cong train/validation loss, và bạn xử lý từng trường hợp ra sao?

**Tình huống:** Bạn có dataset 50k mẫu, model ResNet-50 fine-tune. Train loss = 0.12, val loss = 0.65 sau 20 epoch và val loss bắt đầu tăng nhẹ. Một đồng nghiệp bảo "tăng capacity model lên sẽ hết".

**Điểm nhà phỏng vấn mong đợi:**
- Đọc được tín hiệu: train thấp + val cao và val tăng → overfit; cả hai còn cao và còn giảm → underfit
- Overfit: tăng regularization (dropout, weight decay, augmentation), giảm capacity, early stopping, nhiều dữ liệu hơn
- Underfit: tăng capacity, train lâu hơn, tăng LR/warmup, đơn giản hóa preprocessing đang vắt kiệt thông tin
- Nhấn mạnh: val loss tăng trong khi val accuracy vẫn tăng (hoặc giảm chậm) — nên chọn checkpoint theo metric nào
- Biết rằng train/val gap lớn cũng có thể do data lệch phân phối, không chỉ overfit thuần túy

**Gợi ý trả lời:**
- Đọc curve: `train↓ val↓` → đang học; `train↓ val↑` → overfit; `train→ val→` (cao) → underfit
- Overfit toolkit: weight decay (L2), dropout, label smoothing, augmentation, early stopping theo val loss
- Underfit toolkit: model lớn hơn, epochs nhiều hơn, feature engineering tốt hơn, kiểm tra pipeline preprocessing có đang "nuốt" tín hiệu không
- Caveat: nếu cả train lẫn val đều tệ giống nhau → nghi vấn dữ liệu/label trước, không vội đổ capacity

**Câu hỏi follow-up:**
- Early stopping theo val loss hay val metric cho bài toán imbalance — tại sao?
- Làm sao biết underfit là do model yếu hay do label noise quá lớn?

**Dấu hiệu đỏ:**
- "Overfit thì tăng dropout là xong" — không phân tích curve, không kiểm tra data
- Trộn lẫn hai khái niệm: cho rằng train loss cao là overfit (thực ra đó là underfit hoặc bug dữ liệu)

## Câu hỏi 3 - Train/serve skew (đánh giá độ khó: 2 sao)

**Câu hỏi:** Mô hình trên notebook đạt 0.91 AUC, nhưng sau khi deploy AUC production chỉ còn 0.84. Bạn điều tra theo trình tự nào?

**Tình huống:** Model chấm điểm tín dụng được train offline với sklearn pipeline. Hai tuần sau khi deploy, team đo AUC trên production = 0.84 so với 0.91 trên validation. Log cho thấy khoảng 15% request có feature `income` bằng null, trong khi tập train gần như không có giá trị null nào.

**Điểm nhà phỏng vấn mong đợi:**
- Xác định train/serve skew là nguyên nhân hàng đầu trước khi đổ lỗi cho drift
- Liệt kê các loại skew: preprocessing khác nhau, unit/định dạng khác nhau, category encoding khác nhau, timestamp timezone, version của feature pipeline
- So sánh phân phối train vs serve (PSI, KS test, phân vị) để tìm feature lệch
- Kiểm tra null handling: train impute bằng median của train, serve lại impute bằng 0 hoặc khác
- Đề xuất phòng ngừa: một feature pipeline code dùng cho cả train và serve (sklearn Pipeline / Feast / feature store), schema validation, CI so sánh distribution

**Gợi ý trả lời:**
- Trình tự điều tra:
  1. Log input thực tế của 100 request gần nhất → so sánh với schema/định dạng train
  2. Chạy model offline trên production snapshot → nếu AUC cũng ~0.84 thì vấn đề ở data, không ở hệ thống serving
  3. So sánh phân phối feature theo từng cột (null rate, min/max, top categories)
  4. Diff code path: training pipeline vs serving pipeline (scaler fit, imputer, encoding vocabulary, timezone, đơn vị currency)
- Sửa: gộp preprocessing thành một artifact duy nhất được load ở cả hai nơi; thêm data validation gate (Great Expectations-like) khi ingested
- Công thức quan trọng: `AUC_train ≫ AUC_serve` với cùng code path → suspect leakage; `AUC_drop` kèm feature drift → suspect skew/drift

**Câu hỏi follow-up:**
- Làm sao phân biệt train/serve skew với concept drift thật sự?
- Bạn thiết kế hệ thống feature store thế nào để không bao giờ lặp lại bug này?

**Dấu hiệu đỏ:**
- "Em train lại model trên dữ liệu production là được" — train lại che mất root cause, skew vẫn tồn tại ở pipeline
- Chỉ kiểm tra target drift mà bỏ sót feature-level null rate (15% null là tín hiệu rõ ràng)

## Câu hỏi 4 - Target leakage (đánh giá độ khó: 1 sao)

**Câu hỏi:** Bạn nghi ngờ target leakage trong tập dữ liệu. Làm sao chứng minh và xử lý?

**Tình huống:** Model dự báo "khách hàng có hủy dịch vụ hay không" đạt AUC 0.99 trên validation — quá tốt so với thực tế. Bạn nhìn feature list và thấy có `cancellation_date`, `support_ticket_resolved_flag`, và `contract_status = 'pending_cancel'`.

**Điểm nhà phỏng vấn mong đợi:**
- Định nghĩa đúng: target leakage = feature chứa thông tin chỉ tồn tại SAU hoặc BẰNG thời điểm dự báo, hoặc trực tiếp bị dẫn xuất từ target
- Kỹ thuật phát hiện: time-based check (feature có timestamp >= thời điểm dự báo không?), ablation từng feature (bỏ feature nào AUC rơi mạnh nhất?), feature importance nghi ngờ
- Phân biệt với data leakage kiểu khác: duplicate rows, cùng chủ thể xuất hiện ở cả train và test (group leakage)
- Xử lý: loại feature, hoặc "point-in-time correct" — chỉ dùng thông tin có sẵn tại thời điểm inference
- Bài học văn hóa: luôn hỏi "feature này có sẵn khi model phải đưa ra quyết định không?"

**Gợi ý trả lời:**
- Kiểm tra thủ công từng feature: câu hỏi "tại thời điểm T dự đoán, giá trị này đã được biết chưa?"
- Thử nghiệm: train lại không có 3 feature nghi ngờ → nếu AUC từ 0.99 xuống ~0.85 thì xác nhận leakage
- Kiểm tra correlation cực cao với label (>|0.9|) là cờ đỏ
- Sửa: point-in-time joins, snapshot data tại thời điểm event, loại feature được tạo bởi rule business gắn với chính nhãn
- Ngăn chặn: code review feature definition, dataset card ghi rõ "feature availability at inference time"

**Câu hỏi follow-up:**
- Nếu `support_ticket_resolved_flag` hợp lệ cho dự báo 30 ngày tới nhưng không hợp cho dự báo ngay lập tức, bạn xử lý pipeline thế nào?
- Làm sao tránh leakage khi dùng aggregations (mean label theo user) trong training?

**Dấu hiệu đỏ:**
- "AUC 0.99 thì model giỏi" — tin vào con số bất thường mà không đặt câu hỏi
- Sửa bằng cách gộp feature vào danh sách đen vĩnh viễn mà không hiểu cơ chế, rồi lặp lại lỗi với feature khác

## Câu hỏi 5 - Temporal leakage / sai split (đánh giá độ khó: 2 sao)

**Câu hỏi:** Bạn dùng `train_test_split(..., shuffle=True)` cho bài dự báo chuỗi thời gian. Sai ở đâu, và split đúng phải thế nào?

**Tình huống:** Dự báo giá cổ phiếu / churn theo tháng. Random split cho accuracy 88%, nhưng team quyết định kiểm tra lại bằng split theo thời gian: train các tháng 1-10, test tháng 11-12 → accuracy chỉ còn 71%. Bạn giải thích sự chênh lệch này.

**Điểm nhà phỏng vấn mong đợi:**
- Chỉ ra: shuffle làm mẫu tương lai lọt vào train → mô hình "nhìn trước" dữ liệu tương lai (temporal leakage)
- Random split chỉ hợp lý khi samples độc lập theo thời gian; dữ liệu thời gian luôn có autocorrelation
- Kỹ thuật split đúng: time-based split, rolling/expanding window backtesting, purge/embargo khoảng cách (đặc biệt trong finance)
- Chọn split phản ánh đúng giả định deploy: train quá khứ → dự báo tương lai
- Đánh giá phải mô phỏng production: walk-forward validation, tránh dùng thông tin scaler fit trên toàn bộ dữ liệu

**Gợi ý trả lời:**
- Vấn đề: sample tháng 9 (label tháng 10) nằm trong train, trong khi sample tháng 10 nằm trong test → model đã thấy gần như cùng tín hiệu
- Split đúng: `train = t < T0`, `val = T0 <= t < T1`, `test = t >= T1`, không shuffle
- Với feature có cửa sổ N ngày: purge N ngày quanh ranh giới split để tránh cửa sổ overlap (embargo)
- Scaler/normalizer: fit trên train period duy nhất, transform cho val/test
- Kiểm chứng: nếu random split ≫ time split thì nghi ngờ temporal leakage ngay

**Câu hỏi follow-up:**
- Walk-forward validation khác cross-validation k-fold thường ở điểm nào?
- Nếu nhãn chỉ được biết với độ trễ 7 ngày, bạn phải chỉnh cửa sổ purge bao nhiêu?

**Dấu hiệu đỏ:**
- "Em shuffle cho dữ liệu cân bằng hơn" — balance không bao giờ biện minh cho việc phá vỡ cấu trúc thời gian
- Fit scaler trên toàn bộ dataset trước khi split (leakage âm thầm rất phổ biến)

## Câu hỏi 6 - Data imbalance (đánh giá độ khó: 1 sao)

**Câu hỏi:** Dataset fraud detection tỉ lệ 1:1000. Accuracy 99.9% xuất hiện khi model dự đoán toàn "không gian lận". Bạn xử lý bằng những chiến lược nào, đánh giá bằng metric gì?

**Tình huống:** Bạn train binary classifier cho gian lận, 500k giao dịch thường và 500 giao dịch gian lận. Baseline "đoán tất cả là 0" đạt accuracy 99.9% nhưng chẳng phát hiện được vụ nào. Product manager yêu cầu precision ≥ 0.6 và recall ≥ 0.5.

**Điểm nhà phỏng vấn mong đợi:**
- Nhận ra accuracy là metric vô nghĩa ở imbalance nặng; dùng precision/recall/F1, PR-AUC (không phải ROC-AUC), confusion matrix
- Công thức: `F1 = 2·P·R/(P+R)`; thường cần chọn threshold theo business cost, không mặc định 0.5
- Xử lý dữ liệu: undersample majority, oversample minority (SMOTE), trọng số class (`class_weight='balanced'`), hybrid
- Xử lý mô hình: focal loss, threshold tuning trên validation
- Đánh giá: giữ nguyên tỉ lệ thật trong test set; stratified split; xem precision-recall curve để chọn điểm vận hành

**Gợi ý trả lời:**
- Metric: confusion matrix → precision = TP/(TP+FP), recall = TP/(TP+FN); F1; PR-AUC ưu tiên khi positive hiếm
- Data-level: random undersample (mất thông tin), SMOTE (nên làm SAU split, không trước — tránh leakage), cluster-based undersample
- Model-level: `class_weight='balanced'` → weight_i = n_samples/(n_classes·count_i); focal loss `FL = -α(1-p_t)^γ log(p_t)`
- Threshold: chọn trên val theo yêu cầu (ví dụ recall ≥ 0.5 → chọn ngưỡng cho recall đó), hoặc tối đa hóa F1/cost
- Cảnh báo: SMOTE trước khi split = phép toán xào trộn dữ liệu test vào train

**Câu hỏi follow-up:**
- Nếu chi phí false negative (bỏ lỡ gian lận) gấp 20 lần false positive, bạn đặt ngưỡng và tối ưu cost function thế nào?
- ROC-AUC và PR-AUC chênh nhau ra sao khi positive rate = 1%?

**Dấu hiệu đỏ:**
- Báo cáo accuracy 99.9% như một thành tích
- Áp dụng SMOTE trên toàn bộ dataset trước khi chia train/test (leakage kinh điển)

## Câu hỏi 7 - Label noise & noisy labels (đánh giá độ khó: 2 sao)

**Câu hỏi:** Bạn phát hiện khoảng 8% nhãn trong tập dữ liệu có thể sai. Làm sao ước lượng độ lỗi nhãn và huấn luyện robust trước noise?

**Tình huống:** Team label 20k ảnh "thú cưng" bằng crowdsourcing, mỗi ảnh 3 annotator. Bạn phát hiện chỉ 76% số ảnh có cả 3 annotator đồng ý; khoảng 8% nhãn có vẻ sai (nhiều nhất ở nhóm "mèo vs chó con"). Một đồng nghiệp muốn gỡ hết 8% đó khỏi tập train.

**Điểm nhà phỏng vấn mong đợi:**
- Ước lượng noise: majority vote từ nhiều annotator, agreement rate (Fleiss' kappa nếu cần), small clean gold set để đo
- Phân loại noise: symmetric (nhãn đổi ngẫu nhiên) vs asymmetric (confusion có cấu trúc, ví dụ mèo↔chó);random noise vs adversarial
- Xử lý: cleaning (bỏ mẫu bất đồng), learning with noisy labels (co-teaching, small-loss trick, label smoothing), robust loss
- Hiểu trade-off: gỡ nhãn sai nhưng cũng có thể gỡ nhãn đúng (cleaning precision/recall)
- Không bao giờ đánh giá trên nhãn noise — cần gold set sạch để đo thật

**Gợi ý trả lời:**
- Đo: majority vote; % đồng ý; audit mẫu ngẫu nhiên bởi expert để ước tính noise rate thực
- Small-loss trick: trong epoch đầu, mẫu bị loss cao bất thường nhiều khả năng là nhãn sai → down-weight/loại dần
- Label smoothing: thay one-hot `y` bằng `(1-ε)y + ε/K` để giảm overfit vào nhãn sai
- Co-training/co-teaching: 2 network cùng train, mỗi net chọn "loss thấp nhất" của mình để train net còn lại
- Đánh giá: tạo gold set 500-1000 mẫu được expert label sạch, chỉ tin số trên đó
- Lưu ý: gỡ nhãn trước khi split vẫn phải cẩn thận để không làm lệch phân phối

**Câu hỏi follow-up:**
- Làm sao phân biệt "mô hình yếu" với "nhãn sai" khi loss của một mẫu cao liên tục?
- Nếu noise là asymmetric (mèo bị gán chó nhiều hơn chiều ngược lại), chiến lược nào tốt hơn label smoothing?

**Dấu hiệu đỏ:**
- Gỡ toàn bộ mẫu loss cao ngay từ epoch 1 — mẫu khó (hard examples) cũng có loss cao, gỡ nhầm làm model yếu đi
- Đánh giá accuracy trên chính tập nhãn có 8% lỗi rồi kết luận model đạt 92%

## Câu hỏi 8 - Confusion matrix & error analysis (đánh giá độ khó: 2 sao)

**Câu hỏi:** Đọc confusion matrix của bạn: FN rất lớn ở lớp "quốc tế", FP rất lớn ở lớp "nội địa". Bạn phân tích tiếp theo quy trình nào?

**Tình huống:** Bài phân loại loại vé máy bay (3 lớp: nội địa, quốc tế, trung chuyển). Ma trận nhầm lẫn cho thấy 40% vé quốc tế bị dự sai thành trung chuyển, trong khi độ chính xác các lớp khác đều > 0.9. Bạn có 3k lỗi trong 20k test sample và bảng log chi tiết từng lỗi.

**Điểm nhà phỏng vấn mong đợi:**
- Bắt đầu từ confusion matrix → khoanh vùng lớp/pair lỗi lớn nhất, không nhảy ngay vào tuning hyperparameter
- Phân tích error theo lát (slice): theo chiều dài chuyến, số điểm dừng, thời điểm đặt vé, nguồn data — tìm nhóm lỗi tập trung
- Kiểm tra hypothesis: lỗi do feature thiếu (không có số điểm dừng?), do label rule khác nhau, do phân phối train lệch lớp đó
- Đề xuất hành động cụ thể theo lỗi: thêm feature, gom nhãn, tăng dữ liệu lớp đó, sửa label rule, hoặc chấp nhận đổi metric
- Error analysis có quy trình: tổng hợp lỗi → phân cụm → giả thuyết → kiểm chứng bằng experiment nhỏ → sửa → đo lại

**Gợi ý trả lời:**
- Bước 1: tính per-class recall/precision từ ma trận; pair lỗi lớn nhất = "quốc tế → trung chuyển" (40%)
- Bước 2: lấy 50 mẫu lỗi ngẫu nhiên, gán tag thủ công: thiếu feature? nhãn sai? ranh giới lớp mơ hồ? outlier?
- Bước 3: kiểm tra phân phối — vé quốc tế trong train có đủ không? (đếm mẫu/label)
- Bước 4: giả thuyết "thiếu feature số điểm dừng" → thử thêm feature, đo delta recall trên slice đó
- Quy tắc: sửa lỗi theo impact = (số lỗi) × (giá trị mỗi lỗi), không sửa theo cảm tính
- Sau mỗi vòng: chạy lại confusion matrix, xác nhận pair lỗi đã giảm mà không đẩy lỗi sang chỗ khác

**Câu hỏi follow-up:**
- Nếu lỗi đều dàn đều trên mọi lớp và mọi slice, thì đó là tín hiệu của vấn đề gì?
- Làm sao tự động hóa error analysis bằng embedding clustering khi có 100k lỗi?

**Dấu hiệu đỏ:**
- "Em tăng epochs/đổi optimizer cho toàn model" — nhảy vào fix chung khi lỗi tập trung ở một pair cụ thể
- Chỉ nhìn accuracy tổng thể (0.91) rồi kết luận mô hình ổn, bỏ qua lớp recall 0.6

## Câu hỏi 9 - Metric mismatch & evaluation bug (đánh giá độ khó: 3 sao)

**Câu hỏi:** Mô hình chọn trong offline eval bằng AUC nhưng KPI production là revenue-weighted precision@k. Làm sao bạn thiết kế evaluation để hai bên không mâu thuẫn, và làm sao phát hiện metric đang bị tính sai?

**Tình huống:** Team A tối ưu AUC offline (0.93), triển khai, nhưng KPI business (precision@50 cho top-K khuyến mãi) lại giảm từ 0.21 xuống 0.18. Đồng thời, một kỹ sư khác phát hiện notebook dùng `roc_auc_score` trên xác suất nhưng lại truyền vào hard label (0/1) cho một số experiment — số liệu các experiment không so sánh được với nhau.

**Điểm nhà phỏng vấn mong đợi:**
- Nhận ra metric mismatch: AUC đo ranking toàn bộ ngưỡng, precision@k chỉ quan tâm top-K — tối ưu cái này không tự động cải thiện cái kia
- Chọn metric chính (North star) khớp quyết định kinh doanh; các metric khác là diagnostic
- Kiểm tra tính đúng đắn của metric: input phải là xác suất/scores cho AUC, không phải hard label; average mode đúng (binary vs multiclass); class order đúng
- Thiết kế eval offline mô phỏng đúng production policy (top-K, threshold, budget)
- Phát hiện bug metric: unit test metric, kiểm tra ranh giới (perfect classifier → AUC=1), so sánh với implementation chuẩn

**Gợi ý trả lời:**
- Metric mismatch: `AUC` = probability một positive được xếp trên một negative (toàn bộ ngưỡng); `precision@K` = TP trong top K / K. Với K=50 và 10k item, recall@50 có thể thấp dù AUC cao
- Sửa: tối ưu trực tiếp proxy của KPI — average precision (AP) gần precision@k hơn AUC; hoặc listwise/top-K loss
- Bug check-list:
  - `roc_auc_score(y_true, y_pred_proba)` — không truyền `y_pred` đã threshold
  - Multiclass: `multi_class='ovr'` + truyền full probability matrix
  - Test tham chiếu: perfect scores → 1.0; random scores → ~0.5; đảo ngược label → 1-AUC
- Eval phải "policy-aware": chạy đúng top-K/ threshold sẽ dùng trong production trên holdout theo thời gian
- Chuẩn hóa experiment: cùng split, cùng seed protocol, cùng version metric code (đóng băng metric function)

**Câu hỏi follow-up:**
- Làm sao chứng minh một cách nghiêm túc rằng offline metric có tương quan với KPI online (cần bao nhiêu experiment/điểm dữ liệu)?
- Nếu phải chọn một metric duy nhất cho bài toán recommend với ngân sách hiển thị cố định, bạn chọn gì và tại sao?

**Dấu hiệu đỏ:**
- So sánh AUC 0.93 với 0.91 giữa hai experiment mà không chắc hai con số dùng cùng metric code và cùng split
- "AUC cao thì mọi thứ tốt" — bỏ qua việc KPI business là precision@k và phân phối lỗi khác nhau ở top-K

## Câu hỏi 10 - AUC sụt sau 2 tuần deploy (đánh giá độ khó: 3 sao)

**Câu hỏi:** AUC giảm từ 0.91 xuống 0.84 sau 2 tuần. Bạn điều tra theo thứ tự nào để kết luận được: data drift, concept drift, hay bug pipeline?

**Tình huống:** Mô hình churn được deploy với monitor AUC hằng tuần. Tuần 1: 0.90. Tuần 2: 0.87. Tuần 3: 0.84. Trong cùng khoảng thời gian, team data chuyển source từ hệ thống cũ sang hệ thống mới, và 15% feature `usage_last_30d` bị null (trước đó ~0%). Business không thay đổi sản phẩm.

**Điểm nhà phỏng vấn mong đợi:**
- Ưu tiên loại trừ nguyên nhân kỹ thuật (pipeline/data bug) trước khi kết luận drift — drift "thật" là chẩn đoán cuối cùng
- Phân biệt: data drift (p(X) đổi — có thể thấy từ null rate/distribution), concept drift (p(Y|X) đổi — khó hơn, cần label eventually), pipeline bug (schema/format/unit đổi)
- Dùng điểm mốc: AUC theo từng tuần + null rate 15% trùng thời điểm → correlation, cần experiment xác nhận
- Kỹ thuật: replay production logs qua model, so sánh score distribution, segment-wise AUC (null vs non-null), PSI/KS per feature
- Hành động: rollback/fix data source, thêm data quality gate, retrain nếu drift thật, incident report

**Gợi ý trả lời:**
- Trình tự điều tra (thứ tự quan trọng):
  1. Kiểm tra infra: version model, feature pipeline, schema, unit — có deploy gì mới không? (null 15% là cờ đỏ ngay)
  2. Replay: lấy log 1 tuần, chạy lại feature computation → so với log serving (phát hiện skew/bug)
  3. Slice AUC: AUC trên mẫu không-null vẫn ~0.91 mà AUC tổng = 0.84 → vấn đề ở 15% null, không phải drift toàn cục
  4. Phân phối: PSI per feature; nếu chỉ 1 feature đổi mạnh → nguồn data; nhiều feature đổi dần → drift
  5. Concept drift: chỉ kết luận khi p(Y|X) đổi — cần label với độ trễ; kiểm tra bằng cách train window cũ vs mới
- Công thức PSI: `PSI = Σ (p_i - q_i) · ln(p_i / q_i)` với p = distribution train, q = distribution hiện tại (ngưỡng phổ biến: PSI > 0.2 đổi đáng kể)
- Quy tắc cảnh báo: null rate 0% → 15% trong 2 tuần = incident dữ liệu, không phải "drift tự nhiên"

**Câu hỏi follow-up:**
- Làm sao thiết kế alert để bắt bug pipeline (null rate) trước khi nó kịp phá AUC?
- Nếu xác nhận concept drift thật, bạn retrain theo trigger nào: theo lịch, theo PSI, theo performance decay?

**Dấu hiệu đỏ:**
- Kết luận ngay "data drift rồi, retrain đi" mà không kiểm tra null rate/pipeline — tiền retrain mà bug vẫn còn
- Chỉ theo dõi AUC mà không monitor input health (null rate, schema, distribution) — phát hiện muộn 2 tuần

## Câu hỏi 11 - Gradient explosion & training instability (đánh giá độ khó: 2 sao)

**Câu hỏi:** Loss không NaN nhưng dao động dữ dội và train loss không giảm. Bạn chẩn đoán và ổn định training thế nào?

**Tình huống:** Bạn train LSTM/transformer sequence model, LR 1e-3, không warmup, batch không sort theo length. Loss nhảy qua lại giữa 2.1 và 3.8 trong 100 step đầu, gradient norm thỉnh thoảng chạm 1e4, không hội tụ. Baseline cùng data nhưng LR 1e-4 và warmup 500 step lại ổn định.

**Điểm nhà phỏng vấn mong đợi:**
- Phân biệt gradient explosion (gradient norm phình to, loss dao động) với NaN (đã qua điểm overflow)
- Nguyên nhân phổ biến: LR quá lớn, không warmup, data không sort theo length (padding nhiều → gradient lệch), initialization sai, RNN không clip
- Công cụ: log gradient norm theo step, xem histogram weight/activation, in từng layer nào gradient lớn nhất
- Fix: gradient clipping (`clip_grad_norm_` hoặc clip by value), warmup + cosine/linear decay, giảm LR, sort/bucket theo length, Xavier/He init, layer norm
- Biết rằng clipping là "hạn chế triệu chứng" — vẫn phải tìm vì sao gradient phình (LR, scale dữ liệu, kỹ thuật sequence)

**Gợi ý trả lời:**
- Chẩn đoán: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`; log `grad_norm` trước clip để thấy mức thật
- Nguyên nhân & fix theo thứ tự:
  1. LR + warmup: warmup 5-10% steps đầu, giảm LR 3-10x
  2. Gradient clipping: norm clip 0.5-1.0 (common trong transformer training)
  3. Data: sort theo length + bucketing giảm padding; chuẩn hóa input scale
  4. Architecture: layer norm, residual với scaling, attention scaled by `1/sqrt(d_k)` (đã mặc định trong transformer chuẩn)
  5. Precision: fp16 cần loss scaling
- Kiểm chứng: sau fix, gradient norm ổn định quanh giá trị vừa phải, loss giảm trơn

**Câu hỏi follow-up:**
- Gradient clipping 1.0 có làm model "kẹt" không học được gì từ gradient lớn không? Bạn theo dõi điều gì để biết clipping quá aggressive?
- Tại sao `1/sqrt(d_k)` trong attention lại quan trọng cho ổn định (liên quan đến phương sai của dot product)?

**Dấu hiệu đỏ:**
- "Em tăng clip lên 10 là hết nhấp nháy" — tăng clip che mất vấn đề; phải tìm nguồn gradient lớn
- Bỏ qua warmup vì "mất thời gian" — warmup là biện pháp rẻ nhất cho ổn định LR đầu training

## Câu hỏi 12 - Nguyên tắc debug chung & quy trình (đánh giá độ khó: 3 sao)

**Câu hỏi:** Bạn có 10 ngày để sửa một mô hình đang tệ. Bạn chia thời gian và quy trình debug thế nào để không rơi vào cảnh "thử 20 hyperparameter rồi vẫn sai"?

**Tình huống:** Sau 2 tuần, model mới (fine-tune LLM cho phân loại ticket) vẫn thua baseline rule-based. Sếp yêu cầu bạn nhận việc và ra kết luận trong 10 ngày. Bạn có: log training, tập test 5k sample, và quyền truy cập data pipeline.

**Điểm nhà phỏng vấn mong đợi:**
- Có quy trình có cấu trúc: sanity check baseline → data → label → split/eval → model → hyperparameter (theo thứ tự chi phí tăng dần)
- Bắt đầu bằng "overfit một batch nhỏ": nếu model không overfit được 32 mẫu thì bug code, không phải vấn đề capacity
- Tránh data leakage/evaluation bug trước khi tin bất kỳ con số nào
- Thiết kế experiment có kiểm soát: mỗi lần đổi 1 biến, ghi hypothesis-kết quả, có bảng tracking
- Giao tiếp: báo cáo findings theo giai đoạn, đề xuất nếu 10 ngày không đủ thì scope lại

**Gợi ý trả lời:**
- Quy trình 10 ngày (giả định):
  - Ngày 1: sanity — overfit 32 mẫu được không? metric code có unit test không? split có đúng không?
  - Ngày 2-3: data — label audit (audit 200 mẫu), leakage check từng feature, phân phối train/serve
  - Ngày 4-5: eval — dựng gold set nhỏ, sửa metric mismatch, dựng error analysis baseline
  - Ngày 6-8: model — so với baseline đơn giản (logistic/TF-IDF); nếu đơn giản hơn thắng → data/label là vấn đề
  - Ngày 9-10: tối ưu có mục tiêu + báo cáo findings
- Nguyên tắc: hypothesis-driven, không phải trial-and-error; "simplest model first"; mọi số phải reproduce được bằng script
- Red flags tự hỏi: test set có bị nhìn quá nhiều không? có bao nhiêu experiment chạy trên cùng test set (chọn sai max trên test = overfit test)?
- Deliverable: dù model không kịp, bạn vẫn phải giao được root-cause analysis + plan

**Câu hỏi follow-up:**
- Làm sao tránh "test set overfitting" khi team chạy 50 experiment và chỉ chọn con số tốt nhất trên test?
- Khi nào bạn quyết định "dừng tinh chỉnh model, vấn đề nằm ở dữ liệu"? Dấu hiệu nào đủ mạnh?

**Dấu hiệu đỏ:**
- Ngay ngày đầu "em tăng model size / đổi optimizer xem sao" — nhảy vào cuối quy trình khi vấn đề thường ở data/eval
- Chạy 20 biến thể rồi report best number trên test set mà không giữ một validation protocol cố định
