# 01 - Câu hỏi phỏng vấn AI Engineer: ML Fundamentals

ML Fundamentals là lớp nền mà mọi vòng phỏng vấn AI Engineer đều quét qua: nhà tuyển dụng không chỉ kiểm tra bạn có nhớ công thức, mà kiểm tra bạn có biết vì sao mô hình hoạt động (hoặc hỏng) trên dữ liệu thực hay không. Năm 2026, khi phần lớn việc train model đã được đóng gói bằng framework, giá trị thật của một AI Engineer nằm ở khả năng chẩn đoán overfitting, phát hiện data leakage và chọn metric đúng — nên đây gần như luôn là topic mở đầu trong mọi buổi phỏng vấn.

## Câu hỏi 1 - Bias-variance tradeoff là gì? (đánh giá độ khó: 1 sao)

**Câu hỏi:** Giải thích bias-variance tradeoff, và cho ví dụ mô hình nào có bias cao, mô hình nào có variance cao.

**Tình huống:** Bạn được giao baseline cho bài toán dự đoán giá nhà với 200 mẫu dữ liệu. Bạn chạy Linear Regression và nhận RMSE trên train là 85, trên test là 88 — quá tốt. Sau đó bạn thay bằng Decision Tree sâu không giới hạn: RMSE train xuống 0, RMSE test vọt lên 210. Sếp hỏi tại sao cây học giỏi trên train mà tệ trên test.

**Điểm nhà phỏng vấn mong đợi:**
- Phát biểu đúng: tổng sai số = bias² + variance + noise
- Linear Regression (degree thấp) = bias cao, variance thấp; cây không sâu = bias thấp, variance cao
- Ví dụ thực tế từ tình huống: RMSE train 0 vs test 210 là dấu hiệu variance cao
- Biết overfitting = variance cao, underfitting = bias cao
- Liên hệ cách xử lý: tăng dữ liệu, regularization, giảm phức tạp mô hình

**Gợi ý trả lời:**
- **Bias**: sai số hệ thống do mô hình quá đơn giản để nắm được pattern thật — "hypothesis sai từ đầu"
- **Variance**: độ nhạy của mô hình với dữ liệu train cụ thể — đổi một ít dữ liệu là kết quả đổi nhiều
- **Tradeoff**: giảm bias thường tăng variance và ngược lại; tổng tối ưu ở điểm cân bằng (test error hình chữ U khi tăng phức tạp)
- Công thức: `Expected test error = Bias² + Variance + Irreducible noise`
- Phân biệt bằng tín hiệu: train lỗi cao → bias cao; train lỗi thấp, test lỗi cao → variance cao; cả hai cao → mô hình yếu (underfit)

**Câu hỏi follow-up:**
1. Làm sao phân biệt variance cao với data leakage bằng quan sát train/test gap?
2. Khi dữ liệu chỉ có 200 mẫu, bạn ưu tiên kiểm soát bias hay variance? Vì sao?

**Dấu hiệu dở (common wrong answers):**
- Nói "overfitting là bias cao" — sai, overfitting là variance cao
- Trả lời máy móc đúng công thức nhưng không diễn giải được vì sao RMSE train 0 là dấu hiệu variance

## Câu hỏi 2 - Regularization: L1 khác L2 như thế nào? (đánh giá độ khó: 1 sao)

**Câu hỏi:** Phân biệt L1 và L2 regularization. L1 có gì đặc biệt khiến nó được dùng để chọn feature?

**Tình huống:** Bạn có tập dữ liệu tín dụng với 500 feature, trong đó chỉ khoảng 20 feature thực sự hữu ích. Đội muốn một mô hình có thể giải thích được với phía kinh doanh: họ hỏi vì sao không dùng Ridge toàn bộ 500 feature thay vì tìm cách chỉ giữ 20 feature quan trọng.

**Điểm nhà phỏng vấn mong đợi:**
- L1 (Lasso): penalty là tổng trị tuyệt đối — `λΣ|w_i|`, tạo sparse solution (nhiều weight = 0)
- L2 (Ridge): penalty là tổng bình phương — `λΣw_i²`, weight co về gần 0 nhưng không bằng 0
- L1 có thể hoạt động như feature selection; L2 phân bổ weight đều cho các feature tương quan
- Nêu được Elastic Net = kết hợp L1 + L2 khi feature tương quan mạnh
- Liên hệ tình huống: với 500 feature và nhu cầu giải thích, Lasso phù hợp hơn

**Gợi ý trả lời:**
- **L1/Lasso**: hình thoi của vùng constraint → nghiệm nằm ở trục → nhiều `w_i = 0` → **sparse**
- **L2/Ridge**: hình tròn → nghiệm không nằm chính xác trên trục → weight nhỏ nhưng khác 0
- **Feature tương quan**: L1 chọn ngẫu nhiên một trong nhóm tương quan; L2 chia đều cho cả nhóm
- **Elastic Net**: `λ₁Σ|w_i| + λ₂Σw_i²` — dùng khi p >> n hoặc nhiều feature tương quan cao
- Công thức tổng quát: minimize `Loss + λ·penalty`

**Câu hỏi follow-up:**
1. Trong mạng neural, vì sao L2 (weight decay) được dùng phổ biến hơn L1?
2. λ chọn lớn thì sao? Điều gì xảy ra khi λ → 0 và λ → rất lớn?

**Dấu hiệu dở (common wrong answers):**
- Cho rằng L1 làm weight "nhỏ hơn" L2 — thực chất khác biệt cốt lõi là sparsity, không phải độ lớn
- Không phân biệt được Lasso (L1) và Ridge (L2) về mặt hình học

## Câu hỏi 3 - Dropout hoạt động như thế nào? (đánh giá độ khó: 2 sao)

**Câu hỏi:** Giải thích cách Dropout hoạt động trong lúc train và lúc inference. Vì sao nó giúp giảm overfitting? Vì sao phải scaling tỷ lệ khi eval?

**Tình huống:** Mạng MLP của bạn có 12 lớp ẩn, mỗi layer 512 neuron, train được 15 epoch với dropout rate 0.5 thì validation loss bắt đầu tăng (từ 0.41 lên 0.53) trong khi train loss vẫn giảm (từ 0.12 xuống 0.08). Team quyết định thêm early stopping, nhưng một đồng nghiệp cho rằng nguyên nhân là dropout 0.5 quá mạnh. Bạn phải giải thích cho intern vì sao tín hiệu này là overfitting (regularization chưa đủ), không phải underfitting.

**Điểm nhà phỏng vấn mong đợi:**
- Train: mỗi lần forward, "tắt" ngẫu nhiên tỷ lệ p neuron (thường p = 0.5 ở hidden layer)
- Hiệu ứng: ensemble các subnet nhỏ, giảm việc neuron phụ thuộc lẫn nhau (co-adaptation)
- Inference: không dropout, hoặc dùng inverted dropout (chia 1-p lúc train) để giá trị kỳ vọng giữ nguyên
- Đọc được tín hiệu tình huống: train loss 0.08 vs val loss 0.53 → overfitting (regularization chưa đủ) — train loss giảm mạnh trong khi val loss tăng nghĩa là mô hình ghi nhớ train, không phải học tổng quát; underfitting sẽ thấy train loss cao và không giảm
- Biết dropout kết hợp với data augmentation, weight decay là stack regularization phổ biến

**Gợi ý trả lời:**
- **Train**: với xác suất p, đặt activation = 0; neuron "sống sót" được huấn luyện độc lập hơn → không dựa vào một neuron cụ thể
- **Inverted dropout** (phổ biến): lúc train chia output của layer nhánh sống với `(1-p)`, lúc eval giữ nguyên → không cần scale riêng
- **Tại sao giảm overfitting**: mỗi batch học một subnet khác nhau → tổng thể giống ensemble → variance giảm
- **Tín hiệu overfitting**: val loss tăng trong khi train loss giảm = mô hình ghi nhớ dữ liệu train thay vì tổng quát; tăng regularization (dropout/weight decay), tăng dữ liệu hoặc dùng early stopping — không nên hạ dropout
- **Lưu ý**: dropout thường tắt ở tầng output; chỉ hạ p khi train loss còn cao (mô hình chưa học được train) — với train loss 0.08 như tình huống, vấn đề không nằm ở dropout quá mạnh

**Câu hỏi follow-up:**
1. Dropout khác gì so với ensemble 10 mô hình riêng biệt về chi phí train và inference?
2. Với mô hình RNN/Transformer, dropout được áp dụng ở đâu (attention heads, feed-forward, embeddings)?

**Dấu hiệu dở (common wrong answers):**
- Nói "lúc inference vẫn dropout để giữ tính ngẫu nhiên" — sai, inference phải deterministic
- Không giải thích được cơ chế ensemble ẩn hay tại sao giá trị kỳ vọng được giữ

## Câu hỏi 4 - Cross-validation nên dùng khi nào? (đánh giá độ khó: 2 sao)

**Câu hỏi:** Khi nào dùng k-fold cross-validation, khi nào chỉ cần train/val/test một lần? Bạn chọn k bằng bao nhiêu và vì sao?

**Tình huống:** Bạn có 8.000 mẫu dữ liệu y tế để huấn luyện mô hình phân loại. Team đang tranh luận: một nhóm muốn chỉ tách 70/15/15 rồi train một lần cho nhanh; nhóm kia muốn 5-fold CV vì kết quả trên một split duy nhất "nhìn may mắn". Cross-validation 5-fold mất 40 phút mỗi lần chạy thử hyperparameter, và bạn cần thử khoảng 30 tổ hợp.

**Điểm nhà phỏng vấn mong đợi:**
- CV dùng khi: dữ liệu vừa phải, cần ước lượng ổn định, chọn hyperparameter, tránh kết quả phụ thuộc một split
- Train/test split đơn giản đủ khi: dữ liệu rất lớn, hoặc đã có test set giữ kín cuối cùng
- k phổ biến: 5 hoặc 10 (tradeoff độ ổn định vs chi phí); stratified CV cho bài toán classification mất cân bằng
- Hiểu vấn đề chi phí: 30 tổ hợp × 40 phút mỗi lần chạy (mỗi lần chạy đã gồm 5-fold) = 1.200 phút ≈ 20 giờ — bài toán phải tối ưu (giảm search space, successive halving)
- Biết test set cuối cùng chỉ được mở đúng một lần

**Gợi ý trả lời:**
- **Mục tiêu CV**: ước lượng variance của phép đo hiệu năng, không để một split "tai nạn" quyết định
- **k nhỏ (2-3)**: train nhiều dữ liệu hơn mỗi fold nhưng ước lượng bias cao; **k lớn (10, LOO)**: ước lượng ổn định hơn nhưng train ít hơn và tốn gấp k lần
- **Thực hành**: 5-fold là default hợp lý; giữ test set ngoài CV; random seed cố định để tái lập
- **Chi phí**: 30 config × 40 phút mỗi config (đã gồm 5 fold) = 1.200 phút ≈ 20 giờ — cân nhắc Bayesian optimization / random search thay vì grid exhaustive
- **Đặc thù**: time series dùng time-series split (không xáo trộn); dữ liệu grouped (nhiều mẫu cùng bệnh nhân) dùng GroupKFold

**Câu hỏi follow-up:**
1. Nếu mỗi bệnh nhân có 5 mẫu trong dữ liệu, random KFold sẽ gây vấn đề gì và sửa thế nào?
2. Sau khi dùng CV để chọn mô hình, tại sao vẫn cần một test set tách riêng?

**Dấu hiệu dở (common wrong answers):**
- "CV dùng để tăng độ chính xác của mô hình" — sai, CV ước lượng hiệu năng, không làm mô hình tốt hơn
- Chọn k=100 vì "càng nhiều fold càng chính xác" mà không cân nhắc chi phí và bias

## Câu hỏi 5 - Stratified split giải quyết vấn đề gì? (đánh giá độ khó: 2 sao)

**Câu hỏi:** Stratified split là gì? Áp dụng trong tình huống nào? Stratified KFold khác KFold thường ra sao?

**Tình huống:** Bài toán gian lận thẻ tín dụng: 100.000 giao dịch, chỉ 0.6% là gian lận (600 giao dịch gian lận). Bạn tách train/test 80/20 bằng cách shuffle thường, kiểm tra lại thì test set chỉ có 78 giao dịch gian lận thay vì khoảng 120 như kỳ vọng. Train một mô hình, test accuracy = 99.4% nhưng team phát hiện mô hình gần như không dự đoán được gian lận nào.

**Điểm nhà phỏng vấn mong đợi:**
- Stratified split giữ tỷ lệ class trong từng subset giống tỷ lệ gốc
- Vấn đề trong tình huống: split thường làm biến động tỷ lệ positive class → ước lượng recall/precision không ổn định
- Hiểu rằng accuracy 99.4% vô nghĩa với imbalance (mô hình chỉ đoán "không gian lận")
- Biết StratifiedKFold trong sklearn: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Liên hệ tới câu hỏi metric ở câu 7-8: stratification là hàng phòng thủ đầu tiên, metric là hàng phòng thủ thứ hai

**Gợi ý trả lời:**
- **Cơ chế**: chia từng class theo tỷ lệ cố định vào từng fold/split thay vì shuffle tự do
- **Khi cần**: classification mất cân bằng, dataset vừa phải; đặc biệt khi positive class hiếm (fraud, chẩn đoán bệnh)
- **Công thức kỳ vọng**: với tỷ lệ positive π, test size n → kỳ vọng positive ≈ `n·π`, độ lệch chuẩn ≈ `√(n·π·(1-π))` — split thường có thể lệch vài độ lệch chuẩn
- **Không cần**: regression (dùng split thường / time split), hoặc khi mỗi class quá ít mẫu để chia (dùng stratify nhưng cần đủ mẫu)
- **Thực hành**: áp dụng stratify cho cả train/val/test và cho từng fold của CV

**Câu hỏi follow-up:**
1. Dataset có 42 positive samples, bạn muốn 5-fold CV — stratified có đủ mẫu cho mỗi fold không? Bỏ gì nếu không đủ?
2. Với bài toán multiclass 10 lớp, stratify hoạt động thế nào nếu lớp nhỏ nhất chỉ có 15 mẫu?

**Dấu hiệu dở (common wrong answers):**
- Nói stratified dùng cho regression để "chia đều giá trị y" — sai, stratify dành cho classification theo nhãn
- Chọn accuracy làm chỉ số chính trên bài toán imbalance mà không liên hệ gì tới split

## Câu hỏi 6 - Nhận diện data leakage (kịch bản chi tiết) (đánh giá độ khó: 2 sao)

**Câu hỏi:** Data leakage là gì? Bạn kiểm tra dữ liệu của mình để tìm leakage bằng cách nào? Cho ví dụ cụ thể.

**Tình huống:** Mô hình dự đoán khách hàng sẽ hủy đăng ký (churn) đạt AUC = 0.93 trên validation. Ba tuần sau khi deploy, AUC thực tế ngoài production chỉ còn 0.81, và đội phân tích phát hiện feature `days_since_last_login` có giá trị null ở 15% khách hàng online — vì một số người chưa bao giờ đăng nhập. Khi kiểm tra code, bạn thấy target "khách hàng hủy trong 30 ngày" được tính từ log hủy, trong khi một feature lại được tính bằng cách đếm số lần khách hàng gọi hotline trong 30 ngày đó.

**Điểm nhà phỏng vấn mong đợi:**
- Định nghĩa: information từ ngoài tập huấn luyện (hoặc từ tương lai) "rò" vào features → train/val cao bất thường
- Nhận diện pattern trong tình huống: feature đếm hotline trong cùng cửa sổ 30 ngày với target = leakage
- Biết các loại leakage phổ biến: target leakage, time leakage, train-test contamination qua preprocessing, group leakage
- Kế hoạch kiểm tra: soi timeline feature vs target, fit scaler/encoder trên train, kiểm tra correlation bất thường với target
- Liên hệ gap 0.93 → 0.81: độ lệch giữa offline metric và online metric

**Gợi ý trả lời:**
- **Target leakage**: feature được tính từ thông tin chỉ có sau khi nhãn xảy ra (ví dụ: `cancellation_fee_waived` chỉ tồn tại khi khách đã hủy)
- **Time leakage**: shuffle dữ liệu thời gian, dùng dữ liệu tương lai để dự đoán quá khứ (cần time-based split)
- **Preprocessing leakage**: fit StandardScaler/Imputer/feature selection trên toàn bộ dữ liệu trước khi split — phải fit trên train rồi transform val/test
- **Group leakage**: cùng khách hàng/hospital xuất hiện ở cả train và test qua nhiều bản ghi
- **Cách tìm**: vẽ timeline mỗi feature so với nhãn; nhìn feature có AUC đơn lẻ "quá tốt"; re-run pipeline với split thời gian nghiêm ngặt
- **Trong tình huống**: feature hotline trong cùng cửa sổ 30 ngày — sửa bằng cách chỉ dùng log trước thời điểm dự đoán (point-in-time correctness)

**Câu hỏi follow-up:**
1. Bạn fit `OneHotEncoder` trên toàn bộ dataset trước khi tách train/test — có phải leakage không? Vì sao?
2. Làm sao chứng minh trước với sếp rằng AUC 0.93 là ảo, trước khi có data production thật?

**Dấu hiệu dở (common wrong answers):**
- "Leakage chỉ xảy ra khi dùng dữ liệu test trong khi train" — hiểu hẹp, bỏ sót target/time leakage
- Phát hiện xong rồi dừng, không nêu quy trình prevent (fit trên train, point-in-time feature store, pipeline đơn nhất)

## Câu hỏi 7 - Precision, Recall, F1: chọn metric nào? (đánh giá độ khó: 2 sao)

**Câu hỏi:** Cho ma trận nhầm lẫn với TP=40, FP=10, FN=60, TN=890. Tính precision, recall, F1. Với bài toán nào bạn chọn metric nào?

**Tình huống:** Mô hình phát hiện email spam của công ty: trên 1.000 email, mô hình dự đoán 50 email là spam, trong đó 40 đúng, 10 email quan trọng bị chặn nhầm; 60 email spam bị lọt vào hộp thư. Giám đốc hỏi: "Accuracy của mô hình là bao nhiêu, có ổn không?" — và sau đó hỏi "tại sao lại không dùng accuracy?"

**Điểm nhà phỏng vấn mong đợi:**
- Tính đúng: Precision = 40/50 = 0.80, Recall = 40/100 = 0.40, F1 = 2·0.8·0.4/(0.8+0.4) ≈ 0.533
- Accuracy = (40+890)/1000 = 0.93 — nhưng con số này vẫn che giấu 60 spam bị lọt
- Giải thích tradeoff P/R theo chi phí: FP = chặn nhầm email quan trọng, FN = spam vào hộp
- Nêu được khi nào ưu tiên precision (anti-spam aggressive, thông báo push), khi nào ưu tiên recall (chẩn đoán bệnh, fraud)
- Công thức F1 và điều kiện F1 không đúng trung bình precision/recall khi phân phối lệch

**Gợi ý trả lời:**
- `Precision = TP/(TP+FP)` — "trong những cái mô hình báo là positive, bao nhiêu đúng"
- `Recall = TP/(TP+FN)` — "trong tất cả positive thật, mô hình bắt được bao nhiêu"
- `F1 = 2·P·R/(P+R)` — harmonic mean, cân bằng hai phía; khi P và R lệch mạnh, F1 bị kéo về giá trị thấp hơn
- **Accuracy = (TP+TN)/total** vô nghĩa khi base rate thấp (mô hình đoán toàn negative đã được 90% accuracy)
- Chọn theo chi phí lỗi: FN tốn tiền (missed fraud) → ưu tiên recall; FP tốn trải nghiệm (blocking legit email) → ưu tiên precision
- Có thể dùng `Fβ` với β>1 để nghiêng recall, β<1 để nghiêng precision

**Câu hỏi follow-up:**
1. Với base rate 0.6%, mô hình dự đoán mọi thứ là positive có precision = 0.006, recall = 1.0 — F1 bao nhiêu? Điều này nói gì về F1 trên dữ liệu imbalance cực đoan?
2. Nếu chi phí FP = 10.000đ, chi phí FN = 1.000.000đ, bạn đặt ngưỡng quyết định ở đâu?

**Dấu hiệu dở (common wrong answers):**
- Đưa accuracy 0.93 làm câu trả lời chính mà không chỉ ra 60 FN bị bỏ qua
- Tính recall = 40/50 (nhầm với precision) hoặc dùng sai mẫu số

## Câu hỏi 8 - AUC-ROC vs PR-AUC: dùng cái nào? (đánh giá độ khó: 3 sao)

**Câu hỏi:** ROC-AUC và Precision-Recall AUC khác nhau thế nào? Khi nào PR-AUC phản ánh đúng hơn ROC-AUC? Ngưỡng quyết định đặt từ đâu?

**Tình huống:** Modelfraud đạt ROC-AUC = 0.91 trên test. Đội rất mừng. Nhưng khi vẽ PR curve, average precision chỉ = 0.34, và khi đặt ngưỡng để giữ precision ≥ 0.5 thì recall chỉ còn 0.22 — nghĩa là chỉ bắt được 22% giao dịch gian lận dù "AUC 0.91" nghe rất ấn tượng. Base rate gian lận là 1%.

**Điểm nhà phỏng vấn mong đợi:**
- ROC-AUC đo khả năng phân biệt positive/negative qua các ngưỡng; với imbalance, FPR nền nhỏ nên ROC vẫn "đẹp" dù precision thật tệ
- PR-AUC (Average Precision) tập trung vào positive class, chịu ảnh hưởng trực tiếp của base rate
- Diễn giải tình huống: AUC 0.91 nhưng AP 0.34 là tín hiệu imbalance khiến ROC-AUC "tự chúc mừng mình"
- Biết chọn ngưỡng theo business constraint (ví dụ: capacity đội soát giao dịch, tỷ lệ FP chấp nhận được), không phải theo Youden J mặc định
- Nêu được mối liên hệ: recall/precision tại mỗi ngưỡng; precision phụ thuộc prevalence

**Gợi ý trả lời:**
- **ROC-AUC** = xác suất mô hình chấm điểm một positive cao hơn một negative (tương đương Mann-Whitney U); robust với đổi threshold nhưng **mơ hồ với imbalance**
- **PR-AUC**: precision trên trục y, recall trên trục x; baseline của random classifier = base rate (với base 1%, random AP ≈ 0.01)
- **Khi nào dùng ROC**: class balance khá, quan tâm ranking tổng thể hai chiều
- **Khi nào dùng PR**: positive hiếm (fraud, disease, click), quan tâm chất lượng positive được dự báo
- **Chọn ngưỡng**: từ ràng buộc kinh doanh — `cost = C_FP·FP + C_FN·FN`; hoặc đặt recall target rồi tìm ngưỡng cho precision phù hợp
- Trong tình huống: nếu cần bắt ≥ 60% fraud, đọc recall 0.6 trên PR curve, xem precision tại đó còn bao nhiêu → tính số false alarm đội phải xử lý

**Câu hỏi follow-up:**
1. ROC-AUC = 0.91 có nghĩa mô hình chấm điểm positive cao hơn negative 91% thời gian — giải thích tại sao con số này vẫn không nói gì về precision?
2. Bạn trình bày kết quả fraud model cho PM: một slide nên vẽ gì thay vì chỉ đưa một con số AUC?

**Dấu hiệu dở (common wrong answers):**
- "AUC càng cao càng tốt, 0.91 là tốt" — không kiểm chứng với base rate và ngưỡng vận hành
- Không biết PR baseline bằng base rate, nên không đặt AP 0.34 vào perspective

## Câu hỏi 9 - Kỹ thuật feature engineering thiết yếu (đánh giá độ khó: 2 sao)

**Câu hỏi:** Bạn thường làm những gì với dữ liệu thô trước khi đưa vào mô hình? Cho ví dụ feature engineering cho bài toán chuỗi thời gian và cho bài toán categorical.

**Tình huống:** Dữ liệu giao dịch bán lẻ: mỗi dòng có `customer_id`, `timestamp`, `category`, `amount`, `store_id`. Mô hình dự đoán khách có mua lại trong 30 ngày tới. Baseline chỉ dùng `amount` và one-hot `category`, AUC = 0.68. Sau khi thêm 6 feature hành vi tổng hợp theo customer (tổng chi tiêu 90 ngày, số lần mua, khoảng cách trung bình giữa các lần mua, độ đa dạng category...), AUC lên 0.79 mà không đổi mô hình.

**Điểm nhà phỏng vấn mong đợi:**
- Nêu được quy trình: EDA → missing value → loại feature rò rỉ/tương lai → encoding → scaling → feature mới
- Với chuỗi thời gian: aggregate theo cửa sổ (rolling mean, recency/frequency/monetary), lag feature, tránh dùng tương lai
- Với categorical: one-hot (low cardinality), target/frequency encoding (high cardinality), giữ unseen category
- Đọc được tình huống: feature hành vi theo customer là đòn bẩy lớn nhất (0.68 → 0.79)
- Nhắc lại: mọi aggregate phải point-in-time (tính đến thời điểm dự đoán, không tính cả future)

**Gợi ý trả lời:**
- **Numerics**: log-transform skewed (`log1p`), binning có chủ đích, interaction feature (`price × discount_rate`)
- **Datetime**: ngày trong tuần, giờ, ngày lễ, `recency` = ngày hiện tại − ngày mua gần nhất
- **Categorical**: frequency encoding `count(x)/N` khi high cardinality; target encoding phải làm trong CV (mean target encoding thô = leakage)
- **Missing**: thêm cột indicator `is_missing` trước khi impute — giá trị "thiếu" thường mang tín hiệu
- **Scaling**: cần cho model tuyến tính / SVM / mạng neural; tree-based thường không cần
- **RFM** (Recency, Frequency, Monetary) là feature bundle kinh điển cho bài toán bán lẻ/churn
- **Kiểm tra**: feature importance / permutation importance để xác nhận feature mới thực sự hữu ích

**Câu hỏi follow-up:**
1. Target encoding cho `store_id` (5.000 cửa hàng) — làm sao tránh leakage khi tính mean target?
2. Làm sao biết feature `avg_basket_size_90d` đang mang thông tin tương lai (future leakage)?

**Dấu hiệu dở (common wrong answers):**
- Liệt kê một loạt kỹ thuật mà không gắn với loại dữ liệu / bài toán cụ thể
- Dùng target encoding trên toàn bộ data rồi mới split — vô tình tạo leakage (xem câu 6)

## Câu hỏi 10 - Chọn mô hình: tuyến tính, cây, hay ensemble? (đánh giá độ khó: 2 sao)

**Câu hỏi:** Khi nào chọn Linear Regression/Logistic Regression, khi nào chọn Decision Tree, khi nào chọn Random Forest/XGBoost? Tiêu chí nào quyết định?

**Tình huống:** Ba bài toán cần giải quyết trong cùng sprint: (A) dự đoán giá nhà với 50 feature đã được kỹ sư xử lý kỹ và cần mô hình giải thích được; (B) phân loại khách hàng churn với 200 feature hỗn hợp (text embedding + categorical), độ ưu tiên là chỉ số ngay, không quá quan tâm interpret; (C) dự đoán chuỗi thời gian lượng truy cập với dữ liệu 3 năm, yêu cầu dự báo 7 ngày tới và tính được latency dưới 20ms/request.

**Điểm nhà phỏng vấn mong đợi:**
- (A) → mô hình tuyến tính (hoặc Elastic Net): interpretable, feature đã engineering, n= vừa, quan hệ gần tuyến tính
- (B) → gradient boosting (XGBoost/LightGBM): xử lý feature mixed, thường mạnh nhất trên bảng data dạng tabular
- (C) → mô hình chuỗi thời gian (ARIMA/Prophet/Temporal Fusion Transformer) thay vì ensemble tabular; latency tính riêng
- Nêu tiêu chí: kích thước dữ liệu, kiểu feature, yêu cầu interpretability, latency, chi phí train
- Biết giới hạn của tree: extrapolation kém (không dự báo vượt range đã thấy), cần nhiều dữ liệu để ổn định

**Gợi ý trả lời:**
- **Tuyến tính (Linear/Logistic, Ridge, Lasso)**: dữ liệu nhỏ-vừa, feature đã làm sạch, cần giải thích coefficient, latency cực thấp, quan hệ gần tuyến tính; dễ bị miss interaction nếu không tự tạo feature
- **Cây đơn (Decision Tree)**: dễ hiểu, chia rule cho nghiệp vụ; variance cao nếu không giới hạn chiều sâu
- **Random Forest**: bagging → giảm variance, ít tune, ổn định, không extrapolate
- **Gradient Boosting (XGBoost/LightGBM/CatBoost)**: mặc định cho tabular structured; CatBoost tốt với categorical nhiều; tune cẩn thận tránh overfit (learning rate, max_depth, n_estimators + early stopping)
- **Khi cân nhắc neural**: dữ liệu rất lớn, dữ liệu phi cấu trúc (image/text), hoặc đã có pretrained model
- **Latency**: linear inference O(p); tree ensemble O(n_trees × depth); neural network O(params) nhưng có thể batch — chọn theo SLA
- **Extrapolation**: cây và ensemble cây không ngoại suy tốt → chuỗi thời gian tăng dài hạn cần mô hình phù hợp

**Câu hỏi follow-up:**
1. Với bài (A), nếu thêm 5.000 feature thô một-hot không lọc, mô hình tuyến tính còn phù hợp không? Bạn đổi gì?
2. LightGBM nhanh hơn XGBoost ở điểm nào, và đổi đó có thể gây overfit với dữ liệu nhỏ không?

**Dấu hiệu dở (common wrong answers):**
- "XGBoost luôn thắng" — không cân nhắc interpretability, latency, extrapolation, size of data
- Chọn ensemble cho bài (C) chuỗi thời gian mà không để ý cây không extrapolate

## Câu hỏi 11 - Kịch bản chẩn đoán: train 99%, production rớt (đánh giá độ khó: 3 sao)

**Câu hỏi:** Bạn làm gì trong 24 giờ đầu khi mô hình online rớt mạnh so với offline? Liệt kê quy trình chẩn đoán.

**Tình huống:** Mô hình gợi ý sản phẩm được train trên 12 tháng dữ liệu, offline AUC = 0.95, deploy ngày 15/11. Ngày 29/11, dashboard cho thấy click-through rate giảm từ 4.2% xuống 2.8% (giảm ~33%). Log cho thấy 15% request có feature `user_segment` = "unknown" (trước đó gần như 0%), và pipeline feature mới nhất được "fix" 10 ngày trước — khi đó kỹ sư thêm một join với bảng khuyến mãi bằng customer_id, vô tình đổi sang join full outer và làm lệch mapping segment.

**Điểm nhà phỏng vấn mong đợi:**
- Trình tự có kiểm soát: (1) roll back / switch sang mô hình cũ nếu có, (2) cô lập outage, (3) so sánh phân phối feature offline vs online
- Nhận diện distribution shift qua dấu hiệu cụ thể: 15% `user_segment=unknown` là tín hiệu feature pipeline hỏng, không phải model hỏng
- Phân biệt model degradation vs data/pipeline bug vs concept drift
- Nêu cách đo: PSI / KS test trên từng feature so với baseline train, so sánh missing rate, cardinality, range
- Có kế hoạch: alerting trên feature stats, canary deploy, giữ model version + feature version song song

**Gợi ý trả lời:**
- **Mục tiêu đầu tiên**: giảm thiểu thiệt hại kinh doanh — rollback về mô hình trước hoặc fallback rule-based, không ngồi tune model giữa incident
- **Cô lập**: model version nào, feature pipeline version nào, từ thời điểm nào metric đổi; kiểm tra thay đổi 10 ngày trước (change management)
- **So sánh phân phối**: với mỗi feature, tính missing rate, % unseen category, mean/std, PSI so với train — 15% unknown là red flag
- **Phân loại nguyên nhân**:
  - *Data/pipeline bug*: đổi join, đổi timezone, đổi schema — sửa pipeline, không blame model
  - *Covariate shift*: `P(X)` đổi (user mix thay đổi) — recalibrate, retrain với dữ liệu mới
  - *Concept drift*: `P(y|X)` đổi — cần retrain định kỳ, monitoring theo nhãn
- **Ngăn lại**: data validation gate trước khi train (Great Expectations-style), feature monitoring dashboard, shadow/canary deploy, circuit breaker khi OOD rate > ngưỡng
- **Trong tình huống**: fix full outer join → khôi phục mapping segment, replay feature, validate lại, rồi mới đánh giá lại CTR

**Câu hỏi follow-up:**
1. Bạn làm gì nếu sau khi rollback, CTR vẫn thấp — tức pipeline feature vẫn hỏng ở nhánh hiện tại?
2. Thiết kế alert cho feature `user_segment`: ngưỡng nào (unknown rate bao nhiêu %) thì cảnh báo, và tránh alert fatigue ra sao?

**Dấu hiệu dở (common wrong answers):**
- "Train lại model ngay với dữ liệu mới" — bỏ qua chẩn đoán, có thể mask bug pipeline và làm mất bằng chứng
- Không có bước rollback/cô lập, chỉ nói chung chung "kiểm tra data"

## Câu hỏi 12 - Thiết kế nghiệm thu trước khi deploy mô hình (đánh giá độ khó: 3 sao)

**Câu hỏi:** Mô hình offline đạt metric tốt. Bạn thiết kế bước nghiệm thu (validation/gating) trước khi cho lên production như thế nào? Những tiêu chí nào phải pass?

**Tình huống:** Đội muốn đưa mô hình chấm điểm tín dụng mới (ROC-AUC = 0.88, tốt hơn baseline 0.84) vào production. Trước đó có một bài học: model trước đạt AUC cao nhưng khi chạy shadow 2 tuần, tỷ lệ dự báo positive tăng gấp 3 lần so với kỳ vọng business, khiến đội duyệt hồ sơ bị quá tải, và 8% hồ sơ có score ở ngưỡng ngoài khoảng train (out-of-range). Bạn là người chịu trách nhiệm đề xuất quy trình gate trước go-live.

**Điểm nhà phỏng vấn mong đợi:**
- Gate đa lớp: offline metric + fairness/bias + stability + business simulation + canary/shadow
- Nhận diện vấn đề trong tình huống: AUC tăng không đảm bảo calibration và phân phối score phù hợp capacity
- Nêu tiêu chí cụ thể: calibration (Brier, reliability curve), score distribution so với train, OOD rate, latency/p99, cost simulation
- Shadow deploy rồi canary % traffic, có rollback plan và owner on-call
- Có ngưỡng pass rõ ràng (ví dụ: AUC ≥ baseline + margin, PSI < 0.1, p99 latency < 100ms) — không phải "cảm thấy ổn"

**Gợi ý trả lời:**
- **Gate 1 — Offline**: metric chính + các metric phụ; kiểm tra trên split đúng (time-based cho bài toán có thời gian); so sánh với baseline bằng cùng protocol
- **Gate 2 — Calibration & phân phối**: reliability diagram, Brier score; so sánh distribution score với train (PSI/KS); kiểm tra % điểm ngoài khoảng đã thấy
- **Gate 3 - Fairness/bias** (nếu ứng dụng nhạy cảm): metric theo nhóm dân tộc/giới/địa phương, ngưỡng bất bình đẳng đã thống nhất
- **Gate 4 — Simulation nghiệp vụ**: với ngưỡng duyệt, ước lượng volume positive → so với capacity (trong tình huống: gấp 3 lần = fail gate dù AUC cao)
- **Gate 5 — Shadow mode**: chạy song song không ảnh hưởng user, so sánh prediction thật với hành vi; rồi canary 1-5% traffic
- **Gate 6 — Vận hành**: latency p50/p99, error rate, feature missing rate, có fallback, có dashboard và alert
- **Rollback**: một lệnh, model registry version hóa, không overwrite model đang chạy

**Câu hỏi follow-up:**
1. Nếu fairness check cho thấy tỷ lệ approve nhóm A = 65%, nhóm B = 48% — bạn báo cáo và xử lý thế nào để không "đánh đổi" accuracy bừa bãi?
2. Sau go-live, bạn theo dõi tín hiệu nào trong 7 ngày đầu để quyết định giữ hay rollback?

**Dấu hiệu dở (common wrong answers):**
- "AUC cao hơn baseline là đủ để deploy" — bỏ calibration, phân phối score, capacity, latency
- Không có kế hoạch rollback và không phân biệt shadow vs canary
