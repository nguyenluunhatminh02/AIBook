# 03 - Câu hỏi phỏng vấn AI Engineer: Thống kê & Xác suất

Thống kê và xác suất là nền tảng không thể thiếu của mọi AI Engineer, từ việc thiết kế A/B test cho sản phẩm, đánh giá độ tin cậy của mô hình, cho đến hiểu bản chất của các thuật toán học máy. Trong phỏng vấn năm 2026, ứng viên không chỉ cần thuộc công thức mà còn phải biết đặt câu hỏi "tại sao" và giải thích được ý nghĩa thực tiễn của từng con số.

---

## Câu hỏi 1 - Định lý Bayes và ứng dụng trong classification (đánh giá độ khó: 1 sao)

**Câu hỏi:** Phát biểu định lý Bayes và giải thích tại sao nó lại quan trọng trong bài toán phân loại (classification)?

**Tình huống:** Bạn đang xây dựng một hệ thống phát hiện email spam cho công ty. Model Naive Bayes của bạn dự đoán một email có 85% xác suất là spam. Sếp hỏi: "Con số 85% này có ý nghĩa gì? Nó được tính như thế nào?"

**Điểm nhà phỏng vấn mong đợi:**
- Phát biểu đúng công thức: P(A|B) = P(B|A) * P(A) / P(B)
- Giải thích được prior, likelihood, evidence, posterior
- Liên hệ được với Naive Bayes classifier
- Hiểu rằng posterior là xác suất cập nhật sau khi quan sát evidence

**Gợi ý trả lời:**
- Công thức Bayes: P(class|features) = P(features|class) * P(class) / P(features)
- Prior P(class): xác suất ban đầu của mỗi lớp (tỷ lệ spam trong dataset)
- Likelihood P(features|class): xác suất xuất hiện các từ khi biết class
- Evidence P(features): chuẩn hóa để tổng xác suất = 1
- Posterior P(class|features): xác suất cập nhật sau khi thấy features
- Naive Bayes giả định các features độc lập có điều kiện => đơn giản hóa tính toán
- Trong ví dụ: 85% là posterior probability, tức sau khi thấy các từ trong email, xác suất nó là spam

**Câu hỏi follow-up:**
- Tại sao gọi là "Naive"? Giả định độc lập có thực tế không?
- Khi nào Naive Bayes hoạt động tốt dù giả định độc lập bị vi phạm?

**Dấu hiệu đỏ:** Nhầm lẫn P(A|B) với P(B|A), không phân biệt được prior và posterior, không giải thích được ý nghĩa thực tiễn.

---

## Câu hỏi 2 - Confidence Interval vs Prediction Interval (đánh giá độ khó: 2 sao)

**Câu hỏi:** Phân biệt confidence interval và prediction interval. Khi nào dùng cái nào?

**Tình huống:** Bạn xây dựng mô hình dự đoán doanh thu cho chuỗi cửa hàng. Model dự báo doanh thu trung bình tháng sau là 10 tỷ VND với khoảng tin cậy 95% là [9.2, 10.8] tỷ. Giám đốc kinh doanh hỏi: "Vậy chắc chắn doanh thu sẽ nằm trong khoảng này phải không?" Bạn trả lời thế nào?

**Điểm nhà phỏng vấn mong đợi:**
- Phân biệt rõ: CI cho tham số (mean), PI cho giá trị cá nhân
- CI hẹp hơn PI vì PI bao gồm cả variance của error term
- Hiểu rằng CI = 95% không có nghĩa 95% dữ liệu nằm trong khoảng đó
- Giải thích được ý nghĩa đúng của confidence level

**Gợi ý trả lời:**
- Confidence Interval (CI): khoảng ước lượng cho tham số tổng thể (thường là mean)
  - CI 95% cho mean: nếu lặp lại experiment nhiều lần, 95% các CI sẽ chứa true mean
  - Công thức: mean ± t * (s / sqrt(n))
- Prediction Interval (PI): khoảng dự đoán cho một quan sát cá nhân
  - PI rộng hơn CI vì bao gồm cả uncertainty của individual variation
  - Công thức: mean ± t * s * sqrt(1 + 1/n)
- Trong ví dụ: [9.2, 10.8] tỷ là CI cho mean, không phải PI cho doanh thu thực tế
- Doanh thu thực tế có thể nằm ngoài khoảng này do variance của từng cửa hàng
- Câu trả lời đúng: "Không chắc chắn. Khoảng này là cho doanh thu trung bình. Doanh thu thực tế có thể dao động rộng hơn."

**Câu hỏi follow-up:**
- Khi sample size tăng, CI và PI thay đổi thế nào?
- Tại sao PI không bao giờ thu hẹp về 0 dù n rất lớn?

**Dấu hiệu đỏ:** Nhầm lẫn CI và PI, nghĩ rằng CI 95% nghĩa là 95% dữ liệu nằm trong khoảng, không giải thích được ý nghĩa frequentist của confidence level.

---

## Câu hỏi 3 - P-value và Hypothesis Testing (đánh giá độ khó: 2 sao)

**Câu hỏi:** Giải thích p-value cho một người không chuyên về thống kê. P-value < 0.05 có nghĩa là gì?

**Tình huống:** Bạn train hai model A và B trên cùng dataset. Model A có accuracy 87.3%, model B có accuracy 86.9%. Bạn chạy paired t-test và được p-value = 0.03. Team lead hỏi: "Vậy model A tốt hơn model B phải không?" Bạn trả lời thế nào?

**Điểm nhà phỏng vấn mong đợi:**
- Định nghĩa đúng p-value: xác suất quan sát kết quả cực đoan như vậy (hoặc hơn) nếu null hypothesis đúng
- P-value KHÔNG phải là xác suất null hypothesis đúng
- Hiểu significance level alpha = 0.05 là ngưỡng quyết định, không phải "ranh giới ma thuật"
- Biết rằng statistical significance khác practical significance

**Gợi ý trả lời:**
- P-value: nếu thực sự không có khác biệt (H0: accuracy A = accuracy B), xác suất thấy chênh lệch 0.4% hoặc lớn hơn là 3%
- P < 0.05 => bác bỏ H0 ở mức ý nghĩa 5%, kết luận có khác biệt có ý nghĩa thống kê
- Nhưng 0.4% chênh lệch có thể không có ý nghĩa thực tiễn (practical significance)
- Cần xem xét: effect size, confidence interval của difference, business impact
- Câu trả lời đúng: "Có khác biệt về mặt thống kê, nhưng 0.4% có thể không đáng kể trong thực tế. Cần xem xét thêm chi phí, latency, và độ ổn định của model."

**Câu hỏi follow-up:**
- P-value = 0.051 và p-value = 0.049 khác nhau nhiều không?
- Tại sao nhiều nhà nghiên cứu chỉ trích việc dùng p-value = 0.05 làm ngưỡng cứng?

**Dấu hiệu đỏ:** Nói "p-value là xác suất null hypothesis đúng", nghĩ p < 0.05 tự động có nghĩa model tốt hơn, không phân biệt statistical vs practical significance.

---

## Câu hỏi 4 - A/B Testing: Sample Size và Peeking Problem (đánh giá độ khó: 3 sao)

**Câu hỏi:** Bạn cần thiết kế A/B test cho một feature mới. Làm thế nào để tính sample size? Nếu sếp hỏi "Kết quả thế nào rồi?" sau 2 ngày chạy test, bạn trả lời thế nào?

**Tình huống:** Bạn chạy A/B test so sánh conversion rate giữa control (10%) và treatment. Bạn tính sample size cần thiết là 5000 users/group để detect 1% difference với power = 80%, alpha = 0.05. Sau 2 ngày, bạn thấy treatment group có conversion 11.2%, p-value = 0.04. Sếp muốn ship feature ngay. Bạn xử lý thế nào?

**Điểm nhà phỏng vấn mong đợi:**
- Công thức tính sample size cho proportion test
- Hiểu peeking problem: kiểm tra sớm làm tăng Type I error
- Biết các giải pháp: pre-register analysis plan, sequential testing, Bonferroni correction
- Hiểu rằng p-value không valid nếu peek sớm

**Gợi ý trả lời:**
- Công thức sample size cho two-proportion z-test:
  n = (Z_{alpha/2} * sqrt(2*p_bar*(1-p_bar)) + Z_beta * sqrt(p1*(1-p1) + p2*(1-p2)))^2 / (p1 - p2)^2
- Peeking problem: mỗi lần kiểm tra sớm, bạn tăng xác suất false positive
  - Nếu check 5 lần, actual alpha có thể lên đến 14% thay vì 5%
- Giải pháp:
  1. Pre-register: quyết định sample size và analysis plan trước khi chạy
  2. Sequential testing: dùng Wald's sequential probability ratio test (SPRT)
  3. Correction: Bonferroni (alpha/k) hoặc O'Brien-Fleming boundary
- Trong ví dụ: p = 0.04 sau 2 ngày không valid vì chưa đủ sample size
- Câu trả lời đúng: "Chưa thể kết luận. Test chưa đủ sample size, p-value hiện tại không đáng tin. Cần chạy đủ 5000 users/group hoặc dùng sequential testing."

**Câu hỏi follow-up:**
- Sequential testing hoạt động thế nào? Ưu nhược điểm so với fixed-sample test?
- Nếu phải report kết quả cho sếp sau 2 ngày, bạn nói gì?

**Dấu hiệu đỏ:** Không biết peeking problem, nghĩ p-value luôn valid dù check sớm, không biết cách tính sample size.

---

## Câu hỏi 5 - Multiple Comparisons Problem (đánh giá độ khó: 3 sao)

**Câu hỏi:** Bạn test 20 metrics trong A/B test và thấy 1 metric có p-value < 0.05. Kết luận này có đáng tin không? Làm thế nào để xử lý?

**Tình huống:** Bạn chạy A/B test cho một thuật toán recommendation mới. Team đo 20 metrics: CTR, watch time, retention day 1/7/30, engagement score, v.v. Sau 1 tuần, bạn thấy "watch time" tăng 5% với p = 0.02, các metrics khác không significant. Product manager muốn ship vì "watch time tăng có ý nghĩa thống kê". Bạn phản hồi thế nào?

**Điểm nhà phỏng vấn mong đợi:**
- Hiểu multiple comparisons problem: test nhiều lần tăng false positive rate
- Family-wise error rate (FWER) vs False discovery rate (FDR)
- Các phương pháp correction: Bonferroni, Holm-Bonferroni, Benjamini-Hochberg
- Biết khi nào cần correction, khi nào không

**Gợi ý trả lời:**
- Multiple comparisons: nếu test 20 metrics với alpha = 0.05, xác suất có ít nhất 1 false positive là:
  P(ít nhất 1 FP) = 1 - (1 - 0.05)^20 ≈ 64%
- p = 0.02 cho watch time có thể là false positive do random chance
- Các phương pháp correction:
  1. Bonferroni: alpha_new = alpha / m = 0.05 / 20 = 0.0025
     - p = 0.02 > 0.0025 => không significant sau correction
  2. Holm-Bonferroni: step-down procedure, ít bảo thủ hơn Bonferroni
  3. Benjamini-Hochberg (FDR control): phù hợp khi test nhiều metrics
     - Sắp xếp p-values, tìm threshold: p(i) <= (i/m) * alpha
- Câu trả lời đúng: "Chưa thể kết luận. Với 20 metrics, p = 0.02 không significant sau Bonferroni correction (cần p < 0.0025). Cần dùng FDR control hoặc pre-register primary metric."

**Câu hỏi follow-up:**
- Khi nào nên dùng FWER control (Bonferroni) vs FDR control (Benjamini-Hochberg)?
- Nếu phải chọn 1 primary metric trước khi chạy test, bạn chọn metric nào và tại sao?

**Dấu hiệu đỏ:** Không biết multiple comparisons problem, nghĩ p < 0.05 luôn valid, không biết cách correction.

---

## Câu hỏi 6 - Central Limit Theorem (đánh giá độ khó: 1 sao)

**Câu hỏi:** Phát biểu Central Limit Theorem (CLT). Tại sao nó quan trọng trong thống kê và machine learning?

**Tình huống:** Bạn đang phân tích distribution của feature "user session duration" trong dataset. Data rất skewed (right-skewed, median = 5 phút, mean = 15 phút). Junior data scientist hỏi: "Data không normal thế này thì có dùng được statistical tests không?" Bạn trả lời thế nào?

**Điểm nhà phỏng vấn mong đợi:**
- Phát biểu đúng CLT: trung bình mẫu của biến ngẫu nhiên độc lập sẽ hội tụ về normal distribution dù distribution gốc là gì
- Điều kiện: sample size đủ lớn (thường n >= 30), independent observations
- Hiểu rằng CLT áp dụng cho distribution của sample mean, không phải individual data points
- Liên hệ được với confidence interval, hypothesis testing

**Gợi ý trả lời:**
- CLT: Nếu X1, X2, ..., Xn là i.i.d. với mean mu và variance sigma^2, thì:
  sqrt(n) * (X_bar - mu) / sigma -> N(0, 1) khi n -> infinity
- Quan trọng vì:
  - Cho phép dùng z-test, t-test, confidence interval dù data không normal
  - Sample mean sẽ xấp xỉ normal nếu n đủ lớn
  - Là cơ sở của nhiều statistical methods
- Trong ví dụ: session duration skewed, nhưng nếu lấy sample mean của 100 users, distribution của mean sẽ xấp xỉ normal
- Câu trả lời đúng: "Data individual không normal, nhưng nếu sample size đủ lớn (n >= 30), sample mean sẽ xấp xỉ normal nhờ CLT. Vẫn dùng được t-test, confidence interval cho mean."

**Câu hỏi follow-up:**
- CLT có đúng cho mọi distribution không? Distribution nào cần sample size rất lớn?
- Nếu data có heavy tails (ví dụ Cauchy distribution), CLT có áp dụng được không?

**Dấu hiệu đỏ:** Nghĩ CLT nói data gốc phải normal, không phân biệt distribution của individual vs sample mean, không biết điều kiện áp dụng.

---

## Câu hỏi 7 - Distribution Choice trong Modeling (đánh giá độ khó: 2 sao)

**Câu hỏi:** Khi nào dùng Gaussian distribution, khi nào dùng Poisson, khi nào dùng Bernoulli? Cho ví dụ trong machine learning.

**Tình huống:** Bạn xây dựng mô hình dự đoán:
1. Số lần user click vào quảng cáo trong 1 ngày
2. Thời gian user dành để đọc một bài viết
3. Xác suất user mua hàng sau khi xem sản phẩm
Bạn sẽ chọn distribution nào cho mỗi bài toán? Tại sao?

**Điểm nhà phỏng vấn mong đợi:**
- Hiểu đặc điểm của mỗi distribution: discrete/continuous, support, parameters
- Liên hệ được với real-world scenarios
- Biết cách chọn likelihood function trong probabilistic modeling
- Hiểu impact của distribution choice lên model performance

**Gợi ý trả lời:**
- Bernoulli/Binary: biến chỉ có 2 giá trị 0/1
  - Ví dụ: user mua hàng hay không (binary classification)
  - Loss function: Binary Cross-Entropy
- Poisson: đếm số sự kiện xảy ra trong khoảng thời gian/không gian
  - Ví dụ: số click trong 1 ngày, số email nhận được trong 1 giờ
  - Assumption: events độc lập, rate không đổi
  - Nếu variance >> mean: dùng Negative Binomial thay vì Poisson
- Gaussian (Normal): biến liên tục, symmetric
  - Ví dụ: thời gian đọc bài viết (nếu không quá skewed)
  - Regression với Gaussian likelihood => MSE loss
- Trong ví dụ:
  1. Số click: Poisson (count data) hoặc Negative Binomial nếu overdispersed
  2. Thời gian đọc: Gaussian nếu symmetric, Log-Normal nếu right-skewed
  3. Mua hàng: Bernoulli (binary outcome)

**Câu hỏi follow-up:**
- Làm thế nào để kiểm tra data có follow Poisson distribution không?
- Nếu Poisson assumption bị vi phạm (variance >> mean), bạn xử lý thế nào?

**Dấu hiệu đỏ:** Không phân biệt discrete vs continuous distributions, không biết khi nào dùng Poisson, nghĩ mọi biến liên tục đều Gaussian.

---

## Câu hỏi 8 - Monty Hall Problem (đánh giá độ khó: 1 sao)

**Câu hỏi:** Giải thích Monty Hall problem. Tại sao nên đổi cửa?

**Tình huống:** Bạn tham gia gameshow có 3 cửa. Behind 1 cửa là xe, 2 cửa còn lại là dê. Bạn chọn cửa 1. Host (biết cửa nào có xe) mở cửa 3, lộ ra con dê. Host hỏi: "Bạn có muốn đổi sang cửa 2 không?" Đồng nghiệp nói: "Giờ chỉ còn 2 cửa, xác suất 50-50, đổi hay không đều được." Bạn có đồng ý không?

**Điểm nhà phỏng vấn mong đợi:**
- Hiểu đây là conditional probability problem, không phải independent events
- Tính đúng xác suất có điều kiện: P(car|host opens door 3)
- Giải thích được tại sao switching tăng xác suất thắng từ 1/3 lên 2/3
- Biết dùng Bayes theorem để giải

**Gợi ý trả lời:**
- Ban đầu: P(car ở cửa 1) = 1/3, P(car ở cửa 2 hoặc 3) = 2/3
- Host mở cửa 3 (có dê): thông tin mới, nhưng không thay đổi xác suất ban đầu
- Nếu bạn chọn đúng ngay từ đầu (xác suất 1/3): đổi sẽ thua
- Nếu bạn chọn sai ngay từ đầu (xác suất 2/3): đổi sẽ thắng (vì host đã loại bỏ cửa dê còn lại)
- => Đổi cửa: xác suất thắng = 2/3, không đổi: xác suất thắng = 1/3
- Dùng Bayes:
  - P(car ở cửa 2 | host mở cửa 3) = P(host mở cửa 3 | car ở cửa 2) * P(car ở cửa 2) / P(host mở cửa 3)
  - = 1 * (1/3) / (1/2) = 2/3
- Câu trả lời đúng: "Không đồng ý. Đổi cửa tăng xác suất thắng từ 33% lên 67%. Đây là conditional probability, không phải 50-50."

**Câu hỏi follow-up:**
- Nếu có 100 cửa, bạn chọn 1 cửa, host mở 98 cửa dê, bạn có đổi không?
- Monty Hall problem liên hệ thế nào với exploration-exploitation trong reinforcement learning?

**Dấu hiệu đỏ:** Nghĩ xác suất 50-50 sau khi host mở cửa, không hiểu conditional probability, không dùng được Bayes theorem.

---

## Câu hỏi 9 - Base Rate Fallacy (đánh giá độ khó: 2 sao)

**Câu hỏi:** Giải thích base rate fallacy. Cho ví dụ trong y tế hoặc fraud detection.

**Tình huống:** Bạn xây dựng model phát hiện gian lận giao dịch. Dataset có 1% giao dịch là fraud. Model có accuracy 99%, precision 95%, recall 90%. Sếp hỏi: "Model chính xác 99% vậy là tốt rồi phải không?" Bạn trả lời thế nào?

**Điểm nhà phỏng vấn mong đợi:**
- Hiểu base rate fallacy: bỏ qua prior probability (base rate) khi đánh giá evidence
- Tính được posterior probability dùng Bayes theorem
- Hiểu rằng accuracy cao không có nghĩa model tốt nếu class imbalanced
- Biết precision, recall, F1 quan trọng hơn accuracy trong imbalanced datasets

**Gợi ý trả lời:**
- Base rate fallacy: tập trung vào evidence (test result) mà quên prior probability (base rate)
- Ví dụ y tế: bệnh hiếm gặp (1% dân số), test có accuracy 99%
  - Nếu test positive, xác suất thực sự có bệnh không phải 99% mà thấp hơn nhiều
  - Dùng Bayes: P(bệnh|test +) = P(test +|bệnh) * P(bệnh) / P(test +)
  - = 0.99 * 0.01 / (0.99*0.01 + 0.01*0.99) = 0.5 => chỉ 50%
- Trong fraud detection:
  - Base rate: 1% fraud, 99% normal
  - Accuracy 99% có thể chỉ là model dự đoán "normal" cho mọi giao dịch
  - Precision 95%: trong các giao dịch model báo fraud, 95% thực sự là fraud
  - Recall 90%: model bắt được 90% giao dịch fraud
  - F1 = 2 * (0.95 * 0.90) / (0.95 + 0.90) = 0.924
- Câu trả lời đúng: "Accuracy 99% không có nghĩa model tốt. Với class imbalance 1%, cần xem precision, recall, F1. Model có precision 95%, recall 90% là khá tốt, nhưng cần kiểm tra confusion matrix và business impact."

**Câu hỏi follow-up:**
- Tại sao accuracy không phải metric tốt cho imbalanced datasets?
- Khi nào nên dùng precision vs recall? Cho ví dụ trong fraud detection.

**Dấu hiệu đỏ:** Nghĩ accuracy 99% là model tốt, không biết tính posterior probability, không hiểu impact của class imbalance.

---

## Câu hỏi 10 - Statistical Significance vs Practical Significance (đánh giá độ khó: 3 sao)

**Câu hỏi:** Phân biệt statistical significance và practical significance. Cho ví dụ trong A/B testing.

**Tình huống:** Bạn chạy A/B test cho thuật toán recommendation mới. Kết quả: treatment group có CTR tăng 0.1% (từ 10.0% lên 10.1%) với p-value = 0.001. Sample size rất lớn (1 triệu users/group). Product manager muốn ship vì "p-value rất nhỏ, kết quả significant". Bạn có đồng ý không?

**Điểm nhà phỏng vấn mong đợi:**
- Phân biệt rõ: statistical significance (p-value) vs practical significance (effect size)
- Hiểu rằng p-value nhỏ không có nghĩa effect lớn
- Biết tính effect size (Cohen's d, relative difference)
- Xem xét business impact: cost, latency, risk vs benefit

**Gợi ý trả lời:**
- Statistical significance: kết quả không thể giải thích bằng random chance (p < alpha)
- Practical significance: kết quả có ý nghĩa thực tiễn, đáng để action
- Trong ví dụ:
  - p = 0.001 => statistically significant (rất ít khả năng do random)
  - Effect size: 0.1% absolute increase, relative increase = 0.1/10 = 1%
  - Với 1 triệu users, nếu mỗi user mang lại $0.01 revenue, tăng 0.1% CTR = $1000/ngày
  - Nhưng cần xem: chi phí triển khai, latency tăng, risk của algorithm mới
- Effect size metrics:
  - Cohen's d = (mean1 - mean2) / pooled_std
  - Relative difference = (treatment - control) / control
- Câu trả lời đúng: "Statistically significant nhưng cần xem practical significance. 0.1% CTR increase có thể nhỏ về mặt business. Cần tính ROI: revenue increase vs implementation cost, latency, risk. Nếu lợi ích không đáng kể, có thể không worth it."

**Câu hỏi follow-up:**
- Làm thế nào để tránh bị lừa bởi statistical significance với sample size lớn?
- Khi nào một kết quả statistically significant nhưng không practically significant?

**Dấu hiệu đỏ:** Nghĩ p-value nhỏ tự động có nghĩa effect lớn, không tính effect size, không xem xét business impact.

---

## Câu hỏi 11 - Correlation vs Causation (đánh giá độ khó: 2 sao)

**Câu hỏi:** "Correlation does not imply causation" - giải thích câu này và cho ví dụ trong machine learning.

**Tình huống:** Bạn phân tích data và thấy: users dành nhiều thời gian trên app có retention rate cao hơn (correlation = 0.7). Product team đề xuất: "Hãy tăng thời gian user trên app bằng cách thêm nhiều notifications, sẽ tăng retention." Bạn có đồng ý với logic này không?

**Điểm nhà phỏng vấn mong đợi:**
- Hiểu correlation chỉ đo mức độ liên quan, không chứng minh causation
- Biết các khả năng: A gây B, B gây A, confounding variable C gây cả A và B
- Hiểu spurious correlation
- Biết các phương pháp xác định causation: RCT, instrumental variables, difference-in-differences

**Gợi ý trả lời:**
- Correlation = 0.7 chỉ nghĩa là 2 biến di chuyển cùng nhau, không nói gì về direction
- 3 khả năng:
  1. Time on app -> Retention (user spend time => họ gắn bó)
  2. Retention -> Time on app (user gắn bó => spend nhiều time)
  3. Confounding variable: ví dụ user quality, app features tốt => cả time và retention đều cao
- Spurious correlation: ví dụ kinh điển - số phim Nicolas Cage đóng correlate với số người chết do đuối nước (random chance)
- Trong ví dụ: thêm notifications có thể tăng time on app nhưng cũng có thể gây annoyance => giảm retention
- Phương pháp xác định causation:
  1. Randomized Controlled Trial (RCT): randomly assign users to receive more notifications
  2. Instrumental variables: tìm variable chỉ affect time on app, không affect retention trực tiếp
  3. Difference-in-differences: so sánh before/after với control group
- Câu trả lời đúng: "Không đồng ý. Correlation không chứng minh causation. Cần chạy RCT: randomly assign users nhận nhiều notifications, đo retention. Nếu không thể, cần cẩn thận với confounding variables."

**Câu hỏi follow-up:**
- Cho ví dụ spurious correlation trong thực tế.
- Khi nào correlation có thể gợi ý causation?

**Dấu hiệu đỏ:** Nghĩ correlation = causation, không biết confounding variables, không biết phương pháp xác định causation.

---

## Câu hỏi 12 - Probability Brainteaser: Xúc xắc và Conditional Probability (đánh giá độ khó: 1 sao)

**Câu hỏi:** Tung 2 xúc xắc. Biết tổng là 8. Xác suất để một xúc xắc ra mặt 5 là bao nhiêu?

**Tình huống:** Bạn đang phỏng vấn và interviewer hỏi nhanh: "Tung 2 xúc xắc. Tôi cho biết tổng là 8. Vậy xác suất để ít nhất một xúc xắc ra mặt 5 là bao nhiêu?"

**Điểm nhà phỏng vấn mong đợi:**
- Liệt kê đúng sample space có điều kiện
- Tính conditional probability đúng cách
- Không bị lừa bởi intuition sai

**Gợi ý trả lời:**
- Sample space khi tổng = 8: (2,6), (3,5), (4,4), (5,3), (6,2) => 5 outcomes
- Outcomes có ít nhất một mặt 5: (3,5), (5,3) => 2 outcomes
- P(ít nhất một mặt 5 | tổng = 8) = 2/5 = 40%
- Chú ý: (4,4) chỉ đếm 1 lần vì 2 mặt giống nhau
- Nhiều người nhầm: nghĩ P(mặt 5) = 1/6, nhưng đây là conditional probability

**Câu hỏi follow-up:**
- Nếu biết tổng là 7, xác suất để một xúc xắc ra mặt 5 là bao nhiêu?
- Bài toán này liên hệ thế nào với Bertrand's box paradox?

**Dấu hiệu đỏ:** Không liệt kê đúng sample space, nhầm P(mặt 5) = 1/6, không hiểu conditional probability.
