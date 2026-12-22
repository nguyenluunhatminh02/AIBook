# Lịch Drill Phỏng Vấn 4 Tuần — AI Engineer

> **Mục tiêu:** chuẩn bị đầy đủ cho vòng phỏng vấn AI Engineer (junior → senior) trong 4 tuần, dùng tài nguyên sẵn có trong repo AIBook.
> **Ngôn ngữ:** tiếng Việt (có dấu đầy đủ), thuật ngữ kỹ thuật giữ nguyên tiếng Anh.
> **Thời lượng:** ~2,5–3 giờ/ngày × 6 ngày/tuần (Chủ nhật = ôn nhẹ / nghỉ).

---

## 📋 Bảng điều hướng nhanh

| Tuần | Chủ đề | File câu hỏi chính | Lesson AIBook chính |
|---|---|---|---|
| [Tuần 1](#tuần-1--ml-fundamentals--coding) | ML Fundamentals + Coding | `ai_engineer_interview/01`, `07` | Chương 2–9 |
| [Tuần 2](#tuần-2--deep-learning--system-design) | Deep Learning + System Design | `ai_engineer_interview/02`, `05` | Chương 10–16 |
| [Tuần 3](#tuần-3--mlops--llm--rag) | MLOps + LLM/RAG | `ai_engineer_interview/06`, `04`, `09` | Chương 19 + `handsonllm/` |
| [Tuần 4](#tuần-4--behavioral--mock-interviews) | Behavioral + Mock interviews | `ai_engineer_interview/08`, `10` | Tổng hợp |

**Bộ câu hỏi phỏng vấn** (`ai_engineer_interview/` — 10 file, 116 câu, mỗi câu có tình huống, điểm mong đợi, follow-up, dấu hiệu đỏ):

| File | Chủ đề | Số câu |
|---|---|---|
| `01_ml_fundamentals.md` | bias-variance, regularization, CV, metrics, leakage | 12 |
| `02_deep_learning.md` | optimizers, normalization, transformer, attention | 12 |
| `03_statistics_probability.md` | Bayes, A/B testing, p-value, brainteasers | 12 |
| `04_llm_rag.md` | embeddings, RAG pipeline, fine-tune vs RAG | 10 |
| `05_ai_system_design.md` | recsys, chatbot scale, latency/cost budget | 11 |
| `06_mlops.md` | serving, drift, canary, CI/CD cho ML | 11 |
| `07_coding_algorithms.md` | Python, SQL, top-k, merge intervals, AUC | 12 |
| `08_scenario_behavioral.md` | production incident, Goodhart, ethical dilemma (STAR) | 12 |
| `09_agentic_ai.md` | function calling, MCP, multi-agent, guardrails | 12 |
| `10_model_debugging.md` | leakage, train/serve skew, error analysis | 12 |

---

## ⏱ Khung giờ đề xuất mỗi ngày (mặc định 2,5–3 giờ)

```
┌─────────────────────────────────────────────────────────┐
│ 07:00–08:00  ☀ Ôn nhanh (flashcard: công thức, thuật ngữ)│
│ 12:00–13:00  🍚 Đọc lý thuyết / lesson (trong giờ nghỉ)  │
│ 19:00–21:00  🌙 Khối chính: coding / mock / practice      │
│ 21:00–21:30  📝 Ghi lại "mistake log" + đánh giá 1–5 sao │
└─────────────────────────────────────────────────────────┘
```

**Quy tắc vàng:**
1. **Mỗi ngày bắt đầu bằng việc trả lời to** ít nhất 2 câu từ `ai_engineer_interview/` — không nhìn gợi ý, tự chấm theo "Điểm nhà phỏng vấn mong đợi".
2. **Mistake log** ghi vào 1 file duy nhất: câu nào sai, sai vì thiếu ý nào, khi nào ôn lại (spaced repetition: +1 ngày, +3 ngày, +7 ngày).
3. **Không đọc passive:** mọi lesson HTML đều phải chạy lại code tương ứng (`.py` / notebook) hoặc giải thích được tại sao số liệu ra vậy.

---

## Tuần 1 — ML Fundamentals + Coding

**Mục tiêu cuối tuần:** trả lời trôi chảy 12/12 câu `01_ml_fundamentals.md` + 12/12 câu `07_coding_algorithms.md`; giải được 4–6 bài NeetCode trong 45 phút/bài.

### Ngày 1 (Thứ 2) — Bias-variance, Regularization, Evaluation

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | Đọc `ai_engineer_interview/01_ml_fundamentals.md` Câu 1–4 (bias-variance, L1/L2, cross-validation, metrics). Tự trả lời to trước khi đọc gợi ý. |
| Trưa | 40' | Lesson: `chapter4_complete/lessons/lesson_4_4_regularization/` + `lesson_4_5_early_stopping_bias_variance/` — giải thích được tại sao test error hình chữ U. |
| Tối | 90' | Coding: NeetCode `neetcode-250/01-arrays-and-hashing` (2 bài Easy + 1 Medium). Sau đó làm Câu 1–2 file `07_coding_algorithms.md` (mutable default, generator vs list). |
| Ghi | 20' | Mistake log + tự chấm 1–5 sao mỗi câu đã trả lời. |

**File phải mở:**
- `/home/kronosss2002/Desktop/AIBook/ai_engineer_interview/01_ml_fundamentals.md`
- `/home/kronosss2002/Desktop/AIBook/chapter4_complete/lessons/lesson_4_4_regularization/` (Ridge/Lasso/Elastic Net)
- `/home/kronosss2002/Desktop/AIBook/neetcode-250/01-arrays-and-hashing/`

### Ngày 2 (Thứ 3) — Phân loại & Performance Measures

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | `01_ml_fundamentals.md` Câu 5–8 (data leakage, train/test split, feature scaling, metric chọn). |
| Trưa | 40' | Lesson: `chapter3_complete/lessons/lesson_3_2_performance/` (precision/recall/F1/ROC/confusion matrix) + `lesson_3_3_multiclass/` (error analysis MNIST). |
| Tối | 90' | Coding: NeetCode `02-two-pointers` + `03-sliding-window` (mỗi topic 1 Easy + 1 Medium). Làm Câu 4–5 `07_coding_algorithms.md` (SQL window function, GROUP BY HAVING). |
| Ghi | 20' | Mistake log. |

**Ví dụ thực hành:** bài toán fraud detection với 0.1% positive — tự giải thích vì sao accuracy vô nghĩa, vì sao PR-AUC > ROC-AUC, và chọn threshold theo business cost.

### Ngày 3 (Thứ 4) — Linear Models, Gradient Descent, SVM

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | Ôn công thức: Normal Equation, Batch/SGD/Mini-batch GD, soft margin SVM. Trả lời to: "vì sao SVM chỉ phụ thuộc vào support vectors?" |
| Trưa | 40' | Lesson: `chapter4_complete/lessons/lesson_4_1/` (Linear Regression), `lesson_4_2_gradient_descent/` — chạy lại code, đối chiếu output. |
| Tối | 90' | SVM: `chapter5_complete/` — `lesson_5_2_hard_soft_margin`, `lesson_5_3_nonlinear_svm`, `lesson_5_5_under_the_hood` (kernel trick, dual form — mức senior). Coding: `04-stack` + `05-binary-search`. |
| Ghi | 20' | Mistake log. |

**Câu hỏi tự kiểm:** giải thích được margin, kernel trick, và tại sao SVM không sợ high dimension nhưng có thể overfit với C lớn.

### Ngày 4 (Thứ 5) — Trees, Ensemble, Unsupervised

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | Đọc `01_ml_fundamentals.md` Câu 9–12 (chọn model, ensemble, dimensionality reduction, clustering khi nào). |
| Trưa | 40' | Trees: `chapter6_1/interactive_lesson_6_1.html` (Decision Tree) + `chapter6_2/` (CART). Ensemble: `chapter7_1/` (voting), `chapter7_2/` (bagging/pasting). |
| Tối | 90' | Chạy `standalone_scripts/lesson_7_10_stacking.py` (stacking) và `standalone_scripts/lesson_9_2_kmeans_from_scratch.py` — giải thích từng bước. Coding: `16-intervals` (merge intervals — Câu 7 `07_coding_algorithms.md`). |
| Ghi | 20' | Mistake log. |

**Bài tập miệng:** "Random Forest khác Decision Tree như thế nào? Bagging giảm variance bằng cách nào?" — trả lời trong 2 phút không nhìn tài liệu.

### Ngày 5 (Thứ 6) — Thống kê & A/B Testing

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | Đọc `ai_engineer_interview/03_statistics_probability.md` toàn bộ 12 câu (Bayes, p-value, sample size, brainteasers). Đây là file phụ cho Week 1. |
| Trưa | 40' | Lesson: `chapter3_complete/lessons/lesson_3_1_binary/` — tính tay precision/recall từ confusion matrix; ôn lại `lesson_4_6_logistic_regression`. |
| Tối | 90' | Coding: NeetCode `13-1d-dynamic-programming` (2 Easy) + làm Câu 6, 9, 11 `07_coding_algorithms.md` (top-k, vectorization numpy, pseudocode AUC). |
| Ghi | 20' | Mistake log. |

**Bài tập thực hành:** tính tay sample size cho A/B test với baseline conversion 5%, MDE 0.5%, α=0.05, power=80% — đối chiếu với Câu 10 `08_scenario_behavioral.md`.

### Ngày 6 (Thứ 7) — Drill tổng hợp Week 1 (Mock kỹ thuật)

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | Ôn toàn bộ mistake log Week 1. Đọc lại các câu đã chấm < 4 sao. |
| Tối | 120' | **Mock 1:** 60' hỏi đáp ML fundamentals (tự hỏi hoặc nhờ bạn/bot — dùng format câu hỏi trong `01` + `03`), 60' giải 2 bài NeetCode trung bình dưới áp lực 30' mỗi bài (chọn `07-trees` hoặc `11-graphs`). |
| Ghi | 30' | Tự đánh giá: điểm tổng Week 1 /10, ghi 3 điểm yếu cần ôn ở Week 4. |

**Checkpoint đạt:** trả lời đúng ≥ 9/12 câu `01_ml_fundamentals.md` mà không nhìn gợi ý; giải đúng ≥ 1 trong 2 bài NeetCode trong 30'.

### Chủ nhật Week 1 — Ôn nhẹ
Đọc `ai_engineer_interview/README.md` (cấu trúc series), lướt `05_ai_system_design.md` Câu 1–2 để "mở não" cho tuần sau. Nghỉ hoàn toàn nếu đã đạt checkpoint.

---

## Tuần 2 — Deep Learning + System Design

**Mục tiêu cuối tuần:** trả lời ≥ 9/12 câu `02_deep_learning.md` + thiết kế trôi chảy ≥ 7/11 câu `05_ai_system_design.md` (mỗi bài 15–20 phút, có capacity estimate bằng số).

### Ngày 7 (Thứ 2) — Neural Network fundamentals & Backprop

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | `02_deep_learning.md` Câu 1, 5, 6 (SGD/Momentum/Adam/AdamW, Dropout, weight initialization He/Xavier). |
| Trưa | 40' | Lesson: `chapter10_ann_keras_code/` — `interactive_lesson_10_1.html` (Neurons, Perceptron & Backprop) + code `00_neurons_perceptron_backprop_numpy.py`. |
| Tối | 90' | Code: `03_fashion_mnist_sequential_classifier.py` rồi `06_subclassing_api_wide_deep.py` trong cùng chapter. Sau đó làm Câu 1–3 `05_ai_system_design.md` (real-time vs batch, ước lượng chatbot, recsys end-to-end). |
| Ghi | 20' | Mistake log. |

**Ví dụ phải thuộc:** tính tay forward 1 hidden layer 2 neuron — biết shape từng ma trận, biết vì sao cần non-linearity (ReLU).

### Ngày 8 (Thứ 3) — Training tricks: Norm, LR schedule, Gradient

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | `02_deep_learning.md` Câu 2–4 (warmup/cosine/cyclical LR, vanishing/exploding gradient, BatchNorm vs LayerNorm). |
| Trưa | 40' | Lesson: `chapter11_training_deep_neural_networks_code/` — `02_batch_normalization_and_gradient_clipping.py` + `06_learning_rate_schedules_and_finder.py`. |
| Tối | 90' | Chạy `05_faster_optimizers_comparison.py` — đối chiếu kết quả optimizer. Làm Câu 9 (`loss NaN`), Câu 11 (batch size, gradient accumulation) từ `02_deep_learning.md`. Coding: `06-linked-list` (1–2 bài). |
| Ghi | 20' | Mistake log. |

**Câu hỏi phỏng vấn mẫu:** "Loss NaN sau 100 bước — bạn kiểm tra gì trước?" → checklist: lr quá lớn → gradient explosion → check `tf.debugging.check_numerics` → giảm lr / clip gradient → check data null.

### Ngày 9 (Thứ 4) — CNN & Computer Vision

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | Ôn: convolution output shape, pooling, receptive field, transfer learning. |
| Trưa | 40' | Lesson: `chapter14_deep_computer_vision_code/` — `interactive_lesson_14_1.html` (CNN tensor shapes) + `01_convolution_filters_feature_maps.py`. |
| Tối | 90' | Chạy `05_resnet34_from_scratch.py` hoặc `07_transfer_learning_xception_flowers.py` (chọn 1). Làm Câu 4–5 `05_ai_system_design.md` (chatbot scale, content moderation). Coding: `07-trees` (1 Easy + 1 Medium). |
| Ghi | 20' | Mistake log. |

**Capacity estimate mẫu (Câu 2 `05`):** ước lượng QPS, số token/request, GPU serving latency — bắt buộc ra **con số cụ thể**, không nói chung chung.

### Ngày 10 (Thứ 5) — Sequence Models, Attention, Transformer

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | `02_deep_learning.md` Câu 7, 8, 12 (self-attention O(n²), positional encoding, RNN/LSTM vs transformer). |
| Trưa | 40' | Lesson: `chapter16_nlp_rnns_attention_code/` — chạy `07_attention_mechanisms_numpy.py` (tính tay Q·K^T/√d) + đọc lesson "Transformer Components & Positional Encoding" (`interactive_lesson_16_12.html` — xem `lesson_16_12.yaml` để xác nhận tên). |
| Tối | 90' | Lesson tiếp: `06_rnn_attention_translation.py` hoặc fine-tune DistilBERT (`interactive_lesson_16_14.html`, "16.14 Fine-tune DistilBERT on IMDb"). Làm Câu 6–8 `05_ai_system_design.md` (LLM chatbot scale, refresh embedding pipeline, capacity 10M DAU). Coding: `11-graphs` (BFS/DFS — nối Câu 8 `07_coding_algorithms.md`). |
| Ghi | 20' | Mistake log. |

**Bài tập tính tay:** attention score cho sequence length 4, embedding dim 2 — tính Q·K^T/√d, softmax — phải tự làm được mà không nhìn.

### Ngày 11 (Thứ 6) — System Design drill thuần (no coding)

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | Đọc lại `05_ai_system_design.md` Câu 9–11 (fraud architecture, cache diagnosis, fallback strategy). |
| Trưa | 30' | Ôn diagram: client → API gateway → feature store → model server → monitoring. |
| Tối | 120' | **Mock 2:** thiết kế 2 bài bất kỳ từ `05` trong 20' mỗi bài, nói to toàn bộ: requirement → capacity estimate → high-level design → deep dive → tradeoff → monitoring. Bài 1: "Thiết kế LLM chatbot cho 10M DAU". Bài 2: "Chẩn đoán cache hit rate giảm mà chất lượng đầu ra vẫn tốt". |
| Ghi | 30' | Tự chấm theo "Điểm nhà phỏng vấn mong đợi"; ghi 3 khoảng trống. |

**Checkpoint đạt:** mỗi bài design có ít nhất 1 con số capacity (QPS, latency budget, GPU count) và 1 tradeoff được nêu rõ.

### Chủ nhật Week 2 — Ôn nhẹ
Lướt `06_mlops.md` Câu 1–3 để mở đường cho tuần sau.

---

## Tuần 3 — MLOps + LLM/RAG

**Mục tiêu cuối tuần:** trả lời ≥ 8/11 câu `06_mlops.md`, ≥ 8/10 câu `04_llm_rag.md`, ≥ 7/12 câu `09_agentic_ai.md`.

### Ngày 12 (Thứ 2) — Serving & Deployment

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | `06_mlops.md` Câu 1–4 (batch vs online serving, model registry, reproducibility, dynamic batching). |
| Trưa | 40' | Lesson: `chapter19_training_deploying_tensorflow_at_scale_code/` — `interactive_lesson_19_1.html` (Train MNIST & Export SavedModel) → `19_5` (REST client) → `19_6` (gRPC client). |
| Tối | 90' | Làm `19_7` (Version Rollout & Rollback) — diễn tập: "model v2 lỗi, rollback trong 5 phút". Làm Câu 5–6 `06_mlops.md` (canary vs blue-green, CI/CD cho ML). Coding: ôn lại 1 bài NeetCode yếu nhất Week 1. |
| Ghi | 20' | Mistake log. |

**File chi tiết:** `/home/kronosss2002/Desktop/AIBook/chapter19_training_deploying_tensorflow_at_scale_code/lesson_19_{1,5,6,7}.yaml` (title tương ứng ở mỗi file).

### Ngày 13 (Thứ 3) — Drift, Feature Store, A/B Test

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | `06_mlops.md` Câu 7–9 (feature store, sample size A/B, data vs concept drift) + `10_model_debugging.md` Câu 10 (AUC sụt sau 2 tuần). |
| Trưa | 40' | Lesson: `chapter19_.../` — `interactive_lesson_19_10.html` (GPU Benchmark) + `19_11` (MirroredStrategy) cho phần tối ưu training/serving. |
| Tối | 90' | Làm Câu 10–11 `06_mlops.md` (GPU utilization, vLLM production). Coding: `pattern-cheatsheet.html` trong `neetcode-250/` — ôn 3 patterns mình yếu. |
| Ghi | 20' | Mistake log. |

**Bài tập tính tay:** PSI = Σ(p−q)·ln(p/q) trên 3 bin — tính tay cho phân phối trước/sau drift; ngưỡng PSI > 0.2.

### Ngày 14 (Thứ 4) — LLM & RAG pipeline

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | `04_llm_rag.md` Câu 1–5 (tokenization, temperature/top-p, embeddings & vector DB, chunking, RAG pipeline). |
| Trưa | 40' | Lesson: `handsonllm/chapter8_llm_complete/` (Semantic Search & RAG) — đọc `README.md` + `EXERCISES.md`, chạy 1 notebook chính. |
| Tối | 90' | Lesson: `handsonllm/chapter10_llm_complete/` (Text Embedding Models) — hiểu embedding space. Làm Câu 6–8 `04_llm_rag.md` (đánh giá RAG, fine-tune vs RAG, hallucination). |
| Ghi | 20' | Mistake log. |

**Ví dụ cụ thể chunking:** tài liệu 100 trang, chunk 512 tokens, overlap 64 — giải thích tradeoff: chunk lớn → context đầy nhưng noise; chunk nhỏ → mất ngữ cảnh. Đưa số liệu cụ thể theo tình huống trong câu hỏi.

### Ngày 15 (Thứ 5) — Fine-tuning, Cost/Latency, Prompt Injection

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | `04_llm_rag.md` Câu 9–10 (chi phí/latency, prompt injection) + `09_agentic_ai.md` Câu 1–4 (khi nào không dùng agent, function calling, MCP, memory). |
| Trưa | 40' | Lesson: `handsonllm/chapter11_llm_complete/` (Fine-Tuning Representation Models) + `chapter12` (Fine-Tuning Generation Models) — đọc `EXERCISES.md`, chạy 1 script offline. |
| Tối | 90' | Làm Câu 5–7 `09_agentic_ai.md` (multi-agent, chi phí vòng lặp agent, trajectory eval). Coding: `13-1d-dynamic-programming` còn dở + 1 bài `10-heap-priority-queue` (top-k — nối với Câu 6 `07`). |
| Ghi | 20' | Mistake log. |

**So sánh phải nói được:** Prompt engineering (0 GPU, nhanh, không chắc) vs Fine-tuning (cần data + GPU, ổn định style/knowledge) vs RAG (knowledge cập nhật, kiểm soát nguồn) — nêu scenario chọn từng cái.

### Ngày 16 (Thứ 6) — Agentic AI + Mock MLOps/RAG

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | `09_agentic_ai.md` Câu 8–12 (guardrails, human-in-the-loop, agent vs RAG, debug vòng lặp vô hạn, chấm điểm agent). |
| Trưa | 30' | Ôn `10_model_debugging.md` Câu 3–5 (train/serve skew, target leakage, temporal leakage) — nối Week 1 với Week 3. |
| Tối | 120' | **Mock 3:** 60' MLOps (hỏi 4 câu ngẫu nhiên từ `06`), 60' RAG/LLM (4 câu từ `04` + `09`). Nói to, bấm giờ 5' mỗi câu, chấm theo checklist. |
| Ghi | 30' | Tổng điểm Week 3 /10; đánh dấu câu nào < 3 sao để ôn lại trong Week 4. |

**Checkpoint đạt:** ≥ 8/11 `06`, ≥ 8/10 `04`, ≥ 7/12 `09` khi trả lời không nhìn gợi ý.

### Chủ nhật Week 3 — Ôn nhẹ
Đọc `08_scenario_behavioral.md` phần mở đầu; chuẩn bị 3–4 STAR story cá nhân (xem Week 4).

---

## Tuần 4 — Behavioral + Mock Interviews

**Mục tiêu cuối tuần:** trả lời trôi chảy ≥ 9/12 câu `08_scenario_behavioral.md`; qua 2–3 vòng mock đầy đủ (ML coding + system design + behavioral) với điểm ≥ 7/10 mỗi vòng.

### Ngày 17 (Thứ 2) — STAR stories & Ownership

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | `08_scenario_behavioral.md` Câu 6–9 (deadline tradeoff, xung đột kỹ thuật, ownership sự cố production, data privacy). |
| Trưa | 40' | Viết 3 STAR story cá nhân (hoặc dự án học tập): (1) sự cố mình sở hữu & fix, (2) xung đột kỹ thuật & cách giải quyết, (3) tradeoff chất lượng vs tiến độ. Mỗi story ≤ 2 phút nói to. |
| Tối | 90' | Làm Câu 1–3 `08` (debug accuracy sụt, Goodhart, labeler disagreement) — trả lời to, bấm giờ 5'/câu. Coding nhẹ: 1 bài Easy NeetCode để giữ phom. |
| Ghi | 20' | Ghi lại câu trả lời nào còn vòng vo → cắt còn 3 ý chính. |

### Ngày 18 (Thứ 3) — Ethics, Stakeholder, Gray Areas

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | `08_scenario_behavioral.md` Câu 4–5, 10–12 (yêu cầu "làm đẹp" số liệu, ethical bias đang deploy, A/B sample size, cắt chi phí inference, quy trình khi model gây hại). |
| Trưa | 40' | Ôn lại `05_ai_system_design.md` Câu 11 (fallback) — nối sang "khi hệ thống AI gặp sự cố, giao tiếp stakeholder thế nào". |
| Tối | 90' | Drill: với mỗi câu ethical/stakeholder, trả lời theo khung **(1) sự thật số liệu (2) rủi ro (3) phương án (4) quyết định & escalation**. Làm lại 3 câu `10_model_debugging.md` mình sai ở các mock trước. |
| Ghi | 20' | Mistake log cuối: tổng hợp các "dấu hiệu đỏ" hay mắc nhất. |

### Ngày 19 (Thứ 4) — Mock Interview #4: Coding + Debugging

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | Ôn `07_coding_algorithms.md` Câu 9–12 (numpy vectorization, debug metric sai, pseudocode AUC, F1 + threshold). |
| Tối | 120' | **Mock 4 (coding round):** 60' — 2 bài NeetCode Medium (chủ đề yếu nhất: thường là `11-graphs` hoặc `13/14-dp`), 30' mỗi bài, có nói to cách tiếp cận trước khi code. 60' — debug session: lấy 1 snippet sai trong `07` Câu 10 hoặc `10` Câu 9, tìm bug trong 20', giải thích root cause. |
| Ghi | 30' | Chấm: đúng bài? giao tiếp rõ? time complexity nói được? |

### Ngày 20 (Thứ 5) — Mock Interview #5: System Design + ML

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | Ôn chéo: `05` Câu 8 (capacity 10M DAU) + `04` Câu 9 (chi phí/latency LLM) + `06` Câu 5 (canary vs blue-green). |
| Trưa | 30' | Chuẩn bị whiteboard/diagram tool (Excalidraw, giấy, hoặc text-based). |
| Tối | 120' | **Mock 5 (design round):** 1 bài LLM/RAG system (20' — ví dụ "hệ thống RAG cho support ticket, 50k ticket/ngày") + 1 bài ML platform (20' — "pipeline training + serving + monitoring cho fraud model"), 40' phần deep dive & câu hỏi follow-up (tự đặt câu hỏi follow-up theo phong cách file `05`), 40' phần trả lời `02` Câu 9–11 (NaN loss, batch size, DL vs classic ML). |
| Ghi | 30' | Chấm theo tiêu chí: requirement → estimate → design → tradeoff → monitoring — thiếu ý nào? |

### Ngày 21 (Thứ 6) — Mock Interview #6: Full loop (Behavioral + tổng hợp)

| Khối | Thời gian | Hoạt động |
|---|---|---|
| Sáng | 60' | Đọc lại toàn bộ mistake log 4 tuần; chọn ra 10 câu "hay bị sai nhất" — trả lời lại 1 lần. |
| Tối | 150' | **Mock 6 (full loop):** 30' behavioral (3 câu STAR từ `08`, bấm giờ 4'/câu), 45' ML/DL grill (8 câu trộn `01`+`02`+`10`, 5'/câu), 45' system design 1 bài ngẫu nhiên từ `05`, 30' coding 1 bài Medium. Nếu có bạn/bot mock: nhờ họ chấm theo "Điểm nhà phỏng vấn mong đợi". |
| Ghi | 30' | Chấm tổng: điểm vòng phỏng vấn /10. Viết 1 paragraph: "3 điều mình sẽ nói ở phần 'weakness' và cách mình đang khắc phục". |

### Chủ nhật Week 4 — Trưng bày & nghỉ
- In/ghim 1 trang "cheat sheet": công thức chính (bias-variance, PSI, sample size, attention, capacity estimate) + 3 STAR story + 5 điểm yếu & cách khắc phục.
- Nghỉ hoàn toàn trước phỏng vấn thật. Không học nặng trong 24 giờ cuối.

---

## 📊 Bảng theo dõi tiến độ (tick vào khi hoàn thành)

| Ngày | Chủ đề | Đã làm | Tự chấm /5 |
|---|---|---|---|
| 1 | Bias-variance + Arrays | ☐ | |
| 2 | Performance measures + Two pointers | ☐ | |
| 3 | Linear models + SVM | ☐ | |
| 4 | Trees + Ensemble + Intervals | ☐ | |
| 5 | Thống kê/A/B + DP | ☐ | |
| 6 | **Mock 1** (ML + coding) | ☐ | |
| 7 | NN/Backprop + Design Câu 1–3 | ☐ | |
| 8 | Training tricks (Norm, LR) | ☐ | |
| 9 | CNN + Design Câu 4–5 | ☐ | |
| 10 | Attention/Transformer + Design Câu 6–8 | ☐ | |
| 11 | **Mock 2** (system design) | ☐ | |
| 12 | Serving + Rollout/Rollback | ☐ | |
| 13 | Drift + Feature store + GPU | ☐ | |
| 14 | RAG pipeline + Embeddings | ☐ | |
| 15 | Fine-tune + Cost + Agentic | ☐ | |
| 16 | **Mock 3** (MLOps + RAG) | ☐ | |
| 17 | STAR stories | ☐ | |
| 18 | Ethics + Stakeholder | ☐ | |
| 19 | **Mock 4** (coding + debug) | ☐ | |
| 20 | **Mock 5** (design + ML) | ☐ | |
| 21 | **Mock 6** (full loop) | ☐ | |

**Điểm checkpoint bắt buộc (không đạt → kéo dài tuần đó thêm 2–3 ngày, không nhảy cóc):**

- Week 1: ≥ 9/12 câu `01` + ≥ 9/12 câu `07`
- Week 2: ≥ 9/12 câu `02` + ≥ 7/11 câu `05` (mỗi bài design có số liệu)
- Week 3: ≥ 8/11 câu `06` + ≥ 8/10 câu `04` + ≥ 7/12 câu `09`
- Week 4: ≥ 9/12 câu `08` + ≥ 7/10 điểm mỗi vòng mock

---

## 🧰 Phụ lục: kho tài nguyên theo chủ đề

### ML Fundamentals (Week 1)
```
ai_engineer_interview/01_ml_fundamentals.md      — 12 câu hỏi nền tảng
ai_engineer_interview/03_statistics_probability.md — thống kê & A/B
chapter2_complete/lessons/lesson_2_1/            — end-to-end ML project
chapter3_complete/lessons/lesson_3_{1..4}/       — classification & metrics
chapter4_complete/lessons/lesson_4_{1..7}/       — GD, regularization, logistic
chapter5_complete/                                — SVM (hard/soft margin, kernel)
chapter6_*/                                       — Decision Tree, CART
chapter7_*/                                       — Voting, bagging, stacking
chapter9_*/                                       — K-Means, GMM, clustering
standalone_scripts/lesson_9_2_kmeans_from_scratch.py
standalone_scripts/lesson_7_10_stacking.py
```

### Coding (cả 4 tuần)
```
neetcode-250/index.html                           — trang chủ, chọn topic
neetcode-250/pattern-cheatsheet.html              — 17 algorithm patterns
ai_engineer_interview/07_coding_algorithms.md     — 12 câu Python/SQL/AUC
```

### Deep Learning + System Design (Week 2)
```
ai_engineer_interview/02_deep_learning.md
ai_engineer_interview/05_ai_system_design.md
chapter10_ann_keras_code/                         — Keras, backprop, Sequential/Functional
chapter11_training_deep_neural_networks_code/     — BatchNorm, LR schedules, optimizers
chapter14_deep_computer_vision_code/              — CNN, ResNet, transfer learning
chapter16_nlp_rnns_attention_code/                — attention, transformer, DistilBERT
```

### MLOps + LLM/RAG (Week 3)
```
ai_engineer_interview/06_mlops.md
ai_engineer_interview/04_llm_rag.md
ai_engineer_interview/09_agentic_ai.md
chapter19_training_deploying_tensorflow_at_scale_code/
  lesson_19_1..7.yaml  — SavedModel, TF Serving, rollout/rollback
  lesson_19_8..9.yaml  — TFLite quantization
  lesson_10..12.yaml    — GPU benchmark, distributed strategies
  lesson_19_13..21.yaml — Vertex AI training/serving/HPO
handsonllm/chapter8_llm_complete/   — Semantic Search & RAG
handsonllm/chapter10_llm_complete/  — Text Embedding Models
handsonllm/chapter11_llm_complete/  — Fine-tuning representation
handsonllm/chapter12_llm_complete/  — Fine-tuning generation
```

### Behavioral + Debugging (Week 4)
```
ai_engineer_interview/08_scenario_behavioral.md
ai_engineer_interview/10_model_debugging.md
```

---

## 💡 Mẹo luyện phỏng vấn

1. **Nói to, bấm giờ, ghi âm:** trả lời behavioral mà không nói to = chưa luyện. Nghe lại 1 lần/tuần để cắt câu vòng vo.
2. **Mọi câu design phải ra con số:** "nhiều người dùng" là dấu hiệu đỏ; "10M DAU → ~120 QPS peak × 3 → cần 4 replica" là dấu hiệu xanh.
3. **Chuẩn bị câu hỏi ngược:** cuối mỗi vòng mock, hỏi "team hiện measure chất lượng model bằng metric gì?" — thể hiện ownership.
4. **Dấu hiệu đỏ cần tự soát mỗi ngày** (từ các file `ai_engineer_interview`): nói "overfitting = bias cao", trả lời máy đúng công thức nhưng không diễn giải được vì sao, design không có monitoring, ethical câu hỏi né tránh escalation.
5. **Nếu thiếu thời gian:** ưu tiên theo thứ tự `01 → 07 → 05 → 02 → 06 → 04 → 08` — đây là thứ tự tần suất phỏng vấn thực tế.

---

*Tài liệu tạo cho repo AIBook. Mọi file đường dẫn tính từ gốc `/home/kronosss2002/Desktop/AIBook/`.*
