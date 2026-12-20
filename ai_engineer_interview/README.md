# Series câu hỏi phỏng vấn AI Engineer

10 file, **116 câu hỏi** — mỗi câu kèm **tình huống cụ thể**, điểm nhà phỏng vấn mong đợi, gợi ý trả lời, câu follow-up và dấu hiệu đỏ. Đã qua verify adversarial (công thức, số liệu được recompute).

## Danh mục

| # | File | Chủ đề | Số câu |
|---|---|---|---|
| 1 | [01_ml_fundamentals.md](01_ml_fundamentals.md) | ML Fundamentals — bias-variance, regularization, cross-validation, metrics, data leakage | 12 |
| 2 | [02_deep_learning.md](02_deep_learning.md) | Deep Learning — optimizers, normalization, transformer, attention O(n²) | 12 |
| 3 | [03_statistics_probability.md](03_statistics_probability.md) | Thống kê & Xác suất — Bayes, A/B testing, p-value, brainteasers | 12 |
| 4 | [04_llm_rag.md](04_llm_rag.md) | LLM & RAG — embeddings, RAG pipeline, fine-tune vs RAG, hallucination | 10 |
| 5 | [05_ai_system_design.md](05_ai_system_design.md) | Thiết kế hệ thống AI — recsys, chatbot scale, latency/cost budget | 11 |
| 6 | [06_mlops.md](06_mlops.md) | MLOps & Triển khai — serving, drift, canary, CI/CD cho ML | 11 |
| 7 | [07_coding_algorithms.md](07_coding_algorithms.md) | Coding & Thuật toán — Python, SQL, top-k, merge intervals, AUC | 12 |
| 8 | [08_scenario_behavioral.md](08_scenario_behavioral.md) | Tình huống & Behavioral — production incident, Goodhart, ethical dilemma (STAR) | 12 |
| 9 | [09_agentic_ai.md](09_agentic_ai.md) | Agentic AI & Tool Use — function calling, MCP, multi-agent, guardrails | 12 |
| 10 | [10_model_debugging.md](10_model_debugging.md) | Debugging mô hình & dữ liệu — leakage, train/serve skew, error analysis | 12 |

## Cấu trúc mỗi câu hỏi

```
## Câu hỏi N — <tiêu đề> (đánh giá độ khó: 1-3 sao)
**Câu hỏi:** ...
**Tình huống:** bối cảnh thực tế, có số liệu cụ thể
**Điểm nhà phỏng vấn mong đợi:** 3-6 ý mà câu trả lời tốt phải chạm
**Gợi ý trả lời:** outline có công thức/thuật ngữ
**Câu hỏi follow-up:** 1-2 câu đào sâu hơn
**Dấu hiệu đỏ:** sai lầm thường gặp của ứng viên
```

## Gợi ý sử dụng

- **Junior (1 sao):** đọc `01`, `03`, `07` trước — nền tảng được hỏi nhiều nhất
- **Mid (2 sao):** `02`, `04`, `06`, `10` — đi sâu kỹ thuật + debug
- **Senior (3 sao):** `05`, `08`, `09` — system design, tình huống ra quyết định
- Mỗi file ~350 dòng, đọc 1 file/ngày là xong series trong 10 ngày
