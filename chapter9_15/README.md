# Lesson 9.15 — Chọn số thành phần GMM bằng AIC/BIC

Bilingual, runnable lesson based on Chapter 9 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. Why GMM needs a component count `k` — and how information criteria pick it without labels.
2. AIC = −2·logL + 2p and BIC = −2·logL + p·ln(n) — lower is better.
3. Free parameters of a full-covariance GMM in 2D: p = (k−1) + kd + kd(d+1)/2 → p = 6k − 1.
4. Log-likelihood is monotonic in k, yet AIC/BIC still have a minimum (the penalty wins after k=3).
5. Sweep k = 1..7 with `n_init=10`, seed 42; verify formulas against sklearn.
6. ARI as an evaluation-only metric — the GMM never sees the ground-truth labels.

## Files

- `interactive_lesson_9_15.html` — browser lab: scatter + AIC/BIC curves with a k slider.
- `generate_solutions.py` — fits 7 GMMs, computes AIC/BIC/ARI, writes JSON/CSV/plots.
- `lesson_9_15_solutions.json` — 109KB precomputed payload for the HTML lab.
- `lesson_9_15_gmm_aic_bic.ipynb` — reproducible notebook (theory + experiment + checklist).
- `outputs/aic_bic_sweep.csv` — sweep table (k, AIC, BIC, loglik, params, ARI).
- `outputs/01_aic_bic_sweep.png` — AIC and BIC curves over k = 1..7, minimum at k=3.
- `outputs/02_scatter_ground_truth.png` — 1250 synthetic points colored by generating component (eval only).
- `outputs/03_gmm_fit_best_bic.png` — hard assignment of the best-BIC GMM (k=3) + component means.
- `requirements.txt` — scikit-learn, matplotlib, numpy.

## Run on Linux

```bash
cd chapter9_15
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
```

Open `interactive_lesson_9_15.html` in a browser. It visualizes precomputed results; it does not fit models in JavaScript.

Notebook: `jupyter notebook lesson_9_15_gmm_aic_bic.ipynb` (or open it in VS Code / JupyterLab).

## Verified results

Running `python generate_solutions.py` (seed 42, Python 3.12.3, scikit-learn 1.9.0, 1250×2 synthetic data):

| k | AIC | BIC | loglik | p | iter | ARI |
|---|-----|-----|--------|---|------|-----|
| 1 | 9292.15 | 9317.80 | −4641.07 | 5 | 2 | 0.0000 |
| 2 | 8877.25 | 8933.69 | −4427.63 | 11 | 3 | 0.3611 |
| 3 | **8347.31** | **8434.54** | −4156.66 | 17 | 9 | **0.9142** |
| 4 | 8353.33 | 8471.34 | −4153.67 | 23 | 12 | 0.8427 |
| 5 | 8368.47 | 8517.26 | −4155.23 | 29 | 11 | 0.8121 |
| 6 | 8377.97 | 8557.55 | −4153.98 | 35 | 9 | 0.5625 |
| 7 | 8381.72 | 8592.09 | **−4149.86** | 41 | 11 | 0.5132 |

- **Best AIC k: 3** (AIC = 8347.31)
- **Best BIC k: 3** (BIC = 8434.54)
- ARI at best AIC/BIC k: **0.9142** (evaluation only — GMM never receives y)
- Hand-check k=3: AIC = −2(−4156.66) + 2·17 = 8347.32 ≈ 8347.31; BIC = 8313.32 + 17×7.1309 = 8434.55 ≈ 8434.54

**Key observations:**

- Cả AIC và BIC cùng bắt đúng k = 3 (khớp 3 thành phần thật) mà không nhìn nhãn — một con số duy nhất để giải trình.
- logL đơn điệu tăng tới k=7 (−4149.86) nhưng cả hai đường criteria vẫn đáy tại k=3: từ k=3→k=4 chỉ cải thiện ΔlogL = +2.99 → −2ΔlogL = −5.98, không đủ trả 12 (AIC) hay 42.79 (BIC).
- ln(1250) = 7.1309 > 2 → BIC phạt mạnh hơn AIC ~3.57× mỗi tham số; tại k=7: ΔBIC = +157.55 trong khi ΔAIC chỉ +34.41.
- ARI là post-fit metric: cực đại 0.9142 tại k=3, rơi còn 0.5132 tại k=7 khi mô hình quá phân mảnh.

## Important interpretation notes

- **Lower is better**: AIC/BIC = chất lượng khớp (−2·logL) trừ hình phạt độ phức tạp (2p hoặc p·ln n); chỉ chốt k khi phần cải thiện likelihood đủ lớn để trả penalty.
- **p = 6k − 1** với GMM full-covariance d=2: mỗi thành phần thêm tốn 6 tham số (1 trọng số tự do + 2 trung bình + 3 hiệp phương sai).
- **n_init=10 quan trọng**: EM là hill-climbing nên mỗi init có thể rơi local optimum khác; chạy 10 lần lấy logL tốt nhất để số liệu ổn định giữa các máy.
- **GMM không nhìn nhãn**: y chỉ dùng để tính ARI *sau khi* fit — không bao giờ truyền vào `fit()`.
- Với dữ liệu "kín" (k=3 vs k=4 gần nhau), BIC thường chọn k nhỏ hơn AIC; ở bài này khoảng cách đủ lớn nên cả hai cùng chọn k=3.

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 9, section "Gaussian Mixtures" — model selection with AIC/BIC.

Standalone script with the same experiment: `../standalone_scripts/lesson_9_15_gmm_aic_bic.py`.
