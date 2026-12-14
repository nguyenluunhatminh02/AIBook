# Lesson 9.13 — GMM Covariance Types (full / tied / diag / spherical)

Bilingual, runnable lesson based on Chapter 9 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. `covariance_type` — four ways to parameterize each Gaussian component's covariance matrix.
2. Parameter counting: full k·d(d+1)/2, tied d(d+1)/2, diag k·d, spherical k.
3. BIC / AIC — balancing fit vs. model complexity (`BIC = −2·n·ℓ̄ + p·ln(n)`).
4. Controlled experiment: same data, same seed, only `covariance_type` changes.
5. Why `full` wins all three criteria (BIC, AIC, ARI) on data with differently-shaped clusters.
6. Reading 2σ covariance ellipses — tilted / axis-aligned / circular / shared shapes.

## Files

- `interactive_lesson_9_13.html` — browser lab: switch `covariance_type`, watch 1200 points + 2σ ellipses + live readout.
- `lesson_9_13_gmm_covariance_types.ipynb` — runnable notebook: fit 4 GMMs, hand-computed BIC, CSV/JSON cross-check, 2×2 ellipse figure, checklist.
- `generate_solutions.py` — script that generates all data (fits the 4 GMMs).
- `lesson_9_13_solutions.json` — payload for the HTML lab (metrics + 1200 embedded points).
- `outputs/covariance_metrics.csv` — 4 rows of BIC / AIC / ARI / parameter counts.
- `outputs/gmm_covariance_comparison.png` — 2×2 figure from the real run.
- `requirements.txt` — dependencies.

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
```

Open `interactive_lesson_9_13.html` in a browser. It visualizes precomputed results; it does not fit models in JavaScript.

Run the notebook (fits models itself, needs the same venv):

```bash
jupyter notebook lesson_9_13_gmm_covariance_types.ipynb
# or headless: jupyter nbconvert --to notebook --execute lesson_9_13_gmm_covariance_types.ipynb
```

## Verified results

Running `python generate_solutions.py` (seed 42, this machine, 1200×2 synthetic data, `n_init=10`, `reg_covar=1e-6`):

Dataset: true cluster sizes = [450, 450, 300]; true means (−0.4, 0.0), (3.0, 2.4), (6.0, 0.0); three different covariance shapes (tilted right / tilted left / stretched vertical).

**Comparison table** (all four `converged=True`):

| covariance_type | iters | avg log-lik | BIC | AIC | ARI | cov params | total params |
|---|---|---|---|---|---|---|---|
| full | 7 | −3.6138 | **8793.7** | **8707.2** | **0.8933** | 9 | 17 |
| tied | 3 | −3.7884 | 9170.1 | 9114.1 | 0.7772 | 3 | 11 |
| diag | 5 | −3.7549 | 9110.9 | 9039.7 | 0.7839 | 6 | 14 |
| spherical | 3 | −3.7877 | 9168.6 | 9112.6 | 0.7713 | 3 | 11 |

- **Lowest BIC: full (8793.7)**, then diag (9110.9), spherical (9168.6), tied (9170.1).
- **Lowest AIC: full (8707.2)** · **Highest ARI: full (0.8933)**.
- BIC by hand for `full`: −2·1200·(−3.6138) + 17·ln(1200) = 8673.2 + 120.5 = **8793.7** — matches sklearn to 4 decimals for all 4 rows (|diff| = 0.0000).
- **BIC(tied) − BIC(full) = 376.4** — tied uses 6 fewer parameters yet loses on log-likelihood.
- tied shares covariance `[[0.904, 0.051], [0.051, 1.004]]`; spherical variances `0.983 / 1.038 / 0.854` (circles only).

**Key observations:**
- `full` thắng cả BIC, AIC, ARI — dữ liệu thật có 3 covariance khác hình dạng và khác hướng.
- Image phạt tham số (17 vs 11) không đủ bù lỗi sai hình dạng: tied.fit kém hẳn (ℓ̄ −3.7884 vs −3.6138).
- `tied` và `spherical` cùng 11 tổng tham số nhưng BIC khác nhau (9170.1 vs 9168.6) — do log-likelihood khác, không phải số tham số.

## Important interpretation notes

- **Covariance shape is a real model assumption**: buộc sai hình dạng (tròn / không nghiêng / chung 1 ma trận) sẽ bị phạt bằng BIC/AIC/ARI kém hơn — không cần thêm dữ liệu, chỉ cần chọn đúng `covariance_type`.
- **BIC/AIC so sánh được chỉ trên cùng dữ liệu**: cả hai tự động phạt số tham số; BIC phạt mạnh hơn (ln n ≈ 7.09 với n=1200).
- **ARI là post-fit metric**: ground-truth labels chỉ dùng để đánh giá sau khi fit, không truyền vào `GaussianMixture`.
- **Không có loại tốt nhất tuyệt đối**: `full` mặc định khi d nhỏ và đủ dữ liệu; `diag` khi d lớn; `spherical` khi features đã cùng thang và nghi ngờ cụm tròn; `tied` khi mọi cụm cùng "vật liệu", khác chỉ tâm.
- **GMM nhạy scale**: khác cây quyết định, GMM dùng distance trong exponent của Gaussian → `StandardScaler` gần như bắt buộc khi features khác thang (dataset 2D của bài này đã cùng thang).

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 9, section "Gaussian Mixtures" (covariance types, BIC/AIC model selection).
