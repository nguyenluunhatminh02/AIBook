# Lesson 9.12 — Gaussian Mixture EM from Scratch

Bilingual, runnable lesson based on Chapter 9 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. GMM probabilistic model — mixture weights π, means μ, covariances Σ.
2. E-step: responsibilities γ (soft assignment) via logsumexp for numerical stability.
3. M-step: soft counts update weights/means/full covariances.
4. EM lower bound (mean log-likelihood) monotone increase until convergence.
5. Compare scratch EM with scikit-learn `GaussianMixture` (ARI, log-likelihood).
6. Soft vs hard clustering: ambiguity, entropy, responsibility confidence.

## Files

- `interactive_lesson_9_12.html` — browser lab: MAP assignments, convergence, confidence maps from embedded JSON.
- `generate_solutions.py` — script that generates all data, plots, and JSON payload.
- `lesson_9_12_em_algorithm.py` — standalone runnable EM implementation + comparison.
- `lesson_9_12_em_algorithm.ipynb — notebook: loads JSON, reproduces key experiment and checklists.
- `lesson_9_12_solutions.json` — 61KB payload for HTML lab (1250 points, responsibilities, histories).
- `outputs/em_convergence.csv` — 27 rows of iteration / mean log-likelihood.
- `outputs/00_em_algorithm_book.png`, `outputs/01_em_assignments.png`, `outputs/02_em_convergence.png`, `outputs/03_responsibility_uncertainty.png` — figures from the real run.
- `requirements.txt` — dependencies.

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
python lesson_9_12_em_algorithm.py
```

Open `interactive_lesson_9_12.html` in a browser. It visualizes precomputed results; it does not fit models in JavaScript.

Open `lesson_9_12_em_algorithm.ipynb` in Jupyter to re-run the analysis against the generated JSON.

## Verified results

Running `python generate_solutions.py` (seed 42, this machine, 1250×2 synthetic data, 3 components):

**Dataset**: 1250 samples, class counts [500, 500, 250], true weights [0.4, 0.4, 0.2], init = KMeans k=3, n_init=10, random_state=42.

**EM from scratch**:
- iterations=27, converged=true
- mean log-likelihood: -3.801473 → -3.325142 (final re-evaluated: -3.325136)
- weights=[0.396525, 0.211149, 0.392326]
- ARI (scratch EM) = 0.9154

**scikit-learn GaussianMixture** (full covariance, n_init=10):
- iterations=17, converged=true
- mean log-likelihood = -3.325132
- ARI (sklearn) = 0.9154

**Comparison**:
- ARI delta = 0.0000
- log-likelihood delta = 3e-06
- max weight diff = 0.004172, max mean diff = 1.596983 (component label order differs; sets match)

**Responsibilities (soft clustering)**:
- mean max-responsibility = 0.9690, min = 0.3831, mean entropy = 0.0836
- points with max-resp < 0.8: 68; < 0.9: 124
- row-sum max error = 0.0 (rows sum exactly to 1)
- most ambiguous sample #812: x=[0.683, 2.522], resp=[0.290, 0.383, 0.327], true=2, pred=1

**Key observations:**
- Lower bound tăng đơn điệu qua 27 iteration (từ -3.8015 lên -3.3251) — chứng minh EM guarantee likelihood không giảm.
- Scratch EM khớp sklearn tới Δ log-likelihood 3×10⁻⁶ và ARI giống hệt 0.9154.
- 68 điểm có confidence < 0.8 — soft probability cho thấy ranh giới giữa các Gaussian ellipsoid.
- Điểm mơ hồ #812 gần như chia đều 3 thành phần: đúng là cái mà hard clustering KMeans không thể biểu diễn.

## Important interpretation notes

- **EM guarantee monotone likelihood**: mỗi E-step + M-step không làm log-likelihood giảm; hội tụ tới cực đại địa phương (không đảm bảo global optimum).
- **Soft assignment là giá trị chính**: responsibilities cho anomaly detection (entropy cao) và weighted voting — KMeans chỉ gán cứng.
- **Init bằng KMeans nhưng vẫn có thể lệch**: max mean diff 1.597 là do thứ tự label khác nhau giữa 2 model, không phải sai số thực sự (compare sets, not order).
- **Full covariance bắt được ellipse**: off-diagonal 0.72, 0.70 trong dữ liệu thật được học lại, điều KMeans không làm được.
- **Post-fit ARI**: ground-truth labels chỉ dùng để đánh giá, không truyền vào EM/GaussianMixture.

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 9, sections "Gaussian Mixture Models" and "EM Algorithm".
