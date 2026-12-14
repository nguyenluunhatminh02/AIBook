# Lesson 9.16 — Bayesian Gaussian Mixture Models

Bilingual, runnable lesson based on Chapter 9 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. Ordinary GMM vs Bayesian GMM — cùng `n_components=10`, nhưng BGM *tự tắt* các component thừa.
2. Dirichlet Process prior — `weight_concentration_prior_type="dirichlet_process"` lên mixture weights.
3. Active threshold — component được coi là *active* khi `weight > 0.01`.
4. Soft assignment — `predict_proba` cho xác suất từng component; entropy cao = điểm *ambiguous*.
5. Giới hạn của BGM — non-ellipsoidal clusters (two moons) bị cắt thành nhiều mảnh Gaussian.
6. So sánh ARI: Ordinary GMM vs Bayesian GMM trên cùng dataset.

## Files

- `interactive_lesson_9_16.html` — browser lab: weight shrinkage + ambiguous sample + two moons.
- `generate_solutions.py` — script sinh dữ liệu 3 Gaussian + fit Ordinary/Bayesian GMM + two moons.
- `lesson_9_16_solutions.json` — 1MB payload cho HTML lab.
- `lesson_9_16_bayesian_gmm.ipynb` — Jupyter notebook: theory + 7 code cells reproduce lại kết quả.
- `outputs/bayesian_gmm_comparison.png` — 4-panel visualization (ground truth, BGM assignments, weights bar, two moons).
- `requirements.txt` — dependencies.

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
```

Open `interactive_lesson_9_16.html` in a browser. It visualizes precomputed results; it does not fit models in JavaScript.

Hoặc mở `lesson_9_16_bayesian_gmm.ipynb` trong Jupyter và chạy từng cell.

## Verified results

Running `python generate_solutions.py` (seed 42, this machine, 1250×2 synthetic data):

**[9.16.1] Dataset**: X shape (1250, 2), ground truth = 3 components, cả hai model nhận K = 10

**[9.16.2] Ordinary GMM**: converged=True, 8 iterations, weights trải đều [0.089, 0.087, 0.064, 0.083, 0.132, 0.098, 0.132, 0.128, 0.045, 0.142], ARI = 0.3445

**[9.16.3] Bayesian GMM**: converged=True, 90 iterations, chỉ 3 active weights [0.392, 0.397, 0.211], 7 weight = 0.0, ARI = 0.9127

**[9.16.4] ARI improvement**: +0.5682 so với ordinary GMM (0.3445 → 0.9127)

**[9.16.5] Most ambiguous sample**: index 1168, point (0.6826, 2.5220), entropy = 1.0946, top-3 probs ≈ [0.358, 0.350, 0.292]

**[9.16.6] Two moons**: BGM dùng 8 active Gaussian pieces (ideal = 2), converged=True, 151 iterations — giới hạn non-ellipsoidal

**Key observations:**
- Bayesian GMM tự ước lượng số lượng component (3 active) thay vì hard-code K=10
- ARI cải thiện +0.5682 — BGM phát hiện đúng 3 cluster thật, ordinary GMM phân mảnh
- Most ambiguous sample nằm giữa các blob → soft assignment, không hard-label tuyệt đối
- Two moons: BGM cắt thành 8 mảnh Gaussian — giới hạn của mixture-of-Gaussians, không phải lỗi của Dirichlet Process prior

## Important interpretation notes

- **Dirichlet Process prior**: concentration parameter `α` (`weight_concentration_prior`) điều khiển số active components. α nhỏ → few active; α lớn → nhiều active.
- **Active threshold = 0.01**: component có weight ≤ 0.01 bị coi là "tắt". Đây là heuristic, không phải hard cutoff.
- **Soft assignment**: GMM cho xác suất, không hard-label. Điểm nằm giữa các cluster có entropy cao → ambiguous.
- **Giới hạn non-ellipsoidal**: BGM vẫn là Gaussian mixture → không bắt được manifold cong (moons, circles). Cần density-based (DBSCAN) hoặc manifold learning.
- **Reproducibility**: seed 42 + `n_init=10` + `reg_covar=1e-5` cho kết quả deterministic trên cùng machine.

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 9, sections "Gaussian Mixture Models" and "Bayesian Gaussian Mixture".
