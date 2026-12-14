# Chapter 8 — Lesson 8.6: Locally Linear Embedding (LLE)

Bilingual, runnable lesson based on the LLE section of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*, Chapter 8.

## Learning goals

- Understand why a simple projection can squash different layers of the Swiss roll together.
- Understand LLE as a nonlinear manifold-learning method.
- Explain the two stages in the book: (1) reconstruct each sample from its nearest neighbors using local linear weights; (2) find a low-dimensional embedding that preserves those weights.
- Use `sklearn.manifold.LocallyLinearEmbedding` on the Swiss roll dataset.
- Inspect how the `n_neighbors` parameter changes the embedding.

## Files

| File | Description |
|---|---|
| `lesson_8_6_lle.ipynb` | Step-by-step bilingual notebook |
| `lesson_8_6_lle.py` | Re-runs experiments and creates figures/CSV/JSON |
| `interactive_lesson_8_6.html` | Browser lab: switch the precomputed LLE embedding by neighbor count |
| `lesson_8_6_solutions.json` | Precomputed coordinates and metrics for the HTML lab |
| `outputs/lle_metrics.csv` | Trustworthiness and neighbor-overlap experiment metrics |
| `outputs/*.png` | 3D Swiss roll, projection vs. LLE and neighbor sensitivity figures |
| `requirements.txt` | Python dependencies |

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab lesson_8_6_lle.ipynb
```

Or run the experiments directly:

```bash
python lesson_8_6_lle.py
```

The lesson uses `make_swiss_roll(n_samples=1000, noise=0.2, random_state=42)`, matching the book's example. It does not require downloading external data.

## Verified results
Running `python lesson_8_6_lle.py` (seed 42, this machine, Swiss roll 1000×3, noise=0.2):
**LLE neighbor sensitivity** (trustworthiness evaluated at 10 neighbors):
| n_neighbors (k) | Trustworthiness @10 | 10-NN overlap | Note |
| --- | --- | --- | --- |
| 5 | 0.951283 | 0.3549 | Quá cục bộ, overlap thấp nhất |
| 10 | **0.995543** | **0.5337** | Book example · đỉnh tw |
| 20 | 0.860623 | 0.4961 | Láng giềng bắt đầu vượt lớp |
| 40 | 0.848087 | 0.3806 | Oversmoothing — tw thấp nhất |
**Key observations:**
- k=10 đạt đỉnh cả 2 metric — khớp lựa chọn của sách (`n_neighbors=10`).
- k tăng quá cao → tw giảm (0.996 → 0.848): láng giềng trải qua nhiều lớp cuộn, quan hệ cục bộ bị trộn.
- k=5: tw vẫn khá (0.951) nhưng overlap thấp nhất (0.355) — giữ được "không kéo sai" nhưng láng giềng gốc bị mất nhiều.
- Trustworthiness/overlap là teaching measurements (không phải của sách), tính tại 10 láng giềng.
- LLE giữ cấu trúc cục bộ, không đảm bảo khoảng cách toàn cục hay gỡ ra hình chữ nhật hoàn hảo.
## What the algorithm does

**Stage 1 — local reconstruction.** For each training sample, LLE finds its `k` nearest neighbors and chooses weights that reconstruct the sample as a linear combination of those neighbors. Weights for non-neighbors are zero, and the weights for each sample sum to one (book Equation 8-4).

**Stage 2 — embedding.** LLE finds low-dimensional coordinates that preserve those local reconstruction relationships (book Equation 8-5).

The book's Swiss-roll example uses `n_components=2`, `n_neighbors=10`, `noise=0.2`, and 1,000 samples. The embedding preserves local relationships; it does not guarantee preservation of global distances or produce a perfectly rectangular unrolling.

## Notes on the metrics

The notebook adds scikit-learn's `trustworthiness` and a simple nearest-neighbor overlap score as diagnostic metrics. These are supplemental teaching measurements, not metrics reported by the book. Trustworthiness is evaluated using 10 neighbors for each embedding. The neighbor-overlap score is the average fraction of each sample's 10 nearest neighbors that remain neighbors after embedding.

The HTML uses coordinates precomputed by the Python script. It visualizes the embeddings in the browser and does not execute scikit-learn or fit LLE in JavaScript.
