# Lesson 8.5 — Random Projection & Johnson–Lindenstrauss Lemma

Bilingual, runnable lesson based on Chapter 8 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. Random Projection intuition and the Johnson–Lindenstrauss (JL) lemma.
2. The JL lower bound for the target dimension.
3. Gaussian random projection and the `GaussianRandomProjection` transformer.
4. Sparse random projection, density, and memory usage.
5. Empirical pairwise squared-distance distortion.
6. Limitations: high-probability guarantees are not deterministic promises for every finite random draw.

## Files

- `lesson_8_5_random_projection.ipynb` — bilingual step-by-step notebook (recommended).
- `lesson_8_5_random_projection.py` — offline experiment script.
- `interactive_lesson_8_5.html` — browser dashboard using precomputed Python experiment results.
- `lesson_8_5_solutions.json` — experiment settings and metrics for the HTML dashboard.
- `outputs/random_projection_metrics.csv` — measured distance distortion and projection matrix storage.
- `outputs/*.png` — generated charts.
- `requirements.txt` — dependencies.

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab lesson_8_5_random_projection.ipynb
```

Or run all experiments:

```bash
python lesson_8_5_random_projection.py
```

The core experiment is deterministic and offline; it does not download MNIST or any external dataset.

## Experiment design

- Samples: 500
- Original features: 1,000
- Reference epsilon: 0.5
- Target dimensions tested: 50, 100, 150, 200, 298, 400
- `298` is the `johnson_lindenstrauss_min_dim()` bound returned by scikit-learn for 500 samples and epsilon 0.5.
- Each method/dimension combination is measured on all pairwise squared Euclidean distances.

The experiment reports absolute relative squared-distance error, its 95th percentile, the fraction of pairs within epsilon, and projection matrix storage. Timings are hardware- and environment-dependent.

## Verified results
Running `python lesson_8_5_random_projection.py` (seed 42, this machine, 500×1.000 isotropic synthetic data, ε=0.5):

**JL bound**: `johnson_lindenstrauss_min_dim(500, 0.5)` = **298** dimensions. Book example (m=5,000, ε=0.1) = 7,300 dimensions.

**p95 absolute squared-distance error** (lower is better), fraction of pairs within ε, matrix density:

| Method | d | p95 \|error\| | Within ε | Density | Storage |
| --- | --- | --- | --- | --- | --- |
| Gaussian | 50 | 0.3839 | 98.7% | 1.0000 | 390.6 KB |
| Sparse | 50 | 0.4473 | 96.8% | 0.0329 | 19.5 KB |
| Gaussian | 100 | 0.2723 | 99.9% | 1.0000 | 781.3 KB |
| Sparse | 100 | 0.2898 | 99.8% | 0.0320 | 37.9 KB |
| Gaussian | 150 | 0.2233 | 100.0% | 1.0000 | 1.15 MB |
| Sparse | 150 | 0.2420 | 100.0% | 0.0321 | 55.7 KB |
| Gaussian | 200 | 0.1954 | 100.0% | 1.0000 | 1.53 MB |
| Sparse | 200 | 0.2049 | 100.0% | 0.0320 | 73.6 KB |
| Gaussian | 298 | 0.1602 | 100.0% | 1.0000 | 2.27 MB |
| Sparse | 298 | 0.1679 | 100.0% | 0.0319 | 110.0 KB |
| Gaussian | 400 | 0.1388 | 100.0% | 1.0000 | 3.05 MB |
| Sparse | 400 | 0.1469 | 100.0% | 0.0320 | 146.9 KB |

**Key observations:**
- p95 error decreases monotonically with d for both methods; at the JL bound d=298, p95 ≈ 0.16 < ε=0.5 and 100% of pairs are within ε.
- Gaussian is always slightly more accurate than Sparse at the same d (p95 ~5–10% lower).
- Sparse density ~3.2% → storage ~5% of dense (19.5 KB vs 390.6 KB at d=50).
- Timings (`fit_transform_seconds`) are machine-specific; the distortion metrics above are seed-deterministic for the same data.

## Important interpretation

The JL lemma is a high-probability theoretical guarantee. It does not promise that every finite random matrix will preserve every pair perfectly. This lesson measures empirical distortion for a fixed random seed.

For a pair of points `x_i, x_j`, the squared-distance ratio is:

`||R x_i - R x_j||² / ||x_i - x_j||²`

The relative squared-distance error is this ratio minus 1. The JL interval is `[1 - epsilon, 1 + epsilon]` for squared distances.

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 8, section “Random Projection”.
