# Lesson 9.5 — K-Means Limitations

Bilingual, runnable lesson based on Chapter 9 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. K-Means assumes convex clusters — fails on manifolds.
2. GMM with full covariance wins on ellipsoidal clusters.
3. DBSCAN (density-based) wins on two moons and concentric circles.
4. ARI (Adjusted Rand Index) measures similarity with ground truth.
5. Ground truth labels are only for evaluation, never passed to models.

## Files

- `interactive_lesson_9_5.html` — browser lab: 3 datasets, 3 canvas each.
- `generate_solutions.py` — script that generates all data (3 experiments).
- `lesson_9_5_solutions.json` — 177KB payload for HTML lab.
- `outputs/lesson_9_5_metrics.csv` — 6 rows of metrics.
- `outputs/*.png` — 4 figures from the real run.
- `requirements.txt` — dependencies.

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
```

Open `interactive_lesson_9_5.html` in a browser. It visualizes precomputed results; it does not fit models in JavaScript.

## Verified results

Running `python generate_solutions.py` (seed 42, this machine):

**Dataset A: Ellipsoidal clusters** (660 samples, 3 true clusters)
- K-Means (k=3, n_init=20): inertia=1125.24, ARI=**0.8928**
- GMM full covariance (n_components=3, n_init=5): lower_bound=−3.2588, ARI=**0.9709**
- **Winner: GMM** — captures ellipsoidal shape via per-cluster covariance matrix

**Dataset B: Two moons** (600 samples, 2 true clusters)
- K-Means (k=2, n_init=20): inertia=242.87, ARI=**0.2421**
- DBSCAN (eps=0.18, min_samples=5): clusters=2, noise=0, ARI=**1.0000**
- **Winner: DBSCAN** — density-based follows the curved manifold

**Dataset C: Concentric circles** (600 samples, 2 true clusters)
- K-Means (k=2, n_init=20): inertia=229.56, ARI=**−0.0016**
- DBSCAN (eps=0.12, min_samples=5): clusters=2, noise=0, ARI=**1.0000**
- **Winner: DBSCAN** — separates inner/outer rings by density

**Key observations:**
- K-Means only wins when clusters are convex and uniform
- GMM wins on ellipsoids (covariance matrix per cluster)
- DBSCAN wins on manifolds (density-based, follows curves)
- ARI = 1.0 means perfect match with ground truth; 0.0 = random; negative = worse than random
- Ground truth labels are **never** passed to the models (unsupervised learning)

## Important interpretation notes

- **K-Means boundary is linear** (Voronoi cells) — cannot capture curved manifolds
- **GMM covariance_type matters**: "full" captures ellipsoids; "spherical" = K-Means disguised
- **DBSCAN eps selection**: use k-distance graph, not guess; too small → all noise; too large → all one cluster
- **ARI is for benchmark only**: requires ground truth, not usable on real data without labels
- **Visualize first, choose algorithm second**: don't default to K-Means for everything

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 9, section "K-Means Limitations".
