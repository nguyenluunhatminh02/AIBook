# Lesson 9.3 — K-Means Initialization & Local Optima

Bilingual, runnable lesson based on Chapter 9 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. Lloyd's algorithm from scratch — verify with sklearn.
2. Local optima: same data, same k, different init → different inertia.
3. k-means++ initialization — "lan spread" instead of random.
4. n_init parameter — run multiple times, keep best.
5. Silhouette score for choosing k.
6. KMeans vs GMM/DBSCAN on different cluster shapes.

## Files

- `interactive_lesson_9_3.html` — browser lab: init showdown + sweep + ARI comparison.
- `generate_solutions.py` — script that generates all data (5 experiments).
- `lesson_9_3_solutions.json` — 92KB payload for HTML lab.
- `outputs/metrics.csv` — 35 rows of metrics.
- `outputs/*.png` — 4 figures from the real run.
- `requirements.txt` — dependencies.

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
```

Open `interactive_lesson_9_3.html` in a browser. It visualizes precomputed results; it does not fit models in JavaScript.

## Verified results

Running `python generate_solutions.py` (seed 42, this machine, 500×2 synthetic data):

**[9.1] K-Means basic**: inertia=999.1676, ARI(post-fit)=1.0000, cluster sizes=[167, 166, 167]

**[9.2] Lloyd from scratch**: iters=2, inertia_scratch=999.1676, inertia_sklearn=999.1676, |diff|=0.000000, ARI(scratch,sklearn)=1.000000

**[9.3] Initialization comparison** (k=5):
- random init (seed=70): inertia=274.7894, sizes=[55, 52, 300]
- k-means++ (n_init=1): inertia=78.2979, sizes=[104, 101, 107]
- k-means++ (n_init=10): inertia=78.2979, sizes=[93, 104, 107]
- **Reduction**: 71.51% (random → kpp)
- Chosen indices: [44, 217, 433, 355, 41]

**[9.4] Silhouette sweep** (k=2..10):
- best_silhouette_k=3, best=0.8396
- inertia(k=2)=9457.7 → inertia(k=10)=378.9

**[9.5] ARI comparison** (3 datasets):
- Ellipsoidal blobs: KMeans ARI=1.0000, GMM ARI=1.0000
- Two moons: KMeans ARI=0.2525, DBSCAN ARI=1.0000
- Concentric circles: KMeans ARI=-0.0016, DBSCAN ARI=1.0000

**Key observations:**
- k-means++ giảm inertia 71.51% so với random init (cùng k=5)
- Silhouette đỉnh tại k=3 (0.8396) — khớp số cluster thật
- KMeans chỉ thắng trên cluster lồi (blobs), thua trên manifold cong (moons, circles) — DBSCAN thắng

## Important interpretation notes

- **Local optima are real**: cùng data, cùng k, nhưng init khác nhau cho inertia khác nhau 3.5× (274.79 vs 78.30).
- **k-means++ is not magic**: nó giảm xác suất rơi vào local optimum tệ, nhưng không loại bỏ hoàn toàn. n_init=10 chạy nhiều lần để chắc chắn.
- **Silhouette > inertia để chọn k**: inertia luôn giảm khi tăng k, silhouette có đỉnh rõ ràng.
- **KMeans chỉ thắng cluster lồi**: với manifold cong (moons, circles), cần density-based (DBSCAN) hoặc manifold learning.
- **ARI là post-fit metric**: ground-truth labels chỉ dùng để đánh giá, không truyền vào KMeans/GMM/DBSCAN.

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 9, sections "K-Means" and "Initialization".
