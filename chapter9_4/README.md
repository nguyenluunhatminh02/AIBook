# Lesson 9.4 — Interactive HTML

Trang tương tác cho bài 9.4 (Choosing K: Inertia, Elbow, Silhouette).

# Lesson 9.4 — Choosing K: Inertia, Elbow, Silhouette

Bilingual, runnable lesson based on Chapter 9 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. Inertia — always decreases with k, cannot use alone.
2. Elbow method — visual heuristic, subjective.
3. Silhouette score ∈ [-1, 1] — quantitative metric.
4. Silhouette diagrams — visualization per cluster.
5. Choosing k: domain knowledge + visualization + metric.

## Files

- `interactive_lesson_9_4.html` — browser lab: sweep k with slider.
- `generate_solutions.py` — script that generates all data (sweep k=2..10).
- `lesson_9_4_solutions.json` — 87KB payload for HTML lab.
- `outputs/lesson_9_4_metrics.csv` — 9 rows of metrics.
- `outputs/*.png` — 3 figures from the real run.
- `requirements.txt` — dependencies.

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
```

Open `interactive_lesson_9_4.html` in a browser. It visualizes precomputed results; it does not fit models in JavaScript.

## Verified results

Running `python generate_solutions.py` (seed 42, this machine, 600×2 synthetic data, 5 true centers):

**Sweep k=2..10:**
| k | Inertia | Silhouette | Note |
| --- | --- | --- | --- |
| 2 | 17585.042 | 0.5926 | Underclustering |
| 3 | 4171.905 | 0.7148 | |
| 4 | 1789.039 | **0.7363** | Best silhouette |
| 5 | 1117.904 | 0.6667 | True k |
| 6 | 1010.742 | 0.6129 | |
| 7 | 923.276 | 0.5385 | |
| 8 | 837.271 | 0.4394 | |
| 9 | 755.010 | 0.3656 | |
| 10 | 697.247 | 0.3380 | Overclustering |

**Key observations:**
- Inertia always decreases (17585 → 697) — cannot use alone to choose k
- Silhouette peaks at k=4 (0.7363) — close to true k=5, but silhouette "prefers" merging 2 close clusters
- k=5 (true k): silhouette 0.6667 — lower than best, but correct from domain perspective
- k > 5: silhouette drops quickly (0.613 → 0.338) — overclustering

## Important interpretation notes

- **Inertia alone is useless**: always decreases, no natural stopping point.
- **Silhouette is not perfect**: peaks at k=4 but true k=5; silhouette prefers tight, uniform clusters.
- **Elbow is subjective**: "khuỷu tay" depends on viewer's eye; not reproducible.
- **Combine methods**: domain knowledge + visualization + metric for best k selection.
- **Silhouette diagrams**: show per-cluster quality; clusters with many points s < 0 need investigation.

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 9, section "Choosing the Number of Clusters".

## Files (original)

- `interactive_lesson_9_4.html` — trang HTML tương tác 5 khối
- `generate_solutions.py` — script sinh dữ liệu
- `lesson_9_4_solutions.json` — dữ liệu tiền tính nhúng vào HTML
- `outputs/` — PNG + CSV
- `requirements.txt` — dependencies

LocalStorage keys: `l94-progress`, `l94-theme`.
