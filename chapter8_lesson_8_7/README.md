# Chapter 8 — Lesson 8.7: MDS, Isomap, t-SNE & LDA

Bilingual English–Vietnamese lesson companion for *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd Edition*, Chapter 8, section “Other Dimensionality Reduction Techniques”.

## Scope

- **MDS**: reduces dimensionality while trying to preserve distances between instances.
- **Isomap**: builds a nearest-neighbor graph and tries to preserve geodesic distances (shortest-path distances on that graph).
- **t-SNE**: tries to keep similar instances close and dissimilar instances apart; mainly used for visualization.
- **LDA**: supervised linear classification method that learns discriminative axes; those axes can also be used to project data before another model.

LLE is included as a comparison because it was covered in Lesson 8.6, but is not one of the four methods in this lesson's final “Other Dimensionality Reduction Techniques” section.

## Reproducible experiments

The package uses built-in scikit-learn datasets and does not need network access:

1. Generate a 500-sample, noisy Swiss Roll (`random_state=42`).
2. Compute 2D embeddings with MDS, Isomap, t-SNE, and LLE.
3. Report fit time and trustworthiness@10 as descriptive diagnostics.
4. Project Iris (4 features, 3 classes) to 2 discriminant dimensions with standardized inputs and LDA.

The experiment settings are teaching choices and are not claimed to reproduce Figure 8-11 exactly. Runtime depends on hardware, library version, and solver settings. Trustworthiness measures local-neighborhood preservation; it is not a universal score that compares all algorithms' intended objectives equally.

## Verified results
Running `python lesson_8_7_other_dimensionality_reduction.py` (seed 42, this machine, Swiss roll 500×3 + Iris 150×4, scikit-learn 1.9.0):

**Swiss Roll embeddings** (trustworthiness evaluated at 10 neighbors):
| Method | Fit time (s) | Trustworthiness@10 | MDS stress |
| --- | --- | --- | --- |
| MDS | 0.7223 | 0.938161 | 1.594670e+06 |
| Isomap | 0.1113 | 0.976553 | — |
| t-SNE | 1.4676 | 0.998803 | — |
| LLE | 0.0818 | 0.982748 | — |

**Iris LDA** (supervised, 4 features → 2 discriminant dimensions):
- Input shape: (150, 4) → Output shape: (150, 2)
- Explained variance ratio: **[0.9912, 0.0088]** — LD1 carries 99.12% of class separation.
- 3 classes → max c−1 = 2 discriminant dimensions (matches theory).

**Key observations:**
- t-SNE has highest tw@10 (0.9988) but this reflects its objective (local similarity), not universal superiority — MDS optimizes global pairwise distances, so its lower tw (0.938) is not a "failure."
- Fit times are machine-specific; only the qualitative ordering is stable.
- MDS stress ≈ 1.59×10⁶ is dataset-scale dependent — do not compare stress across datasets.
- LDA is supervised and requires labels; use it inside a `Pipeline` with `StandardScaler` to avoid data leakage in cross-validation.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab lesson_8_7_mds_isomap_tsne_lda.ipynb
```

Or run the script:

```bash
python lesson_8_7_other_dimensionality_reduction.py
```

Optional sample count:

```bash
python lesson_8_7_other_dimensionality_reduction.py --samples 700
```

## Interactive HTML

Open `interactive_lesson_8_7.html` in a browser. It displays precomputed scikit-learn embeddings; it does **not** train models in the browser. Select MDS, Isomap, t-SNE, or LLE, or switch to the Iris LDA projection.

## Files

- `lesson_8_7_mds_isomap_tsne_lda.ipynb`: step-by-step notebook.
- `lesson_8_7_other_dimensionality_reduction.py`: script that computes embeddings and figures.
- `interactive_lesson_8_7.html`: offline interactive viewer.
- `lesson_8_7_solutions.json`: metrics and experiment metadata.
- `outputs/`: PNG figures and CSV metrics.
