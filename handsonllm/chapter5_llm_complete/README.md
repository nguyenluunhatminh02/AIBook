# Chapter 5 — Text Clustering and Topic Modeling

Complete practice package for *Hands-On Large Language Models* by Jay Alammar and Maarten Grootendorst.

## Package structure

- `notebooks/`: 7 step-by-step notebooks, plus an `executed/` subdirectory with executed copies of the same 7 notebooks (14 `.ipynb` files under `notebooks/` in total).
- `scripts/`: runnable Python implementations and helpers.
- `data/synthetic_research_abstracts.csv`: offline example corpus (180 documents).
- `outputs/`: clustering assignments, metrics, topic keywords, and plots.
- `docs/`: source alignment and optional BERTopic instructions.
- `EXERCISES.md`: practice questions.
- `CHAPTER5_RESULTS.md`: offline validation results and metrics.
- `MANIFEST.md`: list of packaged files.
- `validation.txt`: package generation/validation status note.
- `interactive_chapter5_overview.html`: interactive HTML overview of the chapter.

## Two ways to run

### A. Offline quick start (recommended first)

Runs with scikit-learn, NumPy, pandas, and Matplotlib. It does not download a model or dataset.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all_offline.py
jupyter lab notebooks
```

The offline pipeline is TF-IDF → TruncatedSVD → KMeans. It demonstrates the pipeline concepts but is not semantically equivalent to transformer embeddings + UMAP + HDBSCAN.

### B. Book-style ArXiv + BERTopic pipeline

```bash
pip install -r requirements-full.txt
python scripts/05_bertopic_arxiv.py --limit 5000
```

The source chapter uses `maartengr/arxiv_nlp` (~44,949 abstracts), `thenlper/gte-small`, UMAP, HDBSCAN, and BERTopic. Start with 5,000 abstracts; run the full dataset only after confirming RAM/compute. See `docs/BERTopic_GUIDE.md`.

## Main chapter flow

1. ArXiv abstracts and data exploration.
2. Embedding documents.
3. Reducing embedding dimensions.
4. Clustering reduced embeddings.
5. Inspecting clusters manually.
6. BERTopic and c-TF-IDF.
7. Representation blocks: MMR, KeyBERTInspired, and text generation.

## Important notes

- The offline corpus is synthetic and intentionally small. It is not the book's ArXiv data.
- The offline TF-IDF/SVD/KMeans pipeline is an educational proxy, not the canonical GTE-small/UMAP/HDBSCAN pipeline.
- 2D visualization can distort structure. Always inspect document samples before assigning topic names.
- Generative topic labels are suggestions and need human verification.
- The optional pretrained pipeline downloads public models and data, so internet access is required.
