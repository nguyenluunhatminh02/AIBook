# Chapter 5 Validation Results

## Offline validation performed

- Dataset: 180 synthetic research abstracts across 6 reference themes.
- TF-IDF + TruncatedSVD + KMeans pipeline executed.
- Cluster assignments and silhouette/ARI/NMI diagnostics exported.
- Cluster inspection and educational c-TF-IDF topic terms exported.
- MMR keyword reranking demo executed.
- All offline scripts completed.

## Metrics

|   n_clusters |   n_outliers |   silhouette |   ari_vs_synthetic_reference |   nmi_vs_synthetic_reference |
|-------------:|-------------:|-------------:|-----------------------------:|-----------------------------:|
|            6 |            0 |     0.334525 |                            1 |                            1 |

These are results from the synthetic offline corpus, not the ArXiv dataset in the book.

## Not runtime-verified here

The optional ArXiv/GTE-small/UMAP/HDBSCAN/BERTopic stack was not run in this environment because `sentence-transformers`, `umap-learn`, `hdbscan`, and `bertopic` are not installed. The optional implementation is provided but requires dependency installation, internet access, and more memory/time.
