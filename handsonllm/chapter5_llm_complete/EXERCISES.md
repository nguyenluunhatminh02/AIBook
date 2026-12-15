# Chapter 5 — Practice Exercises

1. Load the offline research abstracts and report document count, average length, missing values, and duplicates.
2. Compare a sparse TF-IDF representation with dense GTE-small embeddings. Explain what semantic information may be missing from raw lexical features.
3. Try different UMAP target dimensions and discuss stability of HDBSCAN clusters.
4. Change HDBSCAN `min_cluster_size`; compare cluster count, outliers, and inspect examples.
5. Inspect at least five documents from each cluster. Do the titles/abstracts support a coherent theme?
6. Compute c-TF-IDF topic keywords and compare them with global TF-IDF keywords.
7. Use MMR to reduce redundant topic keywords. Explain the relevance-diversity trade-off.
8. Try `KeyBERTInspired` and compare topic representations before and after `update_topics`.
9. Generate topic labels with a text-generation model. Manually verify each label against representative documents.
10. Explain why a 2D visualization is only an approximation and should not replace document inspection.

The offline dataset includes synthetic reference categories. Use them only for post-hoc diagnostic metrics, never as input features or labels during unsupervised fitting.
