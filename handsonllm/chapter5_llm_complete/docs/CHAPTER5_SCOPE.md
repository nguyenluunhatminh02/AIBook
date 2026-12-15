# Chapter 5 Scope — source alignment

Source: *Hands-On Large Language Models*, Chapter 5, “Text Clustering and Topic Modeling”.

Sections covered in the source:
1. ArXiv’s Articles: Computation and Language
2. A Common Pipeline for Text Clustering
   - Embedding Documents
   - Reducing the Dimensionality of Embeddings
   - Cluster the Reduced Embeddings
   - Inspecting the Clusters
3. From Text Clustering to Topic Modeling
4. BERTopic: A Modular Topic Modeling Framework
5. Adding a Special Lego Block
   - Maximal Marginal Relevance
   - KeyBERTInspired
6. The Text Generation Lego Block
7. Summary

The book’s primary example uses the `maartengr/arxiv_nlp` dataset (44,949 abstracts), `thenlper/gte-small` embeddings, UMAP, HDBSCAN, BERTopic, c-TF-IDF, MMR, KeyBERTInspired, and generative topic labels.

## Important distinction

The default offline lab in this package is a **small synthetic research-abstract corpus** with TF-IDF → TruncatedSVD → KMeans. This is a pedagogical fallback, not a reproduction of the book’s full semantic clustering result. The optional script `scripts/05_bertopic_arxiv.py` implements the book-style GTE-small + UMAP + HDBSCAN + BERTopic flow on the ArXiv dataset.
