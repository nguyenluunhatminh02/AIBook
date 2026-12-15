# Chapter 8 Scope — Source Alignment

Source: *Hands-On Large Language Models*, Chapter 8, “Semantic Search and Retrieval-Augmented Generation”. The package follows the chapter's organization and concepts; the offline corpus and code are newly authored teaching material, not a copy of the book's complete notebook or external datasets.

## Chapter structure reflected in this package

1. **Overview of Semantic Search and RAG** — dense retrieval, reranking, and RAG.
2. **Dense Retrieval** — query/document embeddings and nearest-neighbor search.
3. **Caveats of dense retrieval** — missing answers, relevance thresholds, exact phrase matches, hybrid search, and domain mismatch.
4. **Chunking long texts** — one vector per document versus multiple vectors per document; sentence/paragraph-sized chunks; overlapping context.
5. **Nearest neighbor search versus vector databases** — brute-force similarity, ANN libraries such as FAISS/Annoy, and vector database capabilities.
6. **Fine-tuning embedding models for dense retrieval** — relevant query/document pairs and negative examples.
7. **Reranking** — first-stage shortlist, cross-encoder relevance scoring, and open-source reranking.
8. **Retrieval Evaluation Metrics** — precision@k, average precision, MAP, and nDCG.
9. **Retrieval-Augmented Generation** — grounded generation with retrieved context, managed API and local-model paths.
10. **Advanced RAG Techniques** — query rewriting, multi-query RAG, multi-hop RAG, query routing, and agentic RAG.
11. **RAG Evaluation** — fluency, perceived utility, citation recall, citation precision, faithfulness, and answer relevance.

## How the package maps to the book

| Book concept | Package implementation |
|---|---|
| Text archive and chunking | `scripts/01_data_chunking.py`, Notebook 01 |
| Dense retrieval | Offline TF-IDF/SVD proxy in Notebook 02; optional GTE in `scripts/optional_sentence_transformer.py` |
| BM25 / hybrid search | Local BM25 + RRF in `scripts/03_hybrid_search.py` |
| ANN / vector DBs | Explanation plus optional FAISS example in `scripts/optional_faiss_index.py` |
| Fine-tuning retrieval embeddings | Optional Sentence Transformers + MultipleNegativesRankingLoss in `scripts/optional_finetune_retriever.py` |
| Reranking | Offline heuristic walkthrough; optional learned cross-encoder; Cohere Rerank in optional API pipeline |
| MAP and retrieval evaluation | `src/chapter8/metrics.py`, Notebook 05 |
| Grounded generation | Offline evidence/prompt construction, local GGUF option, Cohere v2 option |
| Advanced RAG | Deterministic query rewrite, multi-query, multi-hop and routing demonstrations |
| RAG evaluation | Citation-set precision/recall example and explanation of broader human/LLM evaluation |

## Important source boundaries

- The book's dense retrieval and generation examples include a small Interstellar text archive and Cohere services. This package instead includes a 24-document original corpus so the main labs can run offline.
- The offline SVD vectors are not semantic embeddings learned from language data. Use GTE or Cohere Embed for actual pretrained embeddings.
- The offline heuristic reranker is not a cross-encoder. Use `scripts/optional_cross_encoder.py` or Cohere Rerank for learned relevance scoring.
- Offline RAG returns evidence and a prompt, not an LLM-generated answer. The optional Cohere or GGUF path performs generation.
- The advanced RAG functions are deterministic illustrations, not an autonomous agent.
- The small qrels set is for learning metric computation, not a meaningful benchmark.
