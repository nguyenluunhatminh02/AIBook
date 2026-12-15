# Chapter 8 — Validation Results

## Offline validation performed

- 9 offline scripts executed successfully (`01` through `09`).
- 8 source Jupyter notebooks executed and saved under `notebooks/executed/`.
- Python compilation passed for the core package and scripts.
- Output files were generated for chunking, retrieval, evaluation, RAG evidence, and visualizations.
- ZIP integrity is checked when packaging.

## Offline corpus

- 24 original teaching documents.
- 10 hand-authored search queries with relevance judgments.
- 55 chunks created by the default `chunk_size=22`, `overlap=5` example.

## Retrieval metrics on the included teaching corpus

| Method | Mean P@5 | Mean R@5 | MAP@10 | Mean MRR |
|---|---:|---:|---:|---:|
| BM25 | 0.2600 | 0.6667 | 0.6226 | 0.8583 |
| TF-IDF + SVD dense proxy | 0.2400 | 0.6167 | 0.5618 | 0.6700 |
| Hybrid RRF | 0.2400 | 0.6167 | 0.6001 | 0.7800 |

These are measured results from the small synthetic teaching corpus and its hand-authored relevance judgments only. They do not indicate how these methods will perform on a production dataset.

## RAG offline behavior

The offline RAG lab retrieved evidence from source IDs D05 and D06 about chunking and overlap, plus D12 about grounding generation in retrieved documents. It produced a prompt that asks a generator to answer from evidence and cite source IDs. The offline lab deliberately does not invent an LLM answer.

## Not executed / not validated at runtime

The following optional paths were not executed because they require packages, downloads, credentials, or user-supplied model files:

- `thenlper/gte-small` pretrained embeddings.
- FAISS indexing with pretrained embeddings.
- Sentence Transformers cross-encoder reranking.
- Sentence Transformers retriever fine-tuning.
- Cohere API embed/rerank/chat calls (requires `COHERE_API_KEY`; may incur charges).
- Local GGUF generation (requires a user-supplied model file and `llama-cpp-python`).

These optional scripts compile, but successful runtime inference is not claimed.

## Limitations

- Offline dense vectors use TF-IDF + TruncatedSVD; they are not learned semantic embeddings.
- Offline reranking is a transparent heuristic; it is not a cross-encoder.
- Query rewriting, multi-query, multi-hop, and routing examples are deterministic demonstrations, not an autonomous LLM agent.
- Citation precision/recall in the offline lab are set-overlap calculations. They do not determine whether cited passages actually entail individual claims.
- The small corpus and qrels are for learning code flow, not benchmarking.
