# Chapter 8 — Semantic Search and Retrieval-Augmented Generation

Code companion for **Hands-On Large Language Models** by Jay Alammar and Maarten Grootendorst.

This package follows the chapter's progression: dense retrieval, chunking, nearest-neighbor indexes, retrieval fine-tuning, reranking, retrieval evaluation, grounded generation/RAG, advanced RAG patterns, and RAG evaluation.

## Package contents

- 8 Jupyter notebooks (`notebooks/`) covering the chapter in order.
- Offline Python labs (`scripts/01_*.py`–`scripts/09_*.py`) that run without model downloads or API keys.
- Optional pretrained integrations for Sentence Transformers/GTE, FAISS, cross-encoder reranking, retriever fine-tuning, Cohere v2, and local GGUF generation.
- An original 24-document teaching corpus with 10 query/relevance examples (`data/`).
- Experiment outputs and charts (`outputs/`).

## Important: offline versus model-backed labs

The default environment is deliberately lightweight and offline-friendly.

- **Offline dense-vector proxy:** `TfidfVectorizer + TruncatedSVD`. This demonstrates how query/document vectors and nearest-neighbor ranking work, but it is **not a pretrained semantic embedding model**.
- **BM25:** a small local implementation for lexical retrieval.
- **Hybrid retrieval:** combines rankings with Reciprocal Rank Fusion (RRF).
- **Reranking:** the default lab uses a transparent heuristic score. It is **not a learned cross-encoder**.
- **RAG offline mode:** retrieves and displays evidence, keeps source IDs, and builds the prompt. It does **not** generate an LLM answer.
- **Advanced RAG offline mode:** query rewrite, multi-query, multi-hop, and routing are deterministic teaching demonstrations, not autonomous LLM agents.

The optional model-backed scripts use pretrained GTE/cross-encoder models, Cohere's API, FAISS, or a local GGUF model. These require extra packages, model downloads, hardware, or credentials and have not been executed as part of the offline validation.

## Install on Linux

```bash
unzip chapter8_llm_complete.zip
cd chapter8_llm_complete

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run all offline labs and generate all outputs:

```bash
python scripts/run_all_offline.py
```

Run one lab:

```bash
python run_chapter8.py chunking
python run_chapter8.py dense
python run_chapter8.py hybrid
python run_chapter8.py rerank
python run_chapter8.py evaluate
python run_chapter8.py rag
python run_chapter8.py advanced
python run_chapter8.py rag-eval
```

Open the notebooks:

```bash
jupyter lab notebooks
```

## Optional pretrained integrations

### GTE embeddings, FAISS, cross-encoder, retriever fine-tuning

```bash
pip install -r requirements-full.txt

# Use thenlper/gte-small for actual pretrained dense embeddings
python scripts/optional_sentence_transformer.py

# Build a FAISS index over the example archive
python scripts/optional_faiss_index.py

# Use a learned cross-encoder on a BM25 shortlist
python scripts/optional_cross_encoder.py

# Fine-tune a small retriever on the included query/document teaching pairs
python scripts/optional_finetune_retriever.py --epochs 1 --batch-size 4
```

These scripts download model weights on first use. The tiny fine-tuning dataset is a code walkthrough only; it is not enough to produce a production retriever.

### Cohere v2: Embed → Retrieve → Rerank → Chat with citations

Install and configure the SDK:

```bash
pip install -r requirements-api.txt
export COHERE_API_KEY="your-key"
# Optional model overrides:
export COHERE_EMBED_MODEL="embed-v5.0-fast"
export COHERE_RERANK_MODEL="rerank-v5.0-fast"
export COHERE_CHAT_MODEL="command-a-plus-05-2026"
python scripts/optional_cohere_rag.py
```

This makes external API calls and may incur usage charges. The script reads the API key from the environment; never hardcode or commit secrets.

### Local GGUF generation

```bash
pip install -r requirements-llm.txt
python scripts/optional_gguf_rag.py \
  --model /path/to/your-model.gguf \
  --question "Why do overlapping chunks help retrieval?" \
  --n-ctx 2048 \
  --n-gpu-layers 0
```

You must supply a compatible GGUF model yourself. Model weights are not included in the ZIP. GPU layer settings depend on your build and available hardware.

## Data and evaluation

`data/documents.csv` contains 24 short, original, synthetic teaching documents. `data/queries.csv` and `data/queries_and_relevance.json` contain 10 hand-authored queries and relevance judgments. The offline numbers in `outputs/retrieval_metrics_summary.csv` only describe this small teaching corpus; they are **not** benchmarks for real search systems or the book's full external corpus.

## Notebook map

| Notebook | Topics |
|---|---|
| 01 | Archive inspection, one-vector vs multi-vector, chunking and overlap |
| 02 | Dense retrieval, cosine similarity, optional GTE embeddings |
| 03 | BM25, hybrid retrieval, RRF, nearest-neighbor indexes |
| 04 | Two-stage retrieval, heuristic demonstration, optional cross-encoder |
| 05 | P@k, R@k, AP, MAP, MRR, nDCG |
| 06 | RAG context construction, citations, grounded prompt, offline evidence |
| 07 | Query rewriting, multi-query, multi-hop, query routing, agentic RAG concepts |
| 08 | Citation precision/recall, RAG evaluation and exercises |

## Compatibility notes

The book's notebook uses a specific historical stack of Cohere, LangChain, FAISS, llama-cpp-python, and sentence-transformers. Framework APIs evolve. This package keeps the core retrieval/RAG concepts framework-light, provides a current optional Cohere v2 example, and separates optional model dependencies from the offline labs.

See `docs/CHAPTER8_SCOPE.md`, `docs/OPTIONAL_MODEL_PATHS.md`, `CHAPTER8_RESULTS.md`, and `EXERCISES.md` for scope, validation limits, and practice work.
