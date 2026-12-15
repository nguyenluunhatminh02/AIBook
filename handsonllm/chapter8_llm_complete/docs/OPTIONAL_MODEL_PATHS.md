# Optional Model-Backed Paths

These labs are deliberately separated from the default offline path.

## 1. Pretrained dense embeddings

`SentenceTransformerIndex` uses `thenlper/gte-small` via Sentence Transformers. Run:

```bash
pip install -r requirements-full.txt
python scripts/optional_sentence_transformer.py
```

This downloads model weights and uses actual pretrained text embeddings. Do not compare its scores directly with the TF-IDF/SVD proxy as if both were the same model class.

## 2. FAISS nearest-neighbor index

```bash
python scripts/optional_faiss_index.py
```

This uses pretrained GTE embeddings and `faiss.IndexFlatIP` with normalized vectors, so inner product corresponds to cosine similarity. The example is exact flat search; the FAISS library also supports approximate index structures.

## 3. Learned cross-encoder

```bash
python scripts/optional_cross_encoder.py
```

This downloads `cross-encoder/ms-marco-MiniLM-L-6-v2` and scores each query/candidate pair together. It is a true learned reranker, unlike the offline heuristic.

## 4. Retriever fine-tuning

```bash
python scripts/optional_finetune_retriever.py --epochs 1 --batch-size 4
```

The script demonstrates query-positive-document training with `MultipleNegativesRankingLoss`. Its tiny synthetic pairs are for code comprehension only. A useful production model needs large, diverse, domain-relevant training/evaluation data, hard negatives, careful split design, and held-out metrics.

## 5. Cohere v2 pipeline

```bash
pip install -r requirements-api.txt
export COHERE_API_KEY="..."
python scripts/optional_cohere_rag.py
```

This script embeds documents and the query with separate `search_document` / `search_query` input types, retrieves a shortlist, reranks it, and passes selected documents to Cohere Chat for grounded generation with citations. Calls are billable according to the provider's plan and usage.

## 6. Local GGUF RAG

```bash
pip install -r requirements-llm.txt
python scripts/optional_gguf_rag.py --model /path/to/model.gguf
```

The script uses the offline retrieval index, creates an evidence prompt, and calls a local GGUF model via `llama-cpp-python`. You supply the model file and choose CPU/GPU settings that match your environment.
