# Chapter 2 — Tokens and Embeddings (Complete Practice Package)

This package is a source-aligned learning implementation for **Chapter 2 of _Hands-On Large Language Models_ (Jay Alammar & Maarten Grootendorst, O'Reilly, 2024)**. It is not a copy of the authors' notebook. It provides self-contained offline labs and optional pretrained-model sections.

## What is covered

1. Tokenization: word/subword/character/byte granularities; BPE and WordPiece context; tokenizer design choices, vocabulary, special tokens, casing, and training domain.
2. Token embeddings: token IDs as vocabulary lookup indices and embedding matrices.
3. Contextualized token embeddings: optional extraction from a pretrained encoder; same surface word in different contexts.
4. Sentence/document embeddings: pooled local baseline and optional `sentence-transformers/all-mpnet-base-v2`.
5. Word embeddings beyond LLMs: GloVe / Word2Vec, skip-gram, negative sampling, and song recommendation using playlist sequences.

## Package contents

- `notebooks/`: five notebooks, intended to be run in order, plus five executed copies in `notebooks/executed/`.
- `scripts/`: standalone Python demos.
- `src/chapter2_tools.py`: shared reusable helpers.
- `data/`: small offline corpus, mini playlist sequences, and song metadata.
- `outputs/`: generated CSV/JSON/PNG artifacts, plus `.npy` arrays and Word2Vec `.model` files, after running offline labs.
- `docs/CHAPTER2_SCOPE.md`: mapping of this package to the book's chapter.
- `EXERCISES.md`: review prompts and exercises.

## Quick start (Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all_offline.py
jupyter lab notebooks
```

Run from the extracted project root so imports and `data/` paths resolve.

## Optional model-backed labs

The main offline path does not download model weights. These optional labs require internet access on first run:

```bash
# Compare real BERT and GPT-2 tokenizers
python scripts/tokenization_demo.py --hf

# Choose an explicit tokenizer set
python scripts/tokenization_demo.py --hf --models bert-base-cased gpt2 microsoft/Phi-3-mini-4k-instruct

# Extract contextual token embeddings from DistilBERT
python scripts/contextual_embeddings.py

# Use the book's sentence embedding model
python scripts/sentence_embeddings_demo.py --pretrained
```

For these, install the optional dependencies first:

```bash
pip install -r requirements-llm.txt
```

The model-backed paths download checkpoints into the Hugging Face cache. They do not train or fine-tune the models. For the pretrained sentence embedding example, the package uses the book's `sentence-transformers/all-mpnet-base-v2` model (768-dimensional output). The official notebook also demonstrates loading Phi-3 and comparing trained tokenizers; a full Phi-3 model download is deliberately not part of the offline default because it is significantly larger than tokenizer-only downloads.

## Data provenance

`mini_playlists.csv`, `song_metadata.csv`, and `sample_corpus.txt` are small **synthetic teaching data** created for this package so the recommender demo can run offline. They are not the original Million Playlist / Yes Complete data used in the official notebook. The official notebook downloads its playlist and metadata files from Google Cloud Storage. See the links below if you want to run the original-data version.

## Official source material

- Book companion repository: https://github.com/HandsOnLLM/Hands-On-Large-Language-Models
- Official Chapter 2 notebook: https://github.com/HandsOnLLM/Hands-On-Large-Language-Models/blob/main/chapter02/Chapter%202%20-%20Tokens%20and%20Token%20Embeddings.ipynb
- Chapter 2 directory: https://github.com/HandsOnLLM/Hands-On-Large-Language-Models/tree/main/chapter02

This package is an original teaching implementation aligned to the topics and workflow of the book. Refer to the official repository for the authors' current code and updates.
