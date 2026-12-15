# Chapter 2 — Validation Results

## Offline checks performed

- `scripts/run_all_offline.py` executed successfully without manual `PYTHONPATH` setup.
- Tokenization demo ran whitespace, regex teaching baseline, and UTF-8 byte examples.
- Gensim Word2Vec trained on the included 20-playlist synthetic sequence dataset (32 dimensions, skip-gram, negative sampling).
- Song recommendations generated for the default sample song `s001`.
- Mean-Word2Vec sentence vectors generated for the five demo sentences hardcoded in `src/chapter2_tools.py` (`make_sentence_embedding_demo`), with Word2Vec trained on the included 30-line `data/sample_corpus.txt`; cosine-similarity matrix saved.
- Five source notebooks were executed successfully in offline mode; executed copies are in `notebooks/executed/`.
- Python scripts compiled; notebook files pass nbformat validation.
- Interactive HTML JavaScript syntax checked.
- ZIP archive integrity checked.

## Optional paths not runtime-tested in this environment

The build environment does not have `transformers` or `sentence-transformers` installed and has no network access to download checkpoints. The following paths are included but **not runtime-tested here**: BERT/GPT-2/Phi-3 tokenizer comparison, DistilBERT contextual token embeddings, GloVe pretrained word vectors, `all-mpnet-base-v2` sentence embeddings, and downloading the original Yes Complete playlist files.

## Interpretation cautions

The included playlists and corpus are synthetic teaching data. A small Word2Vec model trained on them demonstrates the mechanics of embeddings and nearest-neighbor recommendation; similarity scores are not a quality benchmark and should not be interpreted as production recommendations. The mean-Word2Vec sentence baseline is not equivalent to a pretrained contextual sentence embedding model.
