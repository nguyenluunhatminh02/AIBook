# Chapter 2 scope map

Source: _Hands-On Large Language Models_, Chapter 2, “Tokens and Embeddings” (PDF supplied in this conversation), plus the official companion notebook.

| Book topic | Practice files in this package | Notes |
|---|---|---|
| LLM tokenization and token IDs | `notebooks/01_tokenization_and_tokenizers.ipynb`, `scripts/tokenization_demo.py` | Includes simple offline baselines and optional real pretrained tokenizers. |
| Word/subword/character/byte tokenization | Notebook 01 | Teaching comparisons; regex baseline is not BPE or WordPiece. |
| Tokenizer methods, parameters, domain | Notebook 01 | BPE, WordPiece, SentencePiece; vocabulary, special tokens, casing, data domain. |
| Compare trained tokenizers | `scripts/tokenization_demo.py --hf` | Optional BERT cased/uncased, GPT-2, and Phi-3 tokenizer downloads; tokenizer-only path. |
| Token embeddings and embedding matrix | Notebook 02 | Small illustrative lookup table, not a pretrained model. |
| Contextualized token embeddings | Notebook 02; `scripts/contextual_embeddings.py` | Optional pretrained DistilBERT path with a matching tokenizer. The official notebook demonstrates DeBERTa. |
| Sentence/document embeddings | Notebook 04; `scripts/sentence_embeddings_demo.py` | Mean Word2Vec offline baseline; optional all-mpnet-base-v2 pretrained model. |
| Pretrained Word2Vec/GloVe | Notebook 03 | Optional 66 MB GloVe download with Gensim, as in official notebook. |
| Word2Vec, skip-gram, negative sampling | Notebook 03 | Train a small skip-gram Word2Vec model locally. |
| Song recommendation using embeddings | Notebook 03; `scripts/word2vec_song_recommender.py` | Offline synthetic playlist data, not original book dataset. |

## Scope boundary

This chapter introduces the tokenization and embedding concepts. It does not teach the full Transformer forward pass (Chapter 3), classification pipelines (Chapter 4), text clustering (Chapter 5), or semantic retrieval systems (Chapter 8).
