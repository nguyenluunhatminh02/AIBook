"""Reusable helpers for the Chapter 2 Tokens & Embeddings labs.

The offline path is self-contained. Hugging Face / SentenceTransformers paths
are optional and download model files only when explicitly requested.
"""
from __future__ import annotations
import re
from pathlib import Path
from typing import Iterable, Sequence
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

TOKEN_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)

def whitespace_tokens(text: str) -> list[str]:
    return text.split()

def regex_tokens(text: str) -> list[str]:
    """Simple, explainable regex baseline; NOT a learned BPE tokenizer."""
    return TOKEN_RE.findall(text)

def utf8_byte_tokens(text: str) -> list[str]:
    """Return UTF-8 bytes as two-digit hexadecimal tokens."""
    return [f"{b:02x}" for b in text.encode('utf-8')]

def train_playlist_word2vec(data_dir: Path, vector_size: int = 32, seed: int = 42):
    from gensim.models import Word2Vec
    playlists_df = pd.read_csv(data_dir / 'mini_playlists.csv')
    sentences = [str(s).split() for s in playlists_df['song_ids']]
    model = Word2Vec(
        sentences=sentences, vector_size=vector_size, window=4,
        min_count=1, workers=1, sg=1, negative=5, epochs=150,
        seed=seed
    )
    return model, playlists_df

def mean_sentence_vector(words: Sequence[str], keyed_vectors) -> np.ndarray:
    vectors = [keyed_vectors[w] for w in words if w in keyed_vectors]
    if not vectors:
        return np.zeros(keyed_vectors.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0)

def recommend_songs(song_id: str, model, metadata: pd.DataFrame, topn: int = 5) -> pd.DataFrame:
    if song_id not in model.wv:
        raise KeyError(f"Unknown song id: {song_id}")
    similar = model.wv.most_similar(song_id, topn=min(topn + 1, len(model.wv)))
    recs = [(sid, float(score)) for sid, score in similar if sid != song_id][:topn]
    result = pd.DataFrame(recs, columns=['song_id', 'cosine_similarity'])
    return result.merge(metadata, on='song_id', how='left')

def make_sentence_embedding_demo(data_dir: Path):
    """Train local word vectors and average them for small sentence embeddings."""
    from gensim.models import Word2Vec
    lines = (data_dir / 'sample_corpus.txt').read_text(encoding='utf-8').splitlines()
    tokenized = [regex_tokens(s.lower()) for s in lines]
    model = Word2Vec(tokenized, vector_size=64, window=4, min_count=1,
                     workers=1, sg=1, negative=5, epochs=120, seed=42)
    sentences = [
        "a tokenizer splits text into tokens",
        "language models process tokens and predict text",
        "music playlists contain sequences of songs",
        "a recommender can find related songs using vector similarity",
        "classical music includes orchestra strings and piano",
    ]
    vectors = np.vstack([mean_sentence_vector(regex_tokens(s.lower()), model.wv) for s in sentences])
    sim = cosine_similarity(vectors)
    return sentences, vectors, sim, model

def compare_hf_tokenizers(text: str, model_ids: Sequence[str]) -> pd.DataFrame:
    """Optional remote path requiring transformers + internet access."""
    from transformers import AutoTokenizer
    rows = []
    for model_id in model_ids:
        tok = AutoTokenizer.from_pretrained(model_id)
        enc = tok(text, add_special_tokens=True)
        rows.append({
            'model_id': model_id,
            'token_count_including_special': len(enc['input_ids']),
            'tokens': tok.convert_ids_to_tokens(enc['input_ids']),
            'input_ids': enc['input_ids'],
            'special_tokens': tok.special_tokens_map,
        })
    return pd.DataFrame(rows)

def contextualize_text(texts: Sequence[str], model_id: str = 'distilbert/distilbert-base-uncased'):
    """Optional contextual token representations from a pretrained encoder."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()
    batch = tokenizer(list(texts), padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    outputs = []
    for i, text in enumerate(texts):
        ids = batch['input_ids'][i].tolist()
        toks = tokenizer.convert_ids_to_tokens(ids)
        mask = batch['attention_mask'][i].bool()
        vecs = hidden[i][mask].cpu().numpy()
        outputs.append({'text': text, 'tokens': toks[:len(vecs)], 'vectors': vecs})
    return outputs

def sentence_transformer_embeddings(texts: Sequence[str], model_id: str = 'sentence-transformers/all-mpnet-base-v2'):
    """Optional pretrained sentence/document embedding model from the book."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_id)
    return model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
