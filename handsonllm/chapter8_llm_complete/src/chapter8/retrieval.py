"""Offline retrieval methods and optional pretrained embedding/reranking adapters."""
from __future__ import annotations
import re, math
from collections import Counter
from typing import Iterable
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    def __init__(self, documents: list[dict], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1, self.b = k1, b
        self.tokens = [words(d["title"] + " " + d["text"]) for d in documents]
        self.doc_lens = np.array([len(t) for t in self.tokens], dtype=float)
        self.avgdl = float(self.doc_lens.mean()) if len(self.doc_lens) else 0.0
        self.tf = [Counter(t) for t in self.tokens]
        df = Counter(token for row in self.tokens for token in set(row))
        n = len(documents)
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        q_tokens = set(words(query))
        scores = []
        for i, tf in enumerate(self.tf):
            score = 0.0
            dl = self.doc_lens[i]
            for term in q_tokens:
                if term not in tf:
                    continue
                freq = tf[term]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9))
                score += self.idf.get(term, 0.0) * (freq * (self.k1 + 1) / denom)
            scores.append(score)
        order = np.argsort(scores)[::-1][:top_k]
        return [{**self.documents[i], "score": float(scores[i]), "method": "bm25"} for i in order if scores[i] > 0]


class OfflineDenseIndex:
    """TF-IDF + SVD dense-vector proxy. This is not a pretrained semantic embedding model."""
    def __init__(self, documents: list[dict], n_components: int = 16):
        self.documents = documents
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        sparse = self.vectorizer.fit_transform([d["title"] + ". " + d["text"] for d in documents])
        max_components = max(1, min(n_components, sparse.shape[0] - 1, sparse.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=max_components, random_state=42)
        self.doc_vectors = normalize(self.svd.fit_transform(sparse))

    def embed(self, texts: list[str]) -> np.ndarray:
        return normalize(self.svd.transform(self.vectorizer.transform(texts)))

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        qv = self.embed([query])[0]
        scores = self.doc_vectors @ qv
        order = np.argsort(scores)[::-1][:top_k]
        return [{**self.documents[i], "score": float(scores[i]), "method": "offline_dense_proxy"} for i in order]


class SentenceTransformerIndex:
    """Optional true dense embeddings, requiring sentence-transformers and model download."""
    def __init__(self, documents: list[dict], model_name: str = "thenlper/gte-small"):
        from sentence_transformers import SentenceTransformer
        self.documents = documents
        self.model = SentenceTransformer(model_name)
        self.doc_vectors = self.model.encode([d["title"] + ". " + d["text"] for d in documents], normalize_embeddings=True, show_progress_bar=True)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        scores = self.doc_vectors @ self.embed([query])[0]
        order = np.argsort(scores)[::-1][:top_k]
        return [{**self.documents[i], "score": float(scores[i]), "method": "sentence_transformer"} for i in order]


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 60, top_n: int = 5) -> list[dict]:
    scores: dict[str, float] = {}
    source: dict[str, dict] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            doc_id = item["id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            source[doc_id] = item
    ranked = sorted(scores, key=scores.get, reverse=True)[:top_n]
    return [{**source[doc_id], "score": scores[doc_id], "method": "rrf"} for doc_id in ranked]


def chunk_text(text: str, chunk_size: int = 45, overlap: int = 8) -> list[str]:
    """Word-based chunker for labs; production systems should consider tokenizer-aware splitting."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    tokens = text.split()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(tokens), step):
        chunk = " ".join(tokens[start:start + chunk_size])
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(tokens):
            break
    return chunks


def normalize_scores(results: list[dict]) -> list[dict]:
    if not results:
        return []
    vals = np.array([r["score"] for r in results], dtype=float)
    lo, hi = float(vals.min()), float(vals.max())
    span = hi - lo
    return [{**r, "normalized_score": float((r["score"] - lo) / span) if span else 0.0} for r in results]


def heuristic_rerank(query: str, candidates: list[dict], dense_index: OfflineDenseIndex, bm25_index: BM25Index, top_k: int = 5) -> list[dict]:
    """Transparent heuristic demo; it is NOT a trained cross-encoder reranker."""
    qv = dense_index.embed([query])[0]
    dense_scores = {d["id"]: float(dense_index.doc_vectors[i] @ qv) for i, d in enumerate(dense_index.documents)}
    bm25_scores_raw = bm25_index.search(query, top_k=len(bm25_index.documents))
    bm25_scores = {d["id"]: d["score"] for d in bm25_scores_raw}
    bm = normalize_scores([{"id": d["id"], "score": bm25_scores.get(d["id"], 0.0)} for d in candidates])
    bm_norm = {d["id"]: d["normalized_score"] for d in bm}
    out = []
    for d in candidates:
        combined = 0.6 * dense_scores[d["id"]] + 0.4 * bm_norm[d["id"]]
        out.append({**d, "score": float(combined), "method": "heuristic_rerank"})
    return sorted(out, key=lambda x: x["score"], reverse=True)[:top_k]


def cross_encoder_rerank(query: str, candidates: list[dict], model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", top_k: int = 5) -> list[dict]:
    """Optional learned cross-encoder; downloads model weights on first use."""
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(model_name)
    pairs = [(query, d["title"] + ". " + d["text"]) for d in candidates]
    scores = model.predict(pairs)
    ranked = [{**d, "score": float(s), "method": "cross_encoder"} for d, s in zip(candidates, scores)]
    return sorted(ranked, key=lambda x: x["score"], reverse=True)[:top_k]
