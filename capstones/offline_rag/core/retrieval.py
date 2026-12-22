"""Dense, sparse and hybrid (RRF) retrieval.

Hybrid search fuses the dense (cosine) and sparse (BM25) rankings with
Reciprocal Rank Fusion — a rank-based, scale-free combiner, so raw BM25
scores can never drown out cosine similarities (the classic naive-average
failure mode). Default ``rrf_k = 60`` follows the literature.
"""

from __future__ import annotations

import logging
from typing import Literal

from .config import RAGConfig
from .embeddings import Embedder
from .exceptions import RetrievalError
from .models import RetrievedChunk, ScoredChunk
from .sparse import BM25Index
from .vectorstore import VectorStore

__all__ = ["HybridRetriever", "RetrieveMode", "rrf_fuse"]

logger = logging.getLogger(__name__)

RetrieveMode = Literal["hybrid", "dense", "sparse"]


def rrf_fuse(
    rankings: list[list[ScoredChunk]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse several ranked lists with Reciprocal Rank Fusion.

    ``score(d) = sum over lists where d appears of 1 / (k + rank(d))`` with
    0-based ranks. Duplicated ids across lists accumulate score; ties are
    broken by ``chunk_id`` for deterministic output.

    Args:
        rankings: Ranked lists (best first); empty lists are allowed.
        k: RRF smoothing constant (``k=60`` is the standard default).

    Returns:
        ``(chunk_id, rrf_score)`` pairs sorted by descending score.

    Raises:
        RetrievalError: If ``k < 1``.
    """
    if k < 1:
        raise RetrievalError(f"rrf k must be >= 1, got {k}")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            # Standard RRF uses 1-based ranks: score += 1 / (k + rank).
            scores[item.chunk.chunk_id] = scores.get(item.chunk.chunk_id, 0.0) + 1.0 / (
                k + rank + 1
            )
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


class HybridRetriever:
    """Retriever combining a dense vector store and a BM25 index.

    Args:
        embedder: Embedding backend for the dense path.
        store: Vector store holding document embeddings.
        bm25: Sparse BM25 index (kept fitted by the pipeline).
        config: Pipeline configuration (mode, candidate counts, rrf_k).

    Raises:
        RetrievalError: If any dependency is missing.
    """

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        bm25: BM25Index,
        config: RAGConfig,
    ) -> None:
        """Validate dependencies and store them."""
        if embedder is None or store is None or bm25 is None or config is None:
            raise RetrievalError("HybridRetriever requires embedder, store, bm25 and config")
        self.embedder = embedder
        self.store = store
        self.bm25 = bm25
        self.config = config

    def _dense(self, query: str, k: int) -> list[ScoredChunk]:
        """Run the dense (embedding) path."""
        vector = self.embedder.embed_query(query)
        return self.store.query(vector, k)

    def _sparse(self, query: str, k: int) -> list[ScoredChunk]:
        """Run the sparse (BM25) path."""
        return self.bm25.search(query, k)

    def retrieve(
        self,
        query: str,
        *,
        k: int | None = None,
        mode: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-``k`` chunks for ``query``.

        Args:
            query: Raw user query (must be non-blank).
            k: Result count override (defaults to ``config.top_k``).
            mode: ``hybrid``/``dense``/``sparse`` override.

        Returns:
            :class:`~core.models.RetrievedChunk` list, best first, with
            ``rank`` populated. Dense/sparse raw scores are attached to the
            fields that contributed to the ranking.

        Raises:
            RetrievalError: If the query is blank, the mode unknown, or a
                backend fails.
        """
        if not query or not query.strip():
            raise RetrievalError("Query must be a non-blank string")
        resolved_mode = mode or self.config.retrieve_mode
        if resolved_mode not in ("hybrid", "dense", "sparse"):
            raise RetrievalError(f"Unknown retrieve mode: {resolved_mode!r}")
        top_k = self.config.top_k if k is None else k
        if top_k < 1:
            raise RetrievalError(f"k must be >= 1, got {top_k}")

        try:
            if resolved_mode == "dense":
                scored = self._dense(query, top_k)
                return [
                    RetrievedChunk(chunk=s.chunk, score=s.score, dense_score=s.score, rank=i)
                    for i, s in enumerate(scored)
                ]
            if resolved_mode == "sparse":
                scored = self._sparse(query, top_k)
                return [
                    RetrievedChunk(chunk=s.chunk, score=s.score, sparse_score=s.score, rank=i)
                    for i, s in enumerate(scored)
                ]
            return self._hybrid(query, top_k)
        except RetrievalError:
            raise
        except Exception as exc:
            raise RetrievalError(f"Retrieval failed ({resolved_mode}): {exc}") from exc

    def _hybrid(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Fuse dense and sparse candidate lists with RRF."""
        dense_hits = self._dense(query, self.config.dense_k)
        sparse_hits = self._sparse(query, self.config.sparse_k)
        fused = rrf_fuse([dense_hits, sparse_hits], k=self.config.rrf_k)

        by_id: dict[str, ScoredChunk] = {}
        for item in [*dense_hits, *sparse_hits]:
            # First occurrence wins for the raw score; both lists are checked
            # below for the per-path raw scores.
            by_id.setdefault(item.chunk.chunk_id, item)

        dense_scores = {s.chunk.chunk_id: s.score for s in dense_hits}
        sparse_scores = {s.chunk.chunk_id: s.score for s in sparse_hits}

        results: list[RetrievedChunk] = []
        for rank, (chunk_id, rrf_score) in enumerate(fused[:top_k]):
            item = by_id[chunk_id]
            results.append(
                RetrievedChunk(
                    chunk=item.chunk,
                    score=rrf_score,
                    dense_score=dense_scores.get(chunk_id),
                    sparse_score=sparse_scores.get(chunk_id),
                    rank=rank,
                )
            )
        logger.debug(
            "Hybrid retrieve: dense=%d sparse=%d fused=%d returned=%d",
            len(dense_hits),
            len(sparse_hits),
            len(fused),
            len(results),
        )
        return results
