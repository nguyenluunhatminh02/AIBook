"""Tests for dense/sparse/hybrid retrieval and RRF fusion."""

from __future__ import annotations

import pytest
from core.config import RAGConfig
from core.embeddings import HashingEmbedder
from core.exceptions import RetrievalError
from core.models import Chunk, ScoredChunk
from core.retrieval import HybridRetriever, rrf_fuse
from core.sparse import BM25Index
from core.vectorstore import InMemoryVectorStore


def _chunk(text: str, cid: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id="doc",
        source="doc.txt",
        text=text,
        start=0,
        end=len(text),
        index=0,
    )


def _scored(*ids: str) -> list[ScoredChunk]:
    return [
        ScoredChunk(chunk=_chunk(f"text {i}", i), score=1.0 - n * 0.1) for n, i in enumerate(ids)
    ]


def test_rrf_fusion_sums_reciprocal_ranks() -> None:
    """RRF score = Σ 1/(k+rank); documents in both lists rise to the top."""
    dense = _scored("a", "b", "c")
    sparse = _scored("b", "a", "d")
    fused = rrf_fuse([dense, sparse], k=60)
    scores = dict(fused)
    expected_a = 1 / 61 + 1 / 62
    expected_b = 1 / 62 + 1 / 61
    expected_c = 1 / 63
    expected_d = 1 / 63
    assert scores["a"] == pytest.approx(expected_a)
    assert scores["b"] == pytest.approx(expected_b)
    # a and b tie; deterministic tie-break by chunk_id puts "a" first.
    assert fused[0][0] == "a"
    assert fused[1][0] == "b"
    assert scores["c"] == pytest.approx(expected_c)
    assert scores["d"] == pytest.approx(expected_d)


def test_rrf_dedups_across_lists() -> None:
    """The same chunk_id appearing twice yields a single fused entry."""
    fused = rrf_fuse([_scored("x"), _scored("x")], k=60)
    assert len(fused) == 1
    chunk_id, score = fused[0]
    assert chunk_id == "x"
    assert score == pytest.approx(2 / 61)


def test_rrf_rejects_invalid_k() -> None:
    """k < 1 raises RetrievalError."""
    with pytest.raises(RetrievalError, match="rrf k"):
        rrf_fuse([_scored("a")], k=0)


def _build_retriever(config: RAGConfig | None = None) -> HybridRetriever:
    """Build a retriever over three hand-crafted chunks."""
    embedder = HashingEmbedder(dimension=64)
    store = InMemoryVectorStore()
    chunks = [
        _chunk("GridSearchCV tìm kiếm lưới siêu tham số tối ưu.", "aaaaaaaaaaaa"),
        _chunk("Overfitting là hiện tượng mô hình học thuộc dữ liệu.", "bbbbbbbbbbbb"),
        _chunk("SVM tìm đường biên có margin tối đa giữa hai lớp.", "cccccccccccc"),
    ]
    vectors = embedder.embed_documents([c.text for c in chunks])
    store.upsert(list(zip(chunks, vectors, strict=False)))
    bm25 = BM25Index()
    bm25.fit(chunks)
    return HybridRetriever(embedder, store, bm25, config or RAGConfig())


def test_dense_mode_returns_scored_results() -> None:
    """Dense mode populates dense_score and leaves sparse_score None."""
    retriever = _build_retriever(RAGConfig(retrieve_mode="dense"))
    results = retriever.retrieve("GridSearchCV hyperparameter", k=2)
    assert 1 <= len(results) <= 2
    assert results[0].dense_score is not None
    assert results[0].sparse_score is None
    assert [r.rank for r in results] == list(range(len(results)))


def test_sparse_mode_returns_scored_results() -> None:
    """Sparse mode populates sparse_score and leaves dense_score None."""
    retriever = _build_retriever(RAGConfig(retrieve_mode="sparse"))
    results = retriever.retrieve("overfitting", k=2)
    assert results
    assert results[0].sparse_score is not None
    assert results[0].dense_score is None
    assert results[0].chunk.chunk_id == "bbbbbbbbbbbb"


def test_hybrid_mode_fuses_both_paths() -> None:
    """Hybrid mode returns RRF scores with both raw scores attached when present."""
    retriever = _build_retriever(RAGConfig(retrieve_mode="hybrid"))
    results = retriever.retrieve("GridSearchCV overfitting", k=3)
    assert results
    assert results[0].dense_score is not None or results[0].sparse_score is not None
    # RRF scores are small and rank-based: strictly positive, decreasing.
    scores = [r.score for r in results]
    assert all(s > 0 for s in scores)
    assert scores == sorted(scores, reverse=True)


def test_mode_override_wins_over_config() -> None:
    """Explicit mode argument overrides the configured default."""
    retriever = _build_retriever(RAGConfig(retrieve_mode="hybrid"))
    results = retriever.retrieve("overfitting", mode="sparse")
    assert results[0].dense_score is None
    assert results[0].sparse_score is not None


def test_blank_query_rejected() -> None:
    """Blank queries raise RetrievalError."""
    retriever = _build_retriever()
    with pytest.raises(RetrievalError, match="non-blank"):
        retriever.retrieve("   ")


def test_unknown_mode_rejected() -> None:
    """Unknown modes raise RetrievalError."""
    retriever = _build_retriever()
    with pytest.raises(RetrievalError, match="Unknown retrieve mode"):
        retriever.retrieve("query", mode="magic")


def test_k_must_be_positive() -> None:
    """k < 1 raises RetrievalError."""
    retriever = _build_retriever()
    with pytest.raises(RetrievalError, match="k must be"):
        retriever.retrieve("query", k=0)


def test_empty_store_returns_empty_list() -> None:
    """Retrieving from an empty store returns [] (no exception)."""
    embedder = HashingEmbedder(dimension=16)
    store = InMemoryVectorStore()
    bm25 = BM25Index()
    retriever = HybridRetriever(embedder, store, bm25, RAGConfig())
    assert retriever.retrieve("anything", mode="dense") == []
    assert retriever.retrieve("anything", mode="hybrid") == []
