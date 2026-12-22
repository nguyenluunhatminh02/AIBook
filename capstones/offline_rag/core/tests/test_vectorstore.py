"""Tests for vector store backends (in-memory always; Chroma when installed)."""

from __future__ import annotations

import pytest
from core.models import Chunk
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


def test_upsert_query_roundtrip() -> None:
    """Inserted chunks come back ordered by cosine similarity."""
    store = InMemoryVectorStore()
    a = _chunk("alpha text", "aaaaaaaaaaaa")
    b = _chunk("beta text", "bbbbbbbbbbbb")
    store.upsert([(a, [1.0, 0.0]), (b, [0.0, 1.0])])

    results = store.query([1.0, 0.0], k=2)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "aaaaaaaaaaaa"
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.0, abs=1e-6)


def test_upsert_same_id_is_idempotent() -> None:
    """Re-upserting the same chunk_id replaces, never duplicates."""
    store = InMemoryVectorStore()
    chunk = _chunk("v1", "aaaaaaaaaaaa")
    store.upsert([(chunk, [1.0, 0.0])])
    updated = _chunk("v1 updated", "aaaaaaaaaaaa")
    store.upsert([(updated, [0.5, 0.5])])
    assert store.count() == 1
    assert store.get_all()[0].text == "v1 updated"


def test_query_k_bounds_and_empty_store() -> None:
    """k caps results; empty store returns []."""
    store = InMemoryVectorStore()
    assert store.query([1.0, 0.0], k=5) == []
    store.upsert([(_chunk("a", "aaaaaaaaaaaa"), [1.0, 0.0])])
    assert len(store.query([1.0, 0.0], k=0)) == 0
    assert len(store.query([1.0, 0.0], k=10)) == 1


def test_contains_count_get_all_clear() -> None:
    """Lifecycle helpers behave as documented."""
    store = InMemoryVectorStore()
    store.upsert([(_chunk("a", "aaaaaaaaaaaa"), [1.0, 0.0])])
    assert store.contains("aaaaaaaaaaaa")
    assert not store.contains("zzzzzzzzzzzz")
    assert store.count() == 1
    assert len(store.get_all()) == 1
    store.clear()
    assert store.count() == 0
    assert not store.contains("aaaaaaaaaaaa")


def test_dimension_mismatch_raises() -> None:
    """Inconsistent embedding dimensions raise VectorStoreError."""
    from core.exceptions import VectorStoreError

    store = InMemoryVectorStore()
    store.upsert([(_chunk("a", "aaaaaaaaaaaa"), [1.0, 0.0])])
    with pytest.raises(VectorStoreError, match="dimension mismatch"):
        store.upsert([(_chunk("b", "bbbbbbbbbbbb"), [1.0, 0.0, 0.0])])


def test_zero_norm_vectors_score_zero() -> None:
    """Zero vectors never divide by zero — similarity is 0.0."""
    store = InMemoryVectorStore()
    store.upsert([(_chunk("a", "aaaaaaaaaaaa"), [0.0, 0.0])])
    results = store.query([1.0, 0.0], k=1)
    assert results[0].score == 0.0


def test_chroma_backend_roundtrip(tmp_path) -> None:
    """ChromaDB backend: upsert → query → get_all → contains (skipped if absent)."""
    chromadb = pytest.importorskip("chromadb")
    del chromadb  # import check only
    from core.vectorstore import ChromaVectorStore

    store = ChromaVectorStore(str(tmp_path / "chroma"), "test_collection")
    a = _chunk("chroma alpha", "aaaaaaaaaaaa")
    b = _chunk("chroma beta", "bbbbbbbbbbbb")
    store.upsert([(a, [1.0, 0.0]), (b, [0.0, 1.0])])

    assert store.count() == 2
    assert store.contains("aaaaaaaaaaaa")
    results = store.query([1.0, 0.0], k=1)
    assert results[0].chunk.chunk_id == "aaaaaaaaaaaa"
    assert results[0].score == pytest.approx(1.0, abs=1e-3)

    all_chunks = store.get_all()
    assert {c.chunk_id for c in all_chunks} == {"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
    assert all_chunks[0].text in {"chroma alpha", "chroma beta"}

    store.clear()
    assert store.count() == 0
