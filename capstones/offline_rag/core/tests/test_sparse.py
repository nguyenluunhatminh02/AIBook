"""Tests for the BM25 sparse index and its tokenizer."""

from __future__ import annotations

from core.models import Chunk
from core.sparse import BM25Index, tokenize


def _chunk(text: str, cid: str, source: str = "doc.txt") -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=source,
        source=source,
        text=text,
        start=0,
        end=len(text),
        index=0,
    )


def test_tokenize_lowercases_and_keeps_vietnamese() -> None:
    """Unicode words survive; case is folded."""
    tokens = tokenize("Quá trình học machine Learning")
    assert "quá" in tokens
    assert "trình" in tokens
    assert "learning" in tokens
    assert "Learning" not in tokens


def test_tokenize_splits_code_identifiers() -> None:
    """camelCase and snake_case identifiers emit sub-tokens too."""
    tokens = tokenize("model = GridSearchCV(max_depth=3)")
    assert "gridsearchcv" in tokens
    assert "grid" in tokens  # camel split
    assert "search" in tokens
    assert "cv" in tokens
    assert "max_depth" in tokens
    assert "max" in tokens
    assert "depth" in tokens


def test_bm25_ranks_matching_document_first() -> None:
    """The document containing the query term ranks first."""
    index = BM25Index()
    index.fit(
        [
            _chunk("Chỉ số accuracy của mô hình trên tập validation.", "aaaaaaaaaaaa"),
            _chunk("GridSearchCV thực hiện tìm kiếm lưới siêu tham số.", "bbbbbbbbbbbb"),
            _chunk("Overfitting xảy ra khi mô hình quá phức tạp.", "cccccccccccc"),
        ]
    )
    results = index.search("GridSearchCV", k=2)
    assert results
    assert results[0].chunk.chunk_id == "bbbbbbbbbbbb"
    assert results[0].score > 0


def test_bm25_empty_query_or_index_returns_empty() -> None:
    """Empty index / blank query / unknown terms → empty result list."""
    index = BM25Index()
    assert index.search("anything") == []
    index.fit([_chunk("một hai ba", "aaaaaaaaaaaa")])
    assert index.search("") == []
    assert index.search("   ") == []
    assert index.search("zzzznotpresent") == []


def test_bm25_k_bounds_results() -> None:
    """k caps the number of results; k<=0 returns []."""
    chunks = [_chunk(f"nội dung số {i} có từ chung chung", f"{i:012d}") for i in range(5)]
    index = BM25Index()
    index.fit(chunks)
    assert len(index.search("nội dung", k=3)) == 3
    assert index.search("nội dung", k=0) == []


def test_bm25_refit_clears_previous_state() -> None:
    """Re-fitting replaces the corpus entirely (idempotent rebuild)."""
    index = BM25Index()
    index.fit([_chunk("alpha beta", "aaaaaaaaaaaa")])
    assert index.size == 1
    index.fit([_chunk("gamma delta", "bbbbbbbbbbbb")])
    assert index.size == 1
    assert index.search("alpha") == []
    assert index.search("gamma")[0].chunk.chunk_id == "bbbbbbbbbbbb"


def test_bm25_prefers_more_query_terms_matched() -> None:
    """A document matching two query terms beats one matching a single term."""
    index = BM25Index()
    index.fit(
        [
            _chunk("support vector machine chỉ dùng kernel linear.", "aaaaaaaaaaaa"),
            _chunk("marginal benefit của regularization là giảm overfitting.", "bbbbbbbbbbbb"),
            _chunk("maximum margin và support vector giải thích SVM rõ hơn.", "cccccccccccc"),
        ]
    )
    results = index.search("maximum margin support", k=3)
    assert results[0].chunk.chunk_id == "cccccccccccc"
