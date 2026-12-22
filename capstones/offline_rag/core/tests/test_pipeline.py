"""End-to-end pipeline tests (offline backends only)."""

from __future__ import annotations

from pathlib import Path

import pytest
from core.config import RAGConfig
from core.exceptions import DocumentLoadError
from core.generation import REFUSAL_PHRASE
from core.pipeline import RAGPipeline


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    """Two small markdown/text docs about ML topics."""
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "svm.md").write_text(
        "# SVM\n\n"
        "SVM tìm đường biên có margin tối đa giữa hai lớp dữ liệu.\n\n"
        "Các vector hỗ trợ nằm trên biên quyết định và định hình mô hình.\n\n"
        "Kernel trick cho phép SVM hoạt động trong không gian cao chiều.\n",
        encoding="utf-8",
    )
    (root / "overfitting.txt").write_text(
        "Overfitting xảy ra khi mô hình học thuộc nhiễu của tập huấn luyện.\n\n"
        "Regularization và kiểm định chéo giúp giảm overfitting.\n\n"
        "GridSearchCV tìm kiếm lưới siêu tham số để tối ưu mô hình.\n",
        encoding="utf-8",
    )
    return root


@pytest.fixture()
def pipeline() -> RAGPipeline:
    """Fully offline pipeline with small chunk budgets for fast tests."""
    config = RAGConfig(
        chunk_size=60,
        chunk_overlap=10,
        top_k=3,
        dense_k=5,
        sparse_k=5,
        embedding_dim=64,
        max_context_chunks=3,
    )
    return RAGPipeline(config)


def test_ingest_search_ask_end_to_end(pipeline: RAGPipeline, corpus: Path) -> None:
    """Ingest → search → ask produces a cited, non-refused answer."""
    report = pipeline.ingest_paths([corpus])
    assert report.documents == 2
    assert report.chunks > 0
    assert not report.errors

    hits = pipeline.search("margin tối đa của SVM", k=3)
    assert hits
    assert any("margin" in h.chunk.text.lower() or "svm" in h.chunk.text.lower() for h in hits)

    result = pipeline.ask("SVM dùng gì để tìm đường biên?", k=3)
    assert not result.refused
    assert result.answer != REFUSAL_PHRASE
    assert result.citations, "answer must carry at least one citation"
    # Citations must resolve to actual retrieved chunks.
    retrieved_ids = {c.chunk_id for c in result.contexts}
    assert set(result.citations) <= retrieved_ids


def test_reingest_is_idempotent(pipeline: RAGPipeline, corpus: Path) -> None:
    """Second ingest writes zero new chunks and keeps the same id set."""
    first = pipeline.ingest_paths([corpus])
    ids_first = {c.chunk_id for c in pipeline.store.get_all()}

    second = pipeline.ingest_paths([corpus])
    ids_second = {c.chunk_id for c in pipeline.store.get_all()}

    assert second.chunks == 0
    assert second.skipped == first.chunks
    assert ids_first == ids_second
    assert pipeline.store.count() == first.chunks


def test_empty_index_ask_refuses_without_llm(pipeline: RAGPipeline) -> None:
    """Asking before ingest returns the frozen refusal with no contexts."""
    result = pipeline.ask("Bất kỳ câu hỏi nào?")
    assert result.refused
    assert result.answer == REFUSAL_PHRASE
    assert result.citations == []
    assert result.contexts == []


def test_min_relevance_filter_triggers_refusal(corpus: Path) -> None:
    """A high min_relevance threshold filters everything → refusal."""
    config = RAGConfig(chunk_size=60, chunk_overlap=10, min_relevance=1.0, embedding_dim=64)
    pipeline = RAGPipeline(config)
    pipeline.ingest_paths([corpus])
    # RRF scores are far below 1.0, so every hit is filtered out.
    result = pipeline.ask("margin tối đa SVM")
    assert result.refused
    assert result.answer == REFUSAL_PHRASE


def test_sparse_mode_end_to_end(pipeline: RAGPipeline, corpus: Path) -> None:
    """RAG_RETRIEVE_MODE=sparse is honoured by search/ask."""
    pipeline.ingest_paths([corpus])
    hits = pipeline.search("GridSearchCV", mode="sparse")
    assert hits
    assert hits[0].dense_score is None
    assert hits[0].sparse_score is not None


def test_stats_reports_backends(pipeline: RAGPipeline, corpus: Path) -> None:
    """stats() exposes counts and backend names after ingest."""
    pipeline.ingest_paths([corpus])
    stats = pipeline.stats()
    assert stats["chunks"] == pipeline.store.count()
    assert stats["chunks"] > 0
    assert stats["retrieve_mode"] in {"hybrid", "dense", "sparse"}
    assert stats["fitted_bm25"] is True
    assert "hashing" in str(stats["embedding_backend"])


def test_clear_empties_index(pipeline: RAGPipeline, corpus: Path) -> None:
    """clear() drops chunks; subsequent ask refuses again."""
    pipeline.ingest_paths([corpus])
    assert pipeline.store.count() > 0
    pipeline.clear()
    assert pipeline.store.count() == 0
    assert pipeline.ask("câu hỏi").refused


def test_from_env_builds_offline_pipeline(monkeypatch) -> None:
    """RAG_* env vars drive from_config (sparse mode + small top_k)."""
    monkeypatch.setenv("RAG_RETRIEVE_MODE", "sparse")
    monkeypatch.setenv("RAG_TOP_K", "2")
    monkeypatch.setenv("RAG_EMBEDDING_DIM", "32")
    pipeline = RAGPipeline.from_config()
    assert pipeline.config.retrieve_mode == "sparse"
    assert pipeline.config.top_k == 2
    hits = pipeline.search("bất kỳ gì")
    assert isinstance(hits, list)  # empty index → []


def test_ingest_missing_path_raises(pipeline: RAGPipeline, tmp_path: Path) -> None:
    """Strict loaders: missing path propagates DocumentLoadError."""
    with pytest.raises(DocumentLoadError):
        pipeline.ingest_paths([tmp_path / "missing.txt"])


def test_generation_result_serialises_to_json(pipeline: RAGPipeline, corpus: Path) -> None:
    """GenerationResult.to_json round-trips the key fields."""
    import json

    pipeline.ingest_paths([corpus])
    result = pipeline.ask("Regularization chống overfitting như thế nào?")
    payload = json.loads(result.to_json())
    assert payload["answer"]
    assert isinstance(payload["citations"], list)
    assert payload["refused"] is False
    assert payload["contexts"]
