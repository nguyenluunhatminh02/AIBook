"""Tests for generation backends and citation validation."""

from __future__ import annotations

import pytest
from core.exceptions import GenerationError
from core.generation import (
    REFUSAL_PHRASE,
    MockGenerator,
    OllamaGenerator,
    build_context_block,
    build_prompt,
    validate_citations,
)
from core.models import Chunk, RetrievedChunk


def _retrieved(text: str, cid: str, rank: int = 0) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=cid,
        doc_id="doc",
        source="doc.txt",
        text=text,
        start=0,
        end=len(text),
        index=rank,
    )
    return RetrievedChunk(chunk=chunk, score=0.5, dense_score=0.5, rank=rank)


def test_validate_citations_valid_and_dangling() -> None:
    """Marks inside 1..n are valid; out-of-range marks are dangling."""
    valid, dangling = validate_citations("Đáp án [S1] và [S2] nhưng [S9] sai.", 3)
    assert valid == [1, 2]
    assert dangling == [9]


def test_validate_citations_dedupes_and_keeps_order() -> None:
    """Repeated marks collapse; first appearance order is kept."""
    valid, dangling = validate_citations("[S2] rồi [S1] rồi [S2] lại [S4]", 2)
    assert valid == [2, 1]
    assert dangling == [4]


def test_validate_citations_none() -> None:
    """No marks → both lists empty."""
    assert validate_citations("Không có citation nào.", 3) == ([], [])


def test_build_context_block_numbers_contexts() -> None:
    """Context block renders [Sn] with source and chunk id."""
    contexts = [
        _retrieved("Nội dung một", "aaaaaaaaaaaa", 0),
        _retrieved("Nội dung hai", "bbbbbbbbbbbb", 1),
    ]
    block = build_context_block(contexts)
    assert block.startswith("[S1] (source: doc.txt, chunk: aaaaaaaaaaaa)")
    assert "[S2]" in block
    assert "Nội dung hai" in block


def test_build_prompt_contains_rules_and_context() -> None:
    """Prompt embeds cite-or-refuse rules, refusal phrase, context and question."""
    contexts = [_retrieved("SVM margin", "aaaaaaaaaaaa")]
    prompt = build_prompt("SVM là gì?", contexts)
    assert "[S1]" in prompt
    assert REFUSAL_PHRASE in prompt
    assert "SVM là gì?" in prompt
    assert "Không bịa thông tin" in prompt


def test_mock_generator_answers_with_valid_citation() -> None:
    """With contexts: extractive answer carrying a resolvable [S1]."""
    contexts = [_retrieved("Học máy là ngành trí tuệ nhân tạo.", "aaaaaaaaaaaa")]
    result = MockGenerator().generate("Học máy là gì?", contexts)
    assert not result.refused
    assert "[S1]" in result.answer
    assert result.citations == ["aaaaaaaaaaaa"]
    assert result.model == "mock"
    assert result.latency_ms >= 0


def test_mock_generator_refuses_without_contexts() -> None:
    """Empty contexts → frozen Vietnamese refusal phrase."""
    result = MockGenerator().generate("Câu hỏi ngoài corpus?", [])
    assert result.refused
    assert result.answer == REFUSAL_PHRASE
    assert result.citations == []


def test_mock_generator_rejects_blank_question() -> None:
    """Blank question raises GenerationError."""
    with pytest.raises(GenerationError, match="non-blank"):
        MockGenerator().generate("  ", [])


def test_ollama_empty_contexts_short_circuit_without_network(monkeypatch) -> None:
    """Empty contexts never touch the network (requests.post must not run)."""
    generator = OllamaGenerator("http://127.0.0.1:1", "tiny")

    def _boom(*_args, **_kwargs):  # pragma: no cover - must not execute
        raise AssertionError("network call attempted on empty contexts")

    monkeypatch.setattr(generator._requests, "post", _boom)
    result = generator.generate("question?", [])
    assert result.refused
    assert result.answer == REFUSAL_PHRASE


def test_ollama_rejects_blank_question() -> None:
    """Blank question raises before any HTTP call."""
    generator = OllamaGenerator()
    with pytest.raises(GenerationError, match="non-blank"):
        generator.generate("", [_retrieved("x", "aaaaaaaaaaaa")])
