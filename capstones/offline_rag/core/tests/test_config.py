"""Tests for environment-driven configuration."""

from __future__ import annotations

import pytest
from core.config import RAGConfig
from core.exceptions import ConfigError


def test_defaults_are_offline_friendly() -> None:
    """Default config must need zero downloads (hashing + memory + mock)."""
    config = RAGConfig()
    assert config.embedding_backend == "hashing"
    assert config.vector_backend == "memory"
    assert config.llm_backend == "mock"
    assert config.retrieve_mode == "hybrid"
    assert config.rrf_k == 60
    assert config.offline is True


def test_from_env_overrides_values() -> None:
    """RAG_* variables override the corresponding fields."""
    env = {
        "RAG_TOP_K": "7",
        "RAG_RETRIEVE_MODE": "sparse",
        "RAG_OFFLINE": "false",
        "RAG_MIN_RELEVANCE": "0.25",
        "RAG_CHUNK_SIZE": "512",
        "RAG_CHUNK_OVERLAP": "128",
        "RAG_UNRELATED": "ignored",
    }
    config = RAGConfig.from_env(env)
    assert config.top_k == 7
    assert config.retrieve_mode == "sparse"
    assert config.offline is False
    assert config.min_relevance == 0.25
    assert config.chunk_size == 512
    assert config.chunk_overlap == 128


def test_from_env_ignores_unknown_and_keeps_defaults() -> None:
    """Absent variables keep defaults; unknown RAG_* keys are ignored."""
    config = RAGConfig.from_env({"RAG_NOT_A_FIELD": "x", "PATH": "/usr/bin"})
    assert config.top_k == RAGConfig().top_k
    assert config.embedding_backend == "hashing"


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"RAG_RETRIEVE_MODE": "magic"}, "retrieve_mode"),
        ({"RAG_TOP_K": "many"}, "top_k"),
        ({"RAG_OFFLINE": "perhaps"}, "offline"),
        ({"RAG_MIN_RELEVANCE": "3"}, "min_relevance"),
    ],
)
def test_from_env_rejects_invalid_values(env: dict[str, str], match: str) -> None:
    """Invalid enum/int/float/bool values raise ConfigError naming the field."""
    with pytest.raises(ConfigError, match=match):
        RAGConfig.from_env(env)


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    """overlap >= chunk_size is rejected."""
    with pytest.raises(ConfigError, match="chunk_overlap"):
        RAGConfig(chunk_size=100, chunk_overlap=100)


def test_min_relevance_range() -> None:
    """min_relevance must lie in [0, 1]."""
    with pytest.raises(ConfigError, match="min_relevance"):
        RAGConfig(min_relevance=1.5)
