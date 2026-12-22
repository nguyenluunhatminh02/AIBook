"""Environment-driven configuration for the offline RAG core.

Every knob lives in a single frozen dataclass (:class:`RAGConfig`) that is
built from ``RAG_*`` environment variables via :meth:`RAGConfig.from_env`.
There is exactly one config source for the whole capstone — no forked config
files per stage.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields

from .exceptions import ConfigError

__all__ = ["RAGConfig"]

EMBEDDING_BACKENDS = ("hashing", "sentence-transformers")
VECTOR_BACKENDS = ("memory", "chroma")
RETRIEVE_MODES = ("hybrid", "dense", "sparse")
LLM_BACKENDS = ("mock", "ollama")

_INT_FIELDS = frozenset(
    {
        "embedding_dim",
        "chunk_size",
        "chunk_overlap",
        "top_k",
        "dense_k",
        "sparse_k",
        "rrf_k",
        "max_context_chunks",
    }
)
_FLOAT_FIELDS = frozenset({"min_relevance"})
_BOOL_FIELDS = frozenset({"offline"})


def _coerce(name: str, raw: str) -> int | float | bool | str:
    """Coerce a raw environment string into the declared field type.

    Args:
        name: Field name (used for error messages).
        raw: The raw string from the environment.

    Returns:
        The coerced value.

    Raises:
        ConfigError: If the value cannot be parsed.
    """
    if name in _INT_FIELDS:
        try:
            return int(raw)
        except ValueError as exc:
            raise ConfigError(f"Config field '{name}' expects an integer, got {raw!r}") from exc
    if name in _FLOAT_FIELDS:
        try:
            return float(raw)
        except ValueError as exc:
            raise ConfigError(f"Config field '{name}' expects a float, got {raw!r}") from exc
    if name in _BOOL_FIELDS:
        lowered = raw.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
        raise ConfigError(f"Config field '{name}' expects a boolean, got {raw!r}")
    return raw


@dataclass(frozen=True, slots=True)
class RAGConfig:
    """Immutable configuration for the whole RAG pipeline.

    Defaults are chosen so that ``import`` + ``RAGPipeline.from_config()`` work
    fully offline with zero model downloads (hashing embeddings, in-memory
    vector store, mock LLM). Heavy backends are opt-in via environment.

    Attributes:
        embedding_backend: ``hashing`` (deterministic, offline) or
            ``sentence-transformers`` (real dense embeddings).
        embedding_model: Model name for the sentence-transformers backend.
        embedding_dim: Dimensionality of the hashing embedder.
        vector_backend: ``memory`` (pure Python/NumPy) or ``chroma`` (ChromaDB).
        persist_dir: Directory where ChromaDB persists its data.
        collection_name: Name of the ChromaDB collection.
        chunk_size: Token budget for one chunk core (tiktoken when available).
        chunk_overlap: Token budget of context shared with the previous chunk.
        retrieve_mode: ``hybrid`` (RRF), ``dense`` or ``sparse``.
        top_k: Default number of retrieved chunks.
        dense_k: Candidates pulled from the dense path before fusion.
        sparse_k: Candidates pulled from the BM25 path before fusion.
        rrf_k: Reciprocal-Rank-Fusion constant (60 is the literature default).
        llm_backend: ``mock`` (extractive, offline) or ``ollama`` (local LLM).
        ollama_url: Base URL of the local Ollama server.
        ollama_model: Ollama model tag used for generation.
        max_context_chunks: Number of chunks handed to the generator.
        min_relevance: Drop retrieved chunks scoring below this (0 disables).
        device: Torch device for heavy models (``cpu`` / ``cuda``).
        offline: When True, heavy backends must not touch the network.
    """

    embedding_backend: str = "hashing"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 256
    vector_backend: str = "memory"
    persist_dir: str = "./rag_data"
    collection_name: str = "rag_chunks"
    chunk_size: int = 400
    chunk_overlap: int = 60
    retrieve_mode: str = "hybrid"
    top_k: int = 5
    dense_k: int = 20
    sparse_k: int = 20
    rrf_k: int = 60
    llm_backend: str = "mock"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:1.5b-instruct"
    max_context_chunks: int = 5
    min_relevance: float = 0.0
    device: str = "cpu"
    offline: bool = True

    def __post_init__(self) -> None:
        """Validate enum members and numeric ranges."""
        if self.embedding_backend not in EMBEDDING_BACKENDS:
            raise ConfigError(
                f"embedding_backend must be one of {EMBEDDING_BACKENDS}, got {self.embedding_backend!r}"
            )
        if self.vector_backend not in VECTOR_BACKENDS:
            raise ConfigError(
                f"vector_backend must be one of {VECTOR_BACKENDS}, got {self.vector_backend!r}"
            )
        if self.retrieve_mode not in RETRIEVE_MODES:
            raise ConfigError(
                f"retrieve_mode must be one of {RETRIEVE_MODES}, got {self.retrieve_mode!r}"
            )
        if self.llm_backend not in LLM_BACKENDS:
            raise ConfigError(
                f"llm_backend must be one of {LLM_BACKENDS}, got {self.llm_backend!r}"
            )

        for name in _INT_FIELDS:
            value = getattr(self, name)
            if value < 0:
                raise ConfigError(f"{name} must be >= 0, got {value}")
        if self.chunk_size < 10:
            raise ConfigError(f"chunk_size must be >= 10, got {self.chunk_size}")
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than chunk_size ({self.chunk_size})"
            )
        for name in (
            "top_k",
            "dense_k",
            "sparse_k",
            "rrf_k",
            "max_context_chunks",
            "embedding_dim",
        ):
            value = getattr(self, name)
            if value < 1:
                raise ConfigError(f"{name} must be >= 1, got {value}")
        if not 0.0 <= self.min_relevance <= 1.0:
            raise ConfigError(f"min_relevance must be in [0, 1], got {self.min_relevance}")
        if not self.persist_dir.strip():
            raise ConfigError("persist_dir must not be empty")
        if not self.collection_name.strip():
            raise ConfigError("collection_name must not be empty")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> RAGConfig:
        """Build a config from ``RAG_*`` environment variables.

        Unknown variables are ignored; absent variables keep their defaults.

        Args:
            env: Mapping to read from (defaults to ``os.environ``).

        Returns:
            A validated :class:`RAGConfig`.

        Raises:
            ConfigError: If any provided value is invalid.
        """
        source = os.environ if env is None else env
        overrides: dict[str, int | float | bool | str] = {}
        for f in fields(cls):
            key = f"RAG_{f.name.upper()}"
            if key in source:
                overrides[f.name] = _coerce(f.name, source[key])
        return cls(**overrides)
