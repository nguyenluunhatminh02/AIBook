"""Custom exception hierarchy for the offline RAG core.

Every failure raised by this package derives from :class:`RAGError` so callers
(api layer, CLI, tests) can catch a single base class while still being able to
distinguish configuration, loading, embedding, retrieval and generation faults.
"""

from __future__ import annotations

__all__ = [
    "ChunkingError",
    "ConfigError",
    "DocumentLoadError",
    "EmbeddingError",
    "GenerationError",
    "RAGError",
    "RetrievalError",
    "VectorStoreError",
]


class RAGError(Exception):
    """Base class for all errors raised by the offline RAG core."""


class ConfigError(RAGError):
    """Raised when configuration values are missing, invalid or out of range."""


class DocumentLoadError(RAGError):
    """Raised when a document cannot be read or decoded."""


class ChunkingError(RAGError):
    """Raised when a document cannot be split into valid chunks."""


class EmbeddingError(RAGError):
    """Raised when the embedding backend fails or is unavailable."""


class VectorStoreError(RAGError):
    """Raised when the vector store fails to persist or query data."""


class RetrievalError(RAGError):
    """Raised when retrieval cannot be executed (bad mode, empty index...)."""


class GenerationError(RAGError):
    """Raised when the generation backend fails to produce an answer."""
