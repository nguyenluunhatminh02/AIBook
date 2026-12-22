"""Core data types shared across the offline RAG pipeline.

All types are plain (frozen) dataclasses so they are cheap to create, safe to
pass between stages and trivially serialisable for the API/eval layers.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "Chunk",
    "Document",
    "GenerationResult",
    "IngestReport",
    "RetrievedChunk",
    "ScoredChunk",
    "make_chunk_id",
]


def make_chunk_id(source: str, content: str) -> str:
    """Return the stable 12-hex-character id for a chunk.

    The id is ``sha256(source + content)[:12]`` — the format is frozen for the
    whole capstone: re-ingesting the same source/content must reproduce the
    exact same set of ids.

    Args:
        source: Origin of the chunk (file path or document id).
        content: Full text of the chunk.

    Returns:
        A 12-character lowercase hex string.
    """
    digest = hashlib.sha256(f"{source}{content}".encode()).hexdigest()
    return digest[:12]


@dataclass(frozen=True, slots=True)
class Document:
    """A single loaded source document.

    Attributes:
        doc_id: Stable identifier (path for files, synthetic id otherwise).
        source: Human-readable origin used for citations (usually a path).
        text: Full decoded text of the document.
        metadata: Extra fields (title, lang, chapter, ...).
    """

    doc_id: str
    source: str
    text: str
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate invariants on construction."""
        if not self.doc_id:
            raise ValueError("Document.doc_id must not be empty")
        if not self.source:
            raise ValueError("Document.source must not be empty")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the document."""
        return {
            "doc_id": self.doc_id,
            "source": self.source,
            "text": self.text,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class Chunk:
    """A contiguous slice of a :class:`Document`.

    Attributes:
        chunk_id: ``sha256(source + text)[:12]`` — unique per (source, text).
        doc_id: Id of the parent document.
        source: Origin used for citations.
        text: Chunk text (may include a small overlap window).
        start: Inclusive character offset of ``text`` inside the document.
        end: Exclusive character offset of ``text`` inside the document.
        index: 0-based position of the chunk within its document.
        metadata: Copied/derived document metadata (chapter, lang, ...).
    """

    chunk_id: str
    doc_id: str
    source: str
    text: str
    start: int
    end: int
    index: int
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate that offsets are consistent and non-empty."""
        if not self.text.strip():
            raise ValueError("Chunk.text must not be blank")
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"Invalid chunk offsets: start={self.start}, end={self.end}")

    @classmethod
    def create(
        cls,
        *,
        doc_id: str,
        source: str,
        text: str,
        start: int,
        end: int,
        index: int,
        metadata: Mapping[str, str] | None = None,
    ) -> Chunk:
        """Build a chunk and derive its ``chunk_id`` from source + text."""
        return cls(
            chunk_id=make_chunk_id(source, text),
            doc_id=doc_id,
            source=source,
            text=text,
            start=start,
            end=end,
            index=index,
            metadata=dict(metadata or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the chunk."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source": self.source,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "index": self.index,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Chunk:
        """Rebuild a chunk from :meth:`to_dict` output."""
        return cls(
            chunk_id=str(payload["chunk_id"]),
            doc_id=str(payload["doc_id"]),
            source=str(payload["source"]),
            text=str(payload["text"]),
            start=int(payload["start"]),
            end=int(payload["end"]),
            index=int(payload["index"]),
            metadata={str(k): str(v) for k, v in dict(payload.get("metadata", {})).items()},
        )


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """A chunk with a raw backend score (cosine similarity or BM25)."""

    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A chunk returned by the retriever.

    Attributes:
        chunk: The underlying chunk.
        score: Final ranking score (RRF score for hybrid mode).
        dense_score: Raw dense similarity, when the dense path contributed.
        sparse_score: Raw BM25 score, when the sparse path contributed.
        rank: 0-based rank in the final result list.
    """

    chunk: Chunk
    score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    rank: int = 0

    @property
    def chunk_id(self) -> str:
        """Shortcut to the underlying chunk id."""
        return self.chunk.chunk_id

    @property
    def source(self) -> str:
        """Shortcut to the underlying chunk source."""
        return self.chunk.source

    def to_dict(self, *, include_text: bool = True) -> dict[str, Any]:
        """Return a JSON-serialisable representation (optionally without text)."""
        payload: dict[str, Any] = {
            "chunk_id": self.chunk.chunk_id,
            "source": self.chunk.source,
            "doc_id": self.chunk.doc_id,
            "score": self.score,
            "dense_score": self.dense_score,
            "sparse_score": self.sparse_score,
            "rank": self.rank,
        }
        if include_text:
            payload["text"] = self.chunk.text
        return payload


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """The outcome of a full ``ask`` call.

    Attributes:
        answer: Generated answer text (refusal phrase when refused).
        citations: Ordered ``chunk_id`` values referenced by ``[Sn]`` marks.
        refused: True when the pipeline declined to answer for lack of evidence.
        model: Name of the generation backend that produced the answer.
        latency_ms: Wall-clock generation latency in milliseconds.
        contexts: The retrieved chunks passed to the generator.
    """

    answer: str
    citations: list[str]
    refused: bool
    model: str
    latency_ms: float
    contexts: list[RetrievedChunk]

    def to_dict(self, *, include_text: bool = True) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the result."""
        return {
            "answer": self.answer,
            "citations": list(self.citations),
            "refused": self.refused,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "contexts": [c.to_dict(include_text=include_text) for c in self.contexts],
        }

    def to_json(self, *, include_text: bool = True) -> str:
        """Serialise the result to a JSON string."""
        return json.dumps(self.to_dict(include_text=include_text), ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class IngestReport:
    """Summary of an ingest run.

    Attributes:
        documents: Number of documents processed.
        chunks: Number of new chunks written to the store.
        skipped: Chunks skipped because they already existed (idempotent).
        errors: Per-source error messages (empty when nothing failed).
    """

    documents: int
    chunks: int
    skipped: int
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the report."""
        return {
            "documents": self.documents,
            "chunks": self.chunks,
            "skipped": self.skipped,
            "errors": list(self.errors),
        }
