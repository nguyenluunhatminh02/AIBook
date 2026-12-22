"""RAG pipeline abstraction plus a deterministic offline stub implementation.

The API never imports a concrete retrieval stack directly. Instead it loads a
pipeline dynamically from ``RAG_PIPELINE_TARGET`` (``module:attr``), which keeps
the service testable and lets capstone modules plug their real pipeline in
without touching API code. ``"stub"`` selects :class:`StubRAGPipeline`, a
keyword-overlap extractor used for development and unit tests.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .config import Settings
from .errors import PipelineUnavailableError
from .schemas import Source

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def _tokenize(text: str) -> set[str]:
    """Lowercase alphanumeric tokens minus a small English stopword list."""
    return {
        token for token in _TOKEN_RE.findall(text.lower()) if token not in _STOPWORDS
    }


@dataclass(slots=True)
class PipelineResult:
    """Normalized pipeline output.

    Attributes:
        answer: Generated answer text.
        sources: Retrieved passages that ground the answer.
    """

    answer: str
    sources: list[Source] = field(default_factory=list)


@runtime_checkable
class RAGPipeline(Protocol):
    """Structural interface every pluggable pipeline must satisfy."""

    def query(self, question: str, top_k: int) -> PipelineResult:
        """Answer ``question`` using at most ``top_k`` passages."""
        ...


#: Tiny offline corpus backing the stub pipeline.
_STUB_CORPUS: list[dict[str, Any]] = [
    {
        "document_id": "doc-1",
        "title": "Offline RAG assistant overview",
        "text": (
            "An offline RAG assistant answers questions without calling external "
            "APIs. It retrieves passages from a local vector store and feeds them "
            "to a local language model, keeping all data on the user machine."
        ),
        "page": 1,
    },
    {
        "document_id": "doc-2",
        "title": "Chunking and embeddings",
        "text": (
            "Documents are split into overlapping chunks, embedded with a local "
            "sentence encoder, and indexed. Chunk size and overlap control how "
            "much context each retrieved passage carries into generation."
        ),
        "page": 3,
    },
    {
        "document_id": "doc-3",
        "title": "Vector stores",
        "text": (
            "A vector store maps embeddings to nearest neighbours using cosine "
            "similarity. FAISS, Chroma and HNSW indexes trade memory for query "
            "latency when serving millions of chunks."
        ),
        "page": 7,
    },
    {
        "document_id": "doc-4",
        "title": "Evaluation and grounding",
        "text": (
            "Retrieval quality is measured with recall at k and answer faithfulness. "
            "Citing sources alongside each answer lets users verify claims against "
            "the original documents."
        ),
        "page": 12,
    },
]


class StubRAGPipeline:
    """Deterministic keyword-overlap pipeline for tests and local development.

    Args:
        corpus: Optional replacement corpus; defaults to a small built-in set.
    """

    name = "stub"

    def __init__(self, corpus: list[dict[str, Any]] | None = None) -> None:
        self._corpus = corpus if corpus is not None else _STUB_CORPUS
        self.query_count = 0

    @property
    def corpus_size(self) -> int:
        """Number of documents in the stub corpus."""
        return len(self._corpus)

    def query(self, question: str, top_k: int) -> PipelineResult:
        """Answer by ranking corpus chunks on stopword-free token overlap.

        Args:
            question: User question.
            top_k: Maximum number of sources to return (>= 1).

        Returns:
            Deterministic :class:`PipelineResult` built from the top chunk.

        Raises:
            ValueError: If ``top_k`` is not positive.
        """
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        self.query_count += 1

        question_tokens = _tokenize(question)
        scored: list[tuple[float, dict[str, Any]]] = []
        for doc in self._corpus:
            doc_tokens = _tokenize(f"{doc['title']} {doc['text']}")
            if question_tokens:
                overlap = len(question_tokens & doc_tokens) / len(question_tokens)
            else:
                overlap = 0.0
            scored.append((overlap, doc))
        scored.sort(key=lambda item: (-item[0], item[1]["document_id"]))

        best_overlap, best_doc = scored[0]
        if best_overlap <= 0.0:
            return PipelineResult(
                answer=(
                    "No relevant information was found in the local document store."
                ),
                sources=[],
            )

        selected = scored[:top_k]
        snippet = str(best_doc["text"]).strip()
        if len(snippet) > 400:
            snippet = snippet[:400].rsplit(" ", 1)[0] + " ..."
        sources = [
            Source(
                document_id=doc["document_id"],
                title=doc["title"],
                snippet=str(doc["text"]).strip()[:400],
                score=round(min(overlap, 1.0), 4),
                rank=index + 1,
                page=doc.get("page"),
                metadata={"pipeline": self.name},
            )
            for index, (overlap, doc) in enumerate(selected)
            if overlap > 0.0
        ]
        return PipelineResult(answer=snippet, sources=sources)

    def health(self) -> dict[str, Any]:
        """Return stub health details for the ``/health`` endpoint."""
        return {
            "name": self.name,
            "ready": True,
            "documents": self.corpus_size,
            "queries_served": self.query_count,
        }


def load_pipeline(settings: Settings) -> RAGPipeline:
    """Instantiate the pipeline referenced by ``settings.pipeline_target``.

    Args:
        settings: Application settings carrying ``pipeline_target``.

    Returns:
        An object satisfying :class:`RAGPipeline`.

    Raises:
        PipelineUnavailableError: If the target is malformed, cannot be
            imported, or does not expose a ``query`` method.
    """
    target = (settings.pipeline_target or "stub").strip()
    if target == "stub":
        return StubRAGPipeline()

    module_name, separator, attr_name = target.partition(":")
    if not separator or not module_name or not attr_name:
        raise PipelineUnavailableError(
            "RAG_PIPELINE_TARGET must look like 'module:attr' or 'stub', "
            f"got {target!r}",
        )
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise PipelineUnavailableError(
            f"Cannot import pipeline module {module_name!r}: {exc}",
            detail=str(exc),
        ) from exc
    try:
        factory = getattr(module, attr_name)
    except AttributeError as exc:
        raise PipelineUnavailableError(
            f"Module {module_name!r} has no attribute {attr_name!r}",
        ) from exc

    try:
        pipeline = factory() if callable(factory) else factory
    except Exception as exc:  # noqa: BLE001 - surfaced as 503 with context
        raise PipelineUnavailableError(
            f"Failed to construct pipeline {target!r}: {exc}",
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc

    if not isinstance(pipeline, RAGPipeline):
        raise PipelineUnavailableError(
            f"Pipeline {target!r} does not implement query(question, top_k)",
        )
    return pipeline
