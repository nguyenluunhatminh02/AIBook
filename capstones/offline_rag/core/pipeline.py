"""End-to-end RAG pipeline: ingest → hybrid retrieval → grounded generation.

:class:`RAGPipeline` wires together config, loaders, chunker, embedder,
vector store, BM25 index, retriever and generator. It is the single entry
point the API/CLI layers should use.

Key behaviours:

* **Idempotent ingest** — chunks are keyed by ``chunk_id``; re-ingesting the
  same sources writes nothing new and keeps the exact same id set.
* **Single config source** — everything is driven by :class:`RAGConfig`.
* **Offline by default** — hashing embeddings + in-memory store + mock LLM.
* **Refusal short-circuit** — an empty (or fully filtered) result set never
  reaches the LLM; the frozen Vietnamese refusal phrase is returned directly.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from .chunking import RecursiveChunker
from .config import RAGConfig
from .embeddings import Embedder, build_embedder
from .exceptions import RAGError
from .generation import (
    REFUSAL_PHRASE,
    GenerationBackend,
    MockGenerator,
    OllamaGenerator,
    validate_citations,
)
from .loaders import load_paths
from .models import Chunk, Document, GenerationResult, IngestReport, RetrievedChunk
from .retrieval import HybridRetriever
from .sparse import BM25Index
from .vectorstore import VectorStore, build_vector_store

__all__ = ["RAGPipeline"]

logger = logging.getLogger(__name__)


def _build_generator(config: RAGConfig) -> GenerationBackend:
    """Instantiate the configured generation backend."""
    if config.llm_backend == "mock":
        return MockGenerator()
    if config.llm_backend == "ollama":
        return OllamaGenerator(config.ollama_url, config.ollama_model)
    raise RAGError(f"Unknown llm_backend: {config.llm_backend!r}")  # pragma: no cover


class RAGPipeline:
    """Full offline RAG pipeline.

    Prefer :meth:`from_config` for construction; the explicit constructor
    exists for tests that inject fakes.

    Args:
        config: Validated configuration.
        embedder: Embedding backend (built from config when omitted).
        store: Vector store (built from config when omitted).
        generator: Generation backend (built from config when omitted).
        chunker: Chunker (built from config when omitted).
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        generator: GenerationBackend | None = None,
        chunker: RecursiveChunker | None = None,
    ) -> None:
        """Resolve every component from config unless injected."""
        self.config = config if config is not None else RAGConfig()
        self.embedder = (
            embedder
            if embedder is not None
            else build_embedder(
                self.config.embedding_backend,
                model_name=self.config.embedding_model,
                dimension=self.config.embedding_dim,
                device=self.config.device,
                offline=self.config.offline,
            )
        )
        self.store = (
            store
            if store is not None
            else build_vector_store(
                self.config.vector_backend,
                persist_dir=self.config.persist_dir,
                collection_name=self.config.collection_name,
            )
        )
        self.generator = generator if generator is not None else _build_generator(self.config)
        self.chunker = (
            chunker
            if chunker is not None
            else RecursiveChunker(
                chunk_size=self.config.chunk_size,
                overlap=self.config.chunk_overlap,
            )
        )
        self.bm25 = BM25Index()
        self.retriever = HybridRetriever(self.embedder, self.store, self.bm25, self.config)
        self._lock = threading.RLock()
        # Rebuild the sparse index from whatever the store already holds
        # (e.g. a persistent ChromaDB directory from a previous run).
        self._rebuild_sparse_index()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config: RAGConfig | None = None) -> RAGPipeline:
        """Build a pipeline from ``RAG_*`` environment variables.

        Args:
            config: Pre-built config; defaults to ``RAGConfig.from_env()``.

        Returns:
            The constructed pipeline.
        """
        resolved = config if config is not None else RAGConfig.from_env()
        return cls(resolved)

    def _rebuild_sparse_index(self) -> None:
        """Refit BM25 from the current store contents."""
        chunks = self.store.get_all()
        self.bm25.fit(chunks)

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------
    def ingest_paths(self, paths: Sequence[str | Path]) -> IngestReport:
        """Load files/directories and index them.

        Args:
            paths: Files and/or directories to ingest.

        Returns:
            An :class:`~core.models.IngestReport`.

        Raises:
            DocumentLoadError: If any path fails to load.
            RAGError: If embedding or storing fails.
        """
        documents = load_paths(paths)
        return self.ingest_documents(documents)

    def ingest_documents(self, documents: Sequence[Document]) -> IngestReport:
        """Chunk, embed and store already-loaded documents.

        Chunks whose ``chunk_id`` is already in the store are skipped, so
        re-running ingest is a no-op for unchanged content.

        Args:
            documents: Documents to index.

        Returns:
            An :class:`~core.models.IngestReport`.

        Raises:
            RAGError: If chunking, embedding or storing fails.
        """
        if not documents:
            return IngestReport(documents=0, chunks=0, skipped=0)

        started = time.perf_counter()
        new_chunks: list[Chunk] = []
        skipped = 0
        with self._lock:
            for document in documents:
                try:
                    chunks = self.chunker.chunk(document)
                except RAGError:
                    raise
                except Exception as exc:
                    raise RAGError(f"Chunking failed for {document.source}: {exc}") from exc
                for chunk in chunks:
                    if self.store.contains(chunk.chunk_id):
                        skipped += 1
                    else:
                        new_chunks.append(chunk)

            if new_chunks:
                try:
                    vectors = self.embedder.embed_documents([c.text for c in new_chunks])
                    self.store.upsert(list(zip(new_chunks, vectors, strict=False)))
                except RAGError:
                    raise
                except Exception as exc:
                    raise RAGError(f"Embedding/store failed during ingest: {exc}") from exc
                self._rebuild_sparse_index()

        report = IngestReport(
            documents=len(documents),
            chunks=len(new_chunks),
            skipped=skipped,
        )
        logger.info(
            "Ingest done: %d doc(s), %d new chunk(s), %d skipped (%.0f ms)",
            report.documents,
            report.chunks,
            report.skipped,
            (time.perf_counter() - started) * 1000.0,
        )
        return report

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        k: int | None = None,
        mode: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve chunks for ``query`` (no generation).

        Args:
            query: User query.
            k: Result count override.
            mode: ``hybrid``/``dense``/``sparse`` override.

        Returns:
            Retrieved chunks, best first.

        Raises:
            RetrievalError: On bad input or backend failure.
        """
        return self.retriever.retrieve(query, k=k, mode=mode)

    def ask(
        self,
        question: str,
        *,
        k: int | None = None,
        mode: str | None = None,
    ) -> GenerationResult:
        """Full pipeline: retrieve → (optionally filter) → generate.

        Empty retrieval (or everything filtered by ``min_relevance``)
        short-circuits to the frozen refusal phrase without calling the LLM.

        Args:
            question: User question.
            k: Retrieval count override (context window is
                ``max_context_chunks``).
            mode: Retrieve mode override.

        Returns:
            A :class:`~core.models.GenerationResult` with validated citations.

        Raises:
            RetrievalError/GenerationError: On backend failures.
        """
        started = time.perf_counter()
        contexts = self.search(question, k=k, mode=mode)
        if self.config.min_relevance > 0:
            contexts = [c for c in contexts if c.score >= self.config.min_relevance]
        contexts = contexts[: self.config.max_context_chunks]

        if not contexts:
            logger.info("Refusing (no evidence) for question: %.80s", question)
            return GenerationResult(
                answer=REFUSAL_PHRASE,
                citations=[],
                refused=True,
                model=getattr(self.generator, "name", "none"),
                latency_ms=(time.perf_counter() - started) * 1000.0,
                contexts=[],
            )

        result = self.generator.generate(question, contexts)
        # Re-validate citations against the contexts we actually passed.
        valid, dangling = validate_citations(result.answer, len(contexts))
        expected = [contexts[i - 1].chunk.chunk_id for i in valid]
        if result.citations != expected and not result.refused:
            logger.debug("Normalising citations %s -> %s", result.citations, expected)
            result = GenerationResult(
                answer=result.answer,
                citations=expected,
                refused=result.refused,
                model=result.model,
                latency_ms=result.latency_ms,
                contexts=result.contexts,
            )
        if dangling:
            logger.warning("Answer contains dangling citations: %s", dangling)
        return result

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def stats(self) -> dict[str, object]:
        """Return a JSON-serialisable snapshot of pipeline state.

        Returns:
            Dict with chunk count, backends and retrieval mode.
        """
        return {
            "chunks": self.store.count(),
            "embedding_backend": self.embedder.name,
            "vector_backend": type(self.store).__name__,
            "generator": getattr(self.generator, "name", "unknown"),
            "retrieve_mode": self.config.retrieve_mode,
            "chunk_size": self.config.chunk_size,
            "chunk_overlap": self.config.chunk_overlap,
            "fitted_bm25": self.bm25.is_fitted,
        }

    def clear(self) -> None:
        """Drop every indexed chunk (vector store + sparse index)."""
        with self._lock:
            self.store.clear()
            self.bm25.fit([])
