"""Vector store backends for the offline RAG core.

Two backends behind one interface:

* :class:`InMemoryVectorStore` — pure Python/NumPy cosine search. Zero
  dependencies beyond NumPy; used for tests, demos and tiny corpora.
* :class:`ChromaVectorStore` — persistent ChromaDB collection (lazy import),
  cosine space, upsert-by-``chunk_id`` so re-ingest is idempotent.

Both stores keep the full :class:`~core.models.Chunk` so retrieval can return
citations without a second lookup.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from .exceptions import VectorStoreError
from .models import Chunk, ScoredChunk

__all__ = [
    "ChromaVectorStore",
    "InMemoryVectorStore",
    "VectorStore",
    "build_vector_store",
]

logger = logging.getLogger(__name__)


class VectorStore(Protocol):
    """Interface implemented by every vector store backend."""

    def upsert(self, items: Sequence[tuple[Chunk, list[float]]]) -> int:
        """Insert or replace chunks together with their embeddings.

        Args:
            items: ``(chunk, embedding)`` pairs; ids already present are
                replaced (idempotent re-ingest).

        Returns:
            Number of items written.
        """
        ...

    def query(self, vector: Sequence[float], k: int) -> list[ScoredChunk]:
        """Return the top-``k`` chunks by cosine similarity to ``vector``.

        Args:
            vector: Query embedding.
            k: Maximum number of results.

        Returns:
            Scored chunks sorted by descending similarity.
        """
        ...

    def get_all(self) -> list[Chunk]:
        """Return every stored chunk (used to rebuild the sparse index)."""
        ...

    def contains(self, chunk_id: str) -> bool:
        """Return True when ``chunk_id`` is already stored."""
        ...

    def count(self) -> int:
        """Return the number of stored chunks."""
        ...

    def clear(self) -> None:
        """Remove every stored chunk."""
        ...


def _cosine(a: Any, b: Any) -> float:
    """Cosine similarity of two vectors (0.0 when either has zero norm)."""
    import numpy as np

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


class InMemoryVectorStore:
    """Thread-safe in-memory store with exact cosine search.

    Suitable for the capstone's ≤50k-chunk corpus on CPU; no persistence —
    rebuild by re-running ingest (chunk ids are stable, so results match).
    """

    def __init__(self) -> None:
        """Create an empty store."""
        self._lock = threading.RLock()
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, Any] = {}

    def upsert(self, items: Sequence[tuple[Chunk, list[float]]]) -> int:
        """Insert or replace chunks (keyed by ``chunk_id``).

        Args:
            items: ``(chunk, embedding)`` pairs.

        Returns:
            Number of items written.

        Raises:
            VectorStoreError: If an embedding dimension is inconsistent.
        """
        import numpy as np

        written = 0
        with self._lock:
            for chunk, embedding in items:
                if not embedding:
                    raise VectorStoreError(f"Empty embedding for chunk {chunk.chunk_id}")
                vector = np.asarray(embedding, dtype=np.float32)
                if self._vectors:
                    reference = next(iter(self._vectors.values()))
                    if vector.shape != reference.shape:
                        raise VectorStoreError(
                            f"Embedding dimension mismatch for {chunk.chunk_id}: "
                            f"{vector.shape} != {reference.shape}"
                        )
                self._chunks[chunk.chunk_id] = chunk
                self._vectors[chunk.chunk_id] = vector
                written += 1
        return written

    def query(self, vector: Sequence[float], k: int) -> list[ScoredChunk]:
        """Exact cosine top-``k`` search.

        Args:
            vector: Query embedding.
            k: Maximum results (values <= 0 return an empty list).

        Returns:
            Scored chunks sorted by descending similarity (ties broken by
            ``chunk_id`` for determinism).
        """
        if k <= 0:
            return []
        import numpy as np

        query = np.asarray(vector, dtype=np.float32)
        with self._lock:
            if not self._vectors:
                return []
            ids = list(self._vectors.keys())
            matrix = np.stack([self._vectors[i] for i in ids])
            query_norm = float(np.linalg.norm(query))
            doc_norms = np.linalg.norm(matrix, axis=1)
            if query_norm == 0.0:
                scores = np.zeros(len(ids), dtype=np.float32)
            else:
                denom = doc_norms * query_norm
                scores = np.divide(
                    matrix @ query,
                    denom,
                    out=np.zeros(len(ids), dtype=np.float32),
                    where=denom != 0,
                )
            order = sorted(
                range(len(ids)),
                key=lambda i: (-float(scores[i]), ids[i]),
            )[:k]
            return [ScoredChunk(chunk=self._chunks[ids[i]], score=float(scores[i])) for i in order]

    def get_all(self) -> list[Chunk]:
        """Return all stored chunks sorted by source then index."""
        with self._lock:
            return sorted(self._chunks.values(), key=lambda c: (c.source, c.index))

    def contains(self, chunk_id: str) -> bool:
        """Return True when ``chunk_id`` exists."""
        with self._lock:
            return chunk_id in self._chunks

    def count(self) -> int:
        """Return the number of stored chunks."""
        with self._lock:
            return len(self._chunks)

    def clear(self) -> None:
        """Drop every chunk and vector."""
        with self._lock:
            self._chunks.clear()
            self._vectors.clear()


class ChromaVectorStore:
    """Persistent ChromaDB store (cosine space, upsert by ``chunk_id``).

    Chroma is imported lazily so the rest of the package works without it.

    Args:
        persist_dir: Directory holding the ChromaDB data.
        collection_name: Collection name (created if missing).

    Raises:
        VectorStoreError: If chromadb is not installed or the collection
            cannot be opened.
    """

    def __init__(self, persist_dir: str, collection_name: str = "rag_chunks") -> None:
        """Open (or create) the persistent collection."""
        try:
            import chromadb
        except ImportError as exc:
            raise VectorStoreError(
                "chromadb is not installed. Install it (pip install chromadb) "
                "or set RAG_VECTOR_BACKEND=memory for the in-memory backend."
            ) from exc

        path = Path(persist_dir).expanduser()
        try:
            path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path))
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(f"Cannot open ChromaDB at {path}: {exc}") from exc
        self._persist_dir = str(path)
        self._collection_name = collection_name

    @staticmethod
    def _metadata_for(chunk: Chunk) -> dict[str, Any]:
        """Flatten a chunk into Chroma-compatible metadata values."""
        return {
            "doc_id": chunk.doc_id,
            "source": chunk.source,
            "start": int(chunk.start),
            "end": int(chunk.end),
            "index": int(chunk.index),
            "metadata_json": json.dumps(dict(chunk.metadata), ensure_ascii=False),
        }

    @staticmethod
    def _chunk_from_row(chunk_id: str, text: str, metadata: dict[str, Any]) -> Chunk:
        """Rebuild a :class:`Chunk` from a Chroma row."""
        try:
            raw_metadata = json.loads(metadata.get("metadata_json") or "{}")
        except (TypeError, ValueError):  # pragma: no cover - corrupted row
            raw_metadata = {}
        return Chunk(
            chunk_id=chunk_id,
            doc_id=str(metadata.get("doc_id", "")),
            source=str(metadata.get("source", "")),
            text=text,
            start=int(metadata.get("start", 0)),
            end=int(metadata.get("end", len(text))),
            index=int(metadata.get("index", 0)),
            metadata={str(k): str(v) for k, v in raw_metadata.items()},
        )

    def upsert(self, items: Sequence[tuple[Chunk, list[float]]]) -> int:
        """Insert or replace chunks in ChromaDB.

        Args:
            items: ``(chunk, embedding)`` pairs.

        Returns:
            Number of items written.

        Raises:
            VectorStoreError: On any Chroma failure.
        """
        if not items:
            return 0
        try:
            ids = [chunk.chunk_id for chunk, _ in items]
            embeddings = [embedding for _, embedding in items]
            documents = [chunk.text for chunk, _ in items]
            metadatas = [self._metadata_for(chunk) for chunk, _ in items]
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB upsert failed: {exc}") from exc
        return len(items)

    def query(self, vector: Sequence[float], k: int) -> list[ScoredChunk]:
        """Cosine top-``k`` search (Chroma distance → similarity ``1 - d``).

        Args:
            vector: Query embedding.
            k: Maximum results.

        Returns:
            Scored chunks sorted by descending similarity.

        Raises:
            VectorStoreError: On any Chroma failure.
        """
        if k <= 0 or self.count() == 0:
            return []
        try:
            raw = self._collection.query(
                query_embeddings=[list(vector)],
                n_results=min(k, self.count()),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB query failed: {exc}") from exc

        ids = (raw.get("ids") or [[]])[0]
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[ScoredChunk] = []
        for chunk_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances, strict=False
        ):
            chunk = self._chunk_from_row(str(chunk_id), text or "", dict(metadata or {}))
            results.append(ScoredChunk(chunk=chunk, score=1.0 - float(distance)))
        return results

    def get_all(self) -> list[Chunk]:
        """Return every stored chunk sorted by source then index.

        Raises:
            VectorStoreError: On any Chroma failure.
        """
        try:
            raw = self._collection.get(include=["documents", "metadatas"])
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB get failed: {exc}") from exc
        ids = raw.get("ids") or []
        documents = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []
        chunks = [
            self._chunk_from_row(str(cid), text or "", dict(meta or {}))
            for cid, text, meta in zip(ids, documents, metadatas, strict=False)
        ]
        return sorted(chunks, key=lambda c: (c.source, c.index))

    def contains(self, chunk_id: str) -> bool:
        """Return True when ``chunk_id`` exists in the collection.

        Raises:
            VectorStoreError: On any Chroma failure.
        """
        try:
            raw = self._collection.get(ids=[chunk_id], include=[])
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB contains() failed: {exc}") from exc
        return bool(raw.get("ids"))

    def count(self) -> int:
        """Return the number of stored chunks.

        Raises:
            VectorStoreError: On any Chroma failure.
        """
        try:
            return int(self._collection.count())
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB count() failed: {exc}") from exc

    def clear(self) -> None:
        """Delete and recreate the collection.

        Raises:
            VectorStoreError: On any Chroma failure.
        """
        try:
            self._client.delete_collection(self._collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB clear() failed: {exc}") from exc


def build_vector_store(backend: str, *, persist_dir: str, collection_name: str) -> VectorStore:
    """Instantiate a vector store by backend name.

    Args:
        backend: ``memory`` or ``chroma``.
        persist_dir: Persistence directory (chroma only).
        collection_name: Collection name (chroma only).

    Returns:
        The constructed store.

    Raises:
        VectorStoreError: If the backend name is unknown.
    """
    if backend == "memory":
        return InMemoryVectorStore()
    if backend == "chroma":
        return ChromaVectorStore(persist_dir, collection_name)
    raise VectorStoreError(f"Unknown vector backend: {backend!r}")
