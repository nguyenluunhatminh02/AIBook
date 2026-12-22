"""Embedding backends for the offline RAG core.

Two backends are provided:

* :class:`HashingEmbedder` — deterministic, dependency-free, fully offline.
  Used for demos, tests and CI where downloading a model is unacceptable.
* :class:`SentenceTransformerEmbedder` — real dense embeddings via
  ``sentence-transformers`` (lazy import; optional at install time).

Both backends L2-normalise their output so a dot product equals cosine
similarity, which is what the vector stores assume.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections.abc import Sequence
from typing import Protocol

from .exceptions import EmbeddingError

__all__ = [
    "Embedder",
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "build_embedder",
]

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\w+", re.UNICODE)


class Embedder(Protocol):
    """Interface implemented by every embedding backend."""

    @property
    def dimension(self) -> int:
        """Dimensionality of the produced vectors."""
        ...

    @property
    def name(self) -> str:
        """Human-readable backend name (used in stats/logs)."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of documents/passages.

        Args:
            texts: Non-empty texts to embed.

        Returns:
            One L2-normalised vector per input text, in order.

        Raises:
            EmbeddingError: If embedding fails.
        """
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text.

        Args:
            text: Query string.

        Returns:
            An L2-normalised query vector.

        Raises:
            EmbeddingError: If embedding fails.
        """
        ...


def _l2_normalize(values: list[float]) -> list[float]:
    """Return the L2-normalised copy of ``values`` (zeros stay zeros)."""
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0:
        return values
    return [v / norm for v in values]


class HashingEmbedder:
    """Deterministic hashing embedder (offline, no model download).

    Words (Unicode-aware, so Vietnamese diacritics survive) and word bigrams
    are hashed into ``dimension`` signed buckets via BLAKE2b — stable across
    processes, unlike Python's salted ``hash()``.

    Args:
        dimension: Number of hash buckets (default 256).
    """

    def __init__(self, dimension: int = 256) -> None:
        """Validate the dimension."""
        if dimension < 8:
            raise EmbeddingError(f"HashingEmbedder dimension must be >= 8, got {dimension}")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        """Dimensionality of the produced vectors."""
        return self._dimension

    @property
    def name(self) -> str:
        """Backend name reported in stats."""
        return f"hashing-{self._dimension}"

    @staticmethod
    def _features(text: str) -> list[str]:
        """Extract word unigram and word-bigram features from ``text``."""
        words = [w.lower() for w in _WORD_RE.findall(text)]
        features = list(words)
        features.extend(f"{a}\x00{b}" for a, b in zip(words, words[1:], strict=False))
        return features

    def _embed_one(self, text: str) -> list[float]:
        """Embed a single text into a normalised sparse-then-dense vector."""
        vector = [0.0] * self._dimension
        for feature in self._features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self._dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        return _l2_normalize(vector)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of documents.

        Args:
            texts: Texts to embed (may be empty).

        Returns:
            One normalised vector per input.

        Raises:
            EmbeddingError: If any input is not a string.
        """
        vectors: list[list[float]] = []
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise EmbeddingError(
                    f"embed_documents expects strings, got {type(text).__name__} at {i}"
                )
            vectors.append(self._embed_one(text))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a query (same space as documents — symmetric hashing).

        Args:
            text: Query string.

        Returns:
            One normalised vector.

        Raises:
            EmbeddingError: If ``text`` is not a string.
        """
        if not isinstance(text, str):
            raise EmbeddingError(f"embed_query expects a string, got {type(text).__name__}")
        return self._embed_one(text)


class SentenceTransformerEmbedder:
    """Dense embeddings via ``sentence-transformers`` (lazy import).

    E5-style models receive the mandatory ``query:``/``passage:`` role
    prefixes, and every output is L2-normalised so cosine similarity is a
    plain dot product (missing this makes IndexFlatIP/cosine silently wrong).

    Args:
        model_name: Hugging Face model id or local path.
        device: Torch device (``cpu`` / ``cuda``).
        batch_size: Encode batch size.
        offline: When True, forbid network access (``HF_HUB_OFFLINE=1``).

    Raises:
        EmbeddingError: If sentence-transformers is not installed or the
            model cannot be loaded.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        *,
        device: str = "cpu",
        batch_size: int = 32,
        offline: bool = True,
    ) -> None:
        """Load the sentence-transformers model."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed. "
                "Install it (pip install sentence-transformers) or set "
                "RAG_EMBEDDING_BACKEND=hashing for the offline demo backend."
            ) from exc

        if offline:
            # Best-effort: must be set before the model is resolved/downloaded.
            import os

            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        try:
            self._model = SentenceTransformer(model_name, device=device)
        except Exception as exc:
            raise EmbeddingError(
                f"Cannot load embedding model {model_name!r}: {exc}. "
                "Pre-download it first if you are running offline."
            ) from exc

        self._model_name = model_name
        self._batch_size = batch_size
        lowered = model_name.lower()
        self._query_prefix = "query: " if "e5" in lowered else ""
        self._doc_prefix = "passage: " if "e5" in lowered else ""
        dimension = self._model.get_sentence_embedding_dimension()
        self._dimension = int(dimension) if dimension else 0

    @property
    def dimension(self) -> int:
        """Dimensionality reported by the underlying model."""
        return self._dimension

    @property
    def name(self) -> str:
        """Model name reported in stats."""
        return self._model_name

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages with the optional ``passage:`` prefix.

        Args:
            texts: Passage texts.

        Returns:
            L2-normalised vectors, one per input.

        Raises:
            EmbeddingError: If encoding fails.
        """
        if not texts:
            return []
        try:
            prefixed = [f"{self._doc_prefix}{t}" for t in texts]
            matrix = self._model.encode(
                prefixed,
                batch_size=self._batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
        except Exception as exc:
            raise EmbeddingError(f"Failed to embed documents: {exc}") from exc
        return [list(map(float, row)) for row in matrix]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query with the optional ``query:`` prefix.

        Args:
            text: Query text.

        Returns:
            One L2-normalised vector.

        Raises:
            EmbeddingError: If encoding fails.
        """
        try:
            matrix = self._model.encode(
                [f"{self._query_prefix}{text}"],
                batch_size=1,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
        except Exception as exc:
            raise EmbeddingError(f"Failed to embed query: {exc}") from exc
        return [float(v) for v in matrix[0]]


def build_embedder(
    backend: str,
    *,
    model_name: str,
    dimension: int,
    device: str = "cpu",
    offline: bool = True,
) -> Embedder:
    """Instantiate an embedder by backend name.

    Args:
        backend: ``hashing`` or ``sentence-transformers``.
        model_name: Model id for the sentence-transformers backend.
        dimension: Bucket count for the hashing backend.
        device: Torch device for heavy backends.
        offline: Offline flag for heavy backends.

    Returns:
        The constructed embedder.

    Raises:
        EmbeddingError: If the backend name is unknown or construction fails.
    """
    if backend == "hashing":
        return HashingEmbedder(dimension=dimension)
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name, device=device, offline=offline)
    raise EmbeddingError(f"Unknown embedding backend: {backend!r}")
