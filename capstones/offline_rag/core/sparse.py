"""Sparse (lexical) retrieval: BM25 over a Vietnamese-friendly tokenizer.

Implemented in pure Python (no ``rank_bm25`` dependency) with the classic
Okapi BM25 formula. The tokenizer keeps Unicode word characters — so
Vietnamese diacritics survive — and additionally splits code identifiers
(``GridSearchCV``, ``max_depth``) into subwords so queries like
``GridSearchCV`` match documents that mention the identifier.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Sequence

from .models import Chunk, ScoredChunk

__all__ = ["BM25Index", "tokenize"]

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_CAMEL_SPLIT_RE = re.compile(r"[_\-]+|(?<=[a-z0-9])(?=[A-Z])")

# BM25 hyper-parameters (same defaults as rank_bm25.BM25Okapi).
_K1 = 1.5
_B = 0.75


def tokenize(text: str) -> list[str]:
    """Tokenize text for sparse retrieval.

    * Lowercases and splits on non-word characters (Unicode-aware, so
      ``quá trình`` → ``["quá", "trình"]``).
    * Also emits sub-tokens for snake_case / camelCase identifiers and keeps
      the full identifier as one token (code-symbol recall).

    Args:
        text: Raw text.

    Returns:
        List of tokens (possibly empty).
    """
    tokens: list[str] = []
    for raw in _WORD_RE.findall(text):
        tokens.append(raw.lower())
        if "_" in raw or "-" in raw or any(c.isupper() for c in raw[1:]):
            for part in _CAMEL_SPLIT_RE.split(raw):
                if part:
                    tokens.append(part.lower())
    return tokens


class BM25Index:
    """Okapi BM25 index over :class:`~core.models.Chunk` texts.

    The index is rebuilt (``fit``) whenever the corpus changes — cheap for
    the capstone's corpus size and always consistent with the vector store.

    Args:
        k1: Term-frequency saturation parameter.
        b: Length-normalisation parameter.
    """

    def __init__(self, k1: float = _K1, b: float = _B) -> None:
        """Store hyper-parameters (index starts empty/unfitted)."""
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avg_len = 0.0
        self._idf: dict[str, float] = {}

    @property
    def is_fitted(self) -> bool:
        """True after at least one successful :meth:`fit` call."""
        return bool(self._chunks)

    @property
    def size(self) -> int:
        """Number of indexed chunks."""
        return len(self._chunks)

    def fit(self, chunks: Sequence[Chunk]) -> None:
        """(Re)build the index from ``chunks``.

        Args:
            chunks: Chunks to index; empty input clears the index.
        """
        self._chunks = list(chunks)
        self._doc_freqs = [Counter(tokenize(c.text)) for c in self._chunks]
        self._doc_lens = [sum(freqs.values()) for freqs in self._doc_freqs]
        total = sum(self._doc_lens)
        self._avg_len = (total / len(self._doc_lens)) if self._doc_lens else 0.0

        df: Counter[str] = Counter()
        for freqs in self._doc_freqs:
            df.update(freqs.keys())
        n_docs = len(self._chunks)
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def search(self, query: str, k: int = 5) -> list[ScoredChunk]:
        """Rank indexed chunks for ``query``.

        Args:
            query: Raw query string (tokenized with :func:`tokenize`).
            k: Maximum number of results (<= 0 returns an empty list).

        Returns:
            Scored chunks sorted by descending BM25 score, ties broken by
            ``chunk_id`` for determinism. Empty when the index is unfitted or
            the query has no known terms.
        """
        if k <= 0 or not self._chunks:
            return []
        query_terms = tokenize(query)
        if not query_terms:
            return []

        scores: list[float] = []
        for i, freqs in enumerate(self._doc_freqs):
            score = 0.0
            doc_len = self._doc_lens[i] or 1
            length_norm = self.k1 * (1.0 - self.b + self.b * doc_len / (self._avg_len or 1.0))
            for term in query_terms:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * (tf * (self.k1 + 1.0)) / (tf + length_norm)
            scores.append(score)

        ranked = sorted(
            range(len(self._chunks)),
            key=lambda i: (-scores[i], self._chunks[i].chunk_id),
        )
        top = [i for i in ranked if scores[i] > 0][:k]
        return [ScoredChunk(chunk=self._chunks[i], score=scores[i]) for i in top]
