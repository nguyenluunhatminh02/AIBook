"""Recursive, token-aware text chunking.

Design notes (``chunk_v1``):

* Token counting prefers ``tiktoken`` ``cl100k_base`` (one number for both
  chunk sizing and reporting) and falls back to a whitespace counter when
  tiktoken is unavailable.
* Markdown code fences (``` ... ```) are kept atomic — a chunk never splits
  inside a fenced block when the block fits the budget.
* ``chunk_id = sha256(source + content)[:12]`` is frozen for the capstone.
* Chunks overlap: every chunk after the first shares a suffix window with its
  predecessor so citations never cut a phrase in half.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Protocol

from .exceptions import ChunkingError
from .models import Chunk, Document

__all__ = [
    "CharacterCounter",
    "RecursiveChunker",
    "TokenCounter",
    "TiktokenCounter",
    "WhitespaceCounter",
    "chunk_document",
    "default_counter",
]

logger = logging.getLogger(__name__)

# Separator priority for prose: paragraph → line → sentence → word → char.
_PROSE_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")
# Code keeps newlines/chars only — never split on ". " (``a.b = 1`` etc.).
_CODE_SEPARATORS: tuple[str, ...] = ("\n", "")

_FENCE_RE = re.compile(r"(```[^\n]*\n.*?```|~~~[^\n]*\n.*?~~~)", re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s")


class TokenCounter(Protocol):
    """Minimal interface for counting tokens in a text."""

    def count(self, text: str) -> int:
        """Return the token count of ``text`` (0 for empty strings)."""
        ...


class TiktokenCounter:
    """Token counter backed by tiktoken ``cl100k_base`` (lazily loaded)."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        """Load the tiktoken encoding.

        Args:
            encoding_name: tiktoken encoding name (default ``cl100k_base``).

        Raises:
            ChunkingError: If tiktoken is not installed.
        """
        try:
            import tiktoken
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ChunkingError(
                "tiktoken is not installed; install it or use WhitespaceCounter"
            ) from exc
        try:
            self._encoding = tiktoken.get_encoding(encoding_name)
        except Exception as exc:  # pragma: no cover - bad encoding name
            raise ChunkingError(f"Cannot load tiktoken encoding {encoding_name!r}: {exc}") from exc

    def count(self, text: str) -> int:
        """Return the BPE token count of ``text``."""
        if not text:
            return 0
        return len(self._encoding.encode(text))


class WhitespaceCounter:
    """Fallback counter: number of whitespace-separated words (min 1 if any)."""

    def count(self, text: str) -> int:
        """Return the whitespace word count of ``text``."""
        if not text.strip():
            return 0
        return len(text.split())


class CharacterCounter:
    """Fallback counter: number of characters (exact but coarse)."""

    def count(self, text: str) -> int:
        """Return the character count of ``text``."""
        return len(text)


def default_counter() -> TokenCounter:
    """Return the best available token counter (tiktoken, else whitespace)."""
    try:
        return TiktokenCounter()
    except ChunkingError:
        logger.warning("tiktoken unavailable — falling back to whitespace token counting")
        return WhitespaceCounter()


def _hard_split(text: str, budget: int, counter: TokenCounter) -> list[str]:
    """Split ``text`` into pieces that each fit ``budget`` tokens.

    Uses binary search on the character prefix so the cut never lands outside
    the budget (worst case O(n log n) counter calls).

    Args:
        text: Text guaranteed to exceed the budget.
        budget: Maximum tokens per piece (must be >= 1).
        counter: Token counter.

    Returns:
        Non-empty pieces whose concatenation equals ``text``.

    Raises:
        ChunkingError: If no progress can be made (budget too small for any
            single character).
    """
    if counter.count(text) <= budget:
        return [text]
    if budget < 1:
        raise ChunkingError(f"chunk budget must be >= 1, got {budget}")

    lo, hi, best = 1, len(text), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if counter.count(text[:mid]) <= budget:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if best <= 0:
        # A single character exceeds the budget — cannot split further.
        logger.warning(
            "Token budget %d smaller than a single character; keeping oversized piece", budget
        )
        return [text]
    return [text[:best], *_hard_split(text[best:], budget, counter)]


def _split_with(
    text: str,
    separators: Sequence[str],
    budget: int,
    counter: TokenCounter,
) -> list[str]:
    """Recursively split ``text`` by ``separators`` until pieces fit ``budget``.

    Args:
        text: Text to split.
        separators: Separator priority list; ``""`` triggers a hard split.
        budget: Maximum tokens per resulting piece.
        counter: Token counter.

    Returns:
        Pieces whose concatenation equals ``text``.
    """
    if counter.count(text) <= budget:
        return [text]
    for index, separator in enumerate(separators):
        if separator == "":
            return _hard_split(text, budget, counter)
        if separator not in text:
            continue
        parts = text.split(separator)
        pieces: list[str] = []
        for i, part in enumerate(parts):
            piece = part if i == len(parts) - 1 else part + separator
            if not piece:
                continue
            if counter.count(piece) <= budget:
                pieces.append(piece)
            else:
                pieces.extend(_split_with(piece, separators[index + 1 :], budget, counter))
        # Guarantee forward progress even in pathological cases.
        return pieces if pieces else _hard_split(text, budget, counter)
    return _hard_split(text, budget, counter)


def _split_fences(text: str) -> list[tuple[str, str]]:
    """Split ``text`` into ``("prose" | "code", segment)`` parts.

    Fenced code blocks (``` or ~~~) become atomic ``code`` segments; the rest
    is ``prose``. Segments concatenate back to the original text.

    Args:
        text: Full document text.

    Returns:
        Ordered (kind, segment) pairs covering the whole text.
    """
    segments: list[tuple[str, str]] = []
    cursor = 0
    for match in _FENCE_RE.finditer(text):
        if match.start() > cursor:
            segments.append(("prose", text[cursor : match.start()]))
        segments.append(("code", match.group(0)))
        cursor = match.end()
    if cursor < len(text):
        segments.append(("prose", text[cursor:]))
    return segments


def _pack_pieces(
    pieces: Sequence[tuple[int, int]],
    text: str,
    budget: int,
    counter: TokenCounter,
) -> list[tuple[int, int]]:
    """Greedily merge ``(start, end)`` spans into cores within ``budget``.

    Args:
        pieces: Ordered, non-overlapping spans covering the whole text.
        text: Full document text.
        budget: Maximum tokens per core.
        counter: Token counter.

    Returns:
        Ordered core spans (contiguous, covering the full text).
    """
    cores: list[tuple[int, int]] = []
    cur_start: int | None = None
    cur_end = 0

    for start, end in pieces:
        if start == end:
            continue
        if cur_start is None:
            cur_start, cur_end = start, end
            continue
        candidate = text[cur_start:end]
        if counter.count(candidate) <= budget:
            cur_end = end
        else:
            cores.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    if cur_start is not None:
        cores.append((cur_start, cur_end))
    return cores


def _overlap_len(previous_text: str, overlap: int, counter: TokenCounter) -> int:
    """Length (chars) of the largest suffix of ``previous_text`` within budget.

    The cut is snapped back to the nearest whitespace within a small window so
    overlap windows tend to start at a word boundary.

    Args:
        previous_text: Text of the preceding chunk.
        overlap: Maximum tokens of overlap.
        counter: Token counter.

    Returns:
        Number of characters to take from the end (0 when no overlap applies).
    """
    if overlap <= 0 or not previous_text:
        return 0
    lo, hi, best = 1, len(previous_text), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if counter.count(previous_text[-mid:]) <= overlap:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if best <= 0:
        return 0
    # Snap the cut to a word boundary (search back at most 20 chars).
    for cut in range(best, max(0, best - 20), -1):
        boundary = len(previous_text) - cut
        if (
            boundary > 0
            and _WHITESPACE_RE.match(previous_text[boundary - 1])
            and counter.count(previous_text[-cut:]) <= overlap
        ):
            return cut
    return best


class RecursiveChunker:
    """Token-budget recursive chunker with overlap and atomic code fences.

    Args:
        chunk_size: Maximum tokens per chunk core.
        overlap: Maximum tokens of context shared with the previous chunk.
        counter: Token counter (defaults to tiktoken/whitespace fallback).
    """

    def __init__(
        self,
        chunk_size: int = 400,
        overlap: int = 60,
        counter: TokenCounter | None = None,
    ) -> None:
        """Validate budgets and resolve the token counter."""
        if chunk_size < 10:
            raise ChunkingError(f"chunk_size must be >= 10, got {chunk_size}")
        if overlap < 0 or overlap >= chunk_size:
            raise ChunkingError(
                f"overlap must be in [0, chunk_size), got {overlap} for chunk_size {chunk_size}"
            )
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.counter = counter if counter is not None else default_counter()

    def chunk(self, document: Document) -> list[Chunk]:
        """Split a document into overlapping chunks.

        Invariants (asserted by the test-suite):

        * ``document.text[chunk.start:chunk.end] == chunk.text`` for every chunk;
        * cores cover ``document.text`` end-to-end (no gaps);
        * every chunk after the first starts before its predecessor ends
          (overlap > 0 whenever there is more than one chunk);
        * each core respects ``chunk_size`` tokens.

        Args:
            document: Document to chunk.

        Returns:
            Chunks in document order; empty list for blank documents.

        Raises:
            ChunkingError: If the document cannot be chunked.
        """
        text = document.text
        if not text.strip():
            return []

        # 1. Segment into prose/code (code fences atomic).
        segments = _split_fences(text)

        # 2. Split each segment into pieces that fit the budget.
        pieces: list[tuple[int, int]] = []
        cursor = 0
        for kind, segment in segments:
            start = cursor
            cursor += len(segment)
            separators = _CODE_SEPARATORS if kind == "code" else _PROSE_SEPARATORS
            subpieces = _split_with(segment, separators, self.chunk_size, self.counter)
            offset = start
            for piece in subpieces:
                pieces.append((offset, offset + len(piece)))
                offset += len(piece)
            if offset != cursor:  # pragma: no cover - defensive
                raise ChunkingError(f"Internal chunking misalignment in {document.source}")

        # 3. Pack pieces into cores within the token budget.
        cores = _pack_pieces(pieces, text, self.chunk_size, self.counter)
        if not cores:
            return []

        # 4–5. Materialise chunks with overlap from the last *kept* chunk so
        # dedup never breaks the neighbour-overlap invariant.
        chunks: list[Chunk] = []
        seen: set[str] = set()
        last_end: int | None = None
        last_text = ""
        for index, (core_start, core_end) in enumerate(cores):
            if last_end is None or self.overlap == 0:
                start = core_start
            else:
                length = _overlap_len(last_text, self.overlap, self.counter)
                start = max(0, last_end - length)
                if start >= core_end:
                    start = core_start
            end = core_end
            chunk_text = text[start:end]
            if not chunk_text.strip():
                continue
            chunk = Chunk.create(
                doc_id=document.doc_id,
                source=document.source,
                text=chunk_text,
                start=start,
                end=end,
                index=index,
                metadata=dict(document.metadata),
            )
            if chunk.chunk_id in seen:
                logger.debug(
                    "Skipping duplicate chunk_id=%s in %s", chunk.chunk_id, document.source
                )
                continue
            seen.add(chunk.chunk_id)
            chunks.append(chunk)
            last_end = end
            last_text = chunk_text

        logger.debug("Chunked %s into %d chunk(s)", document.source, len(chunks))
        return chunks


def chunk_document(
    document: Document,
    *,
    chunk_size: int = 400,
    overlap: int = 60,
    counter: TokenCounter | None = None,
) -> list[Chunk]:
    """Convenience wrapper: chunk a single document with default settings.

    Args:
        document: Document to chunk.
        chunk_size: Maximum tokens per chunk core.
        overlap: Maximum tokens of overlap with the previous chunk.
        counter: Optional token counter override.

    Returns:
        The resulting chunks in document order.
    """
    return RecursiveChunker(chunk_size=chunk_size, overlap=overlap, counter=counter).chunk(document)
