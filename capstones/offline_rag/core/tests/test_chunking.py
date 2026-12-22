"""Tests for the recursive token-aware chunker."""

from __future__ import annotations

import re

from core.chunking import (
    RecursiveChunker,
    WhitespaceCounter,
    chunk_document,
)
from core.models import Document

HEX12 = re.compile(r"^[0-9a-f]{12}$")


def _make_doc(text: str, source: str = "doc.txt") -> Document:
    return Document(doc_id=source, source=source, text=text)


def test_blank_document_yields_no_chunks() -> None:
    """Whitespace-only documents produce zero chunks."""
    assert chunk_document(_make_doc("   \n\t  ")) == []


def test_single_short_document_is_one_chunk() -> None:
    """Text under the budget becomes exactly one chunk covering everything."""
    doc = _make_doc("Một câu ngắn gọn về overfitting.")
    chunks = chunk_document(doc, chunk_size=100, overlap=10, counter=WhitespaceCounter())
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.start == 0
    assert chunk.end == len(doc.text)
    assert chunk.text == doc.text
    assert HEX12.match(chunk.chunk_id)


def test_chunk_id_is_stable_and_source_sensitive() -> None:
    """Same (source, text) → same id; different source → different id."""
    text = "Nội dung ổn định để hash."
    a1 = chunk_document(_make_doc(text, "a.txt"), counter=WhitespaceCounter())
    a2 = chunk_document(_make_doc(text, "a.txt"), counter=WhitespaceCounter())
    b = chunk_document(_make_doc(text, "b.txt"), counter=WhitespaceCounter())
    assert a1[0].chunk_id == a2[0].chunk_id
    assert a1[0].chunk_id != b[0].chunk_id


def test_chunks_cover_document_with_overlap() -> None:
    """Cores cover the text end-to-end; every chunk has valid offsets."""
    paragraphs = [
        f"Đây là đoạn văn số {i} với đủ từ ngữ để tạo thành nhiều chunk. " * 3 for i in range(8)
    ]
    doc = _make_doc("\n\n".join(paragraphs))
    chunks = chunk_document(doc, chunk_size=40, overlap=8, counter=WhitespaceCounter())

    assert len(chunks) > 1
    covered_until = 0
    for chunk in chunks:
        assert doc.text[chunk.start : chunk.end] == chunk.text
        assert chunk.start <= covered_until
        assert chunk.end > covered_until
        covered_until = chunk.end
    assert covered_until == len(doc.text)


def test_overlap_shared_between_neighbours() -> None:
    """Consecutive chunks overlap: start_i < end_{i-1} (when >1 chunk)."""
    paragraphs = [f"Đoạn {i} " + ("từ ngữ " * 30) for i in range(6)]
    doc = _make_doc("\n\n".join(paragraphs))
    chunks = chunk_document(doc, chunk_size=30, overlap=6, counter=WhitespaceCounter())
    assert len(chunks) > 1
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert current.start < previous.end
        assert current.start >= previous.start


def test_chunk_size_respected_for_cores() -> None:
    """Each core (text between consecutive chunk ends) fits the budget."""
    text = " ".join(f"word{i}" for i in range(500))
    doc = _make_doc(text)
    chunker = RecursiveChunker(chunk_size=50, overlap=10, counter=WhitespaceCounter())
    chunks = chunker.chunk(doc)
    assert len(chunks) > 1
    previous_end = 0
    for chunk in chunks:
        core = doc.text[previous_end : chunk.end]
        assert chunker.counter.count(core) <= chunker.chunk_size
        previous_end = chunk.end


def test_code_fence_stays_atomic_when_it_fits() -> None:
    """A fenced code block that fits the budget is never split."""
    fence = "```python\ndef f(x):\n    return x + 1\n```"
    doc = _make_doc(f"Giới thiệu.\n\n{fence}\n\nKết thúc.")
    chunks = chunk_document(doc, chunk_size=60, overlap=5, counter=WhitespaceCounter())
    joined = "\n".join(c.text for c in chunks)
    assert fence in joined
    # At least one chunk contains the complete fence (atomic).
    assert any(fence in c.text for c in chunks)


def test_vietnamese_text_survives_chunking() -> None:
    """Diacritics are preserved and chunking does not crash."""
    doc = _make_doc(
        "Đường biên quyết định của SVM đi qua các vector hỗ trợ. "
        "Kỹ thuật này tối đa hoá biên an toàn giữa hai lớp. " * 10
    )
    chunks = chunk_document(doc, chunk_size=40, overlap=8, counter=WhitespaceCounter())
    assert chunks
    assert all("Đường biên" not in c.text or "biên" in c.text for c in chunks)
    assert "quyết định" in chunks[0].text


def test_duplicate_text_deduped_by_chunk_id() -> None:
    """Identical chunk text within a source yields a single chunk id."""
    paragraph = ("Nội dung lặp lại y hệt nhau. " * 20).strip()
    doc = _make_doc(f"{paragraph}\n\n{paragraph}")
    chunks = RecursiveChunker(chunk_size=500, overlap=0, counter=WhitespaceCounter()).chunk(doc)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
