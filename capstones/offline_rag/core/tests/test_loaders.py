"""Tests for document loaders (txt/md/csv/html, encodings, directories)."""

from __future__ import annotations

from pathlib import Path

import pytest
from core.exceptions import DocumentLoadError
from core.loaders import load_directory, load_document, load_paths


def test_load_txt_and_markdown(tmp_path: Path) -> None:
    """Plain text and markdown files load with their content intact."""
    txt = tmp_path / "note.txt"
    txt.write_text("Xin chào thế giới.", encoding="utf-8")
    md = tmp_path / "lesson.md"
    md.write_text("# Tiêu đề\n\nNội dung bài học.", encoding="utf-8")

    doc_txt = load_document(txt)
    doc_md = load_document(md)
    assert doc_txt.text == "Xin chào thế giới."
    assert doc_md.text.startswith("# Tiêu đề")
    assert doc_md.metadata["extension"] == "md"


def test_load_utf8_sig_strips_bom(tmp_path: Path) -> None:
    """A UTF-8 BOM must not leak into the document text."""
    path = tmp_path / "bom.txt"
    path.write_bytes("Nội dung có BOM.".encode("utf-8-sig"))
    doc = load_document(path)
    assert not doc.text.startswith("﻿")
    assert doc.text.startswith("Nội dung")


def test_load_html_strips_script_and_style(tmp_path: Path) -> None:
    """HTML loads extract visible text only (no script/style)."""
    path = tmp_path / "page.html"
    path.write_text(
        "<html><head><style>body{color:red}</style></head>"
        "<body><h1>Tiêu đề</h1><p>Đoạn văn visible.</p>"
        "<script>alert('x')</script></body></html>",
        encoding="utf-8",
    )
    doc = load_document(path)
    assert "Tiêu đề" in doc.text
    assert "Đoạn văn visible." in doc.text
    assert "color:red" not in doc.text
    assert "alert" not in doc.text


def test_load_csv_prefers_text_column(tmp_path: Path) -> None:
    """CSV with a `text` column uses it as the body, other cols as prefix."""
    path = tmp_path / "docs.csv"
    path.write_text(
        "id,text\n"
        '1,"GridSearchCV tunes hyperparameters."\n'
        '2,"Overfitting means poor generalization."\n',
        encoding="utf-8",
    )
    doc = load_document(path)
    assert "GridSearchCV tunes hyperparameters." in doc.text
    assert "id: 1" in doc.text
    assert "Overfitting means poor generalization." in doc.text


def test_missing_file_raises(tmp_path: Path) -> None:
    """A missing path raises DocumentLoadError (strict loaders)."""
    with pytest.raises(DocumentLoadError, match="not found"):
        load_document(tmp_path / "nope.txt")


def test_empty_file_raises(tmp_path: Path) -> None:
    """Empty files are rejected instead of silently indexing blanks."""
    path = tmp_path / "empty.txt"
    path.write_text("   \n", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="Empty"):
        load_document(path)


def test_unsupported_extension_raises(tmp_path: Path) -> None:
    """Unsupported extensions raise DocumentLoadError listing the allowed set."""
    path = tmp_path / "data.bin"
    path.write_bytes(b"\x00\x01")
    with pytest.raises(DocumentLoadError, match="Unsupported"):
        load_document(path)


def test_load_directory_recursive_sorted(tmp_path: Path) -> None:
    """Directory loads recurse, filter by extension and sort by path."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "b.md").write_text("B doc", encoding="utf-8")
    (tmp_path / "a.txt").write_text("A doc", encoding="utf-8")
    (tmp_path / "sub" / "c.txt").write_text("C doc", encoding="utf-8")
    (tmp_path / "skip.bin").write_bytes(b"x")

    docs = load_directory(tmp_path)
    names = [Path(d.source).name for d in docs]
    assert names == ["a.txt", "b.md", "c.txt"]


def test_load_directory_non_recursive(tmp_path: Path) -> None:
    """recursive=False ignores subdirectories."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "hidden.txt").write_text("hidden", encoding="utf-8")
    (tmp_path / "top.txt").write_text("top", encoding="utf-8")
    docs = load_directory(tmp_path, recursive=False)
    assert [Path(d.source).name for d in docs] == ["top.txt"]


def test_load_paths_mixes_files_and_dirs(tmp_path: Path) -> None:
    """load_paths accepts a mix of files and directories."""
    (tmp_path / "dir").mkdir()
    (tmp_path / "dir" / "inner.txt").write_text("inner", encoding="utf-8")
    single = tmp_path / "single.txt"
    single.write_text("single", encoding="utf-8")

    docs = load_paths([single, tmp_path / "dir"])
    assert len(docs) == 2
    assert any("inner" in d.text for d in docs)


def test_load_directory_missing_raises(tmp_path: Path) -> None:
    """Missing directory raises DocumentLoadError."""
    with pytest.raises(DocumentLoadError, match="Directory not found"):
        load_directory(tmp_path / "missing")
