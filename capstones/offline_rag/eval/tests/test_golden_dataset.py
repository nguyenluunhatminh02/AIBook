"""Unit tests for golden dataset loading and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from eval.golden_dataset import (
    GoldenDatasetError,
    GoldenPair,
    load_golden_dataset,
)


def test_load_default_golden_dataset() -> None:
    """The shipped golden dataset loads and meets the 50+ pair gate."""
    dataset = load_golden_dataset()
    assert len(dataset) >= 50
    ids = [p.id for p in dataset]
    assert len(ids) == len(set(ids)), "duplicate ids"
    # Composition checks from the capstone plan
    by_type = dataset.by_type
    assert len(by_type["ooc"]) >= 5
    assert len(by_type["in"]) >= 20
    assert len(dataset.by_lang["vi"]) >= 10


def test_pair_from_dict_rejects_bad_type() -> None:
    """Invalid pair type raises GoldenDatasetError."""
    with pytest.raises(GoldenDatasetError, match="type"):
        GoldenPair.from_dict(
            {"id": "x", "question": "q?", "type": "bogus", "lang": "en"},
            0,
        )


def test_pair_from_dict_rejects_bad_lang() -> None:
    """Invalid lang raises GoldenDatasetError."""
    with pytest.raises(GoldenDatasetError, match="lang"):
        GoldenPair.from_dict(
            {"id": "x", "question": "q?", "type": "in", "lang": "fr"},
            0,
        )


def test_pair_from_dict_requires_rubric() -> None:
    """Non-refusal pairs need gold_keywords or required_citations."""
    with pytest.raises(GoldenDatasetError, match="gold_keywords"):
        GoldenPair.from_dict(
            {"id": "x", "question": "q?", "type": "in", "lang": "en"},
            0,
        )


def test_refusal_pair_must_not_have_gold_keywords() -> None:
    """Refusal pairs with gold_keywords are rejected."""
    with pytest.raises(GoldenDatasetError, match="refusal"):
        GoldenPair.from_dict(
            {
                "id": "x",
                "question": "q?",
                "type": "ooc",
                "lang": "en",
                "expected_refusal": True,
                "gold_keywords": ["foo"],
            },
            0,
        )


def test_min_keywords_default_is_60_percent() -> None:
    """min_keywords defaults to ceil(0.6 * len(gold_keywords))."""
    pair = GoldenPair.from_dict(
        {
            "id": "x",
            "question": "q?",
            "type": "in",
            "lang": "en",
            "gold_keywords": ["a", "b", "c", "d", "e"],
        },
        0,
    )
    assert pair.min_keywords == 3  # ceil(0.6 * 5) = 3


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    """Duplicate pair ids raise GoldenDatasetError."""
    payload = {
        "pairs": [
            {
                "id": "dup",
                "question": "q1?",
                "type": "in",
                "lang": "en",
                "gold_keywords": ["a"],
            },
            {
                "id": "dup",
                "question": "q2?",
                "type": "in",
                "lang": "en",
                "gold_keywords": ["b"],
            },
        ]
    }
    path = tmp_path / "dup.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(GoldenDatasetError, match="duplicate"):
        load_golden_dataset(path, enforce_minimum=False)


def test_minimum_enforced(tmp_path: Path) -> None:
    """Fewer than 50 pairs fails when enforce_minimum=True."""
    payload = {
        "pairs": [
            {
                "id": f"g{i}",
                "question": "q?",
                "type": "in",
                "lang": "en",
                "gold_keywords": ["a"],
            }
            for i in range(10)
        ]
    }
    path = tmp_path / "small.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(GoldenDatasetError, match="at least"):
        load_golden_dataset(path)
    # But allowed when enforcement is off
    ds = load_golden_dataset(path, enforce_minimum=False)
    assert len(ds) == 10


def test_missing_file_raises(tmp_path: Path) -> None:
    """Missing golden file raises GoldenDatasetError."""
    with pytest.raises(GoldenDatasetError, match="not found"):
        load_golden_dataset(tmp_path / "nope.json")


def test_by_id_lookup() -> None:
    """by_id returns the correct pair and raises KeyError when absent."""
    ds = load_golden_dataset()
    first = ds.pairs[0]
    assert ds.by_id(first.id) is first
    with pytest.raises(KeyError):
        ds.by_id("does-not-exist")
