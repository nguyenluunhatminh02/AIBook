"""Unit tests for the evaluation runner and prediction loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from eval.config import EvalConfig
from eval.golden_dataset import load_golden_dataset
from eval.runner import (
    PredictionError,
    load_predictions,
    predictions_from_pairs,
    run_evaluation,
)


def _write_predictions(path: Path, items: list[dict]) -> Path:
    lines = [json.dumps(item, ensure_ascii=False) for item in items]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _golden(tmp_path: Path):
    """Load the shipped golden dataset (no minimum override)."""
    return load_golden_dataset(enforce_minimum=True)


def _config(tmp_path: Path) -> EvalConfig:
    return EvalConfig(
        golden_path=Path(__file__).resolve().parents[1] / "data" / "golden_qa.json",
        baseline_path=tmp_path / "baseline.json",
        output_dir=tmp_path / "reports",
        # Loose gates so a synthetic run focuses on plumbing, not thresholds.
        min_faithfulness=0.0,
        min_relevance=0.0,
        min_correctness=0.0,
        min_keyword_coverage=0.0,
        min_pass_rate=0.0,
        regression_tolerance=1.0,
    )


def test_load_predictions_valid(tmp_path: Path) -> None:
    path = _write_predictions(
        tmp_path / "preds.jsonl",
        [
            {"id": "gq001", "answer": "overfitting noise", "contexts": ["ctx"]},
            {"id": "gq002", "answer": "grid search"},
        ],
    )
    preds = load_predictions(path)
    assert set(preds) == {"gq001", "gq002"}
    assert preds["gq001"].contexts == ("ctx",)


def test_load_predictions_missing_file(tmp_path: Path) -> None:
    with pytest.raises(PredictionError, match="not found"):
        load_predictions(tmp_path / "nope.jsonl")


def test_load_predictions_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("{broken\n", encoding="utf-8")
    with pytest.raises(PredictionError, match="invalid JSON"):
        load_predictions(path)


def test_load_predictions_duplicate_id(tmp_path: Path) -> None:
    path = _write_predictions(
        tmp_path / "dup.jsonl",
        [
            {"id": "gq001", "answer": "a"},
            {"id": "gq001", "answer": "b"},
        ],
    )
    with pytest.raises(PredictionError, match="duplicate"):
        load_predictions(path)


def test_load_predictions_wrong_types(tmp_path: Path) -> None:
    path = _write_predictions(tmp_path / "t.jsonl", [{"id": "gq001", "answer": 42}])
    with pytest.raises(PredictionError, match="answer"):
        load_predictions(path)


def test_predictions_from_pairs_memory() -> None:
    preds = predictions_from_pairs(
        [{"id": "x", "answer": "a"}, {"id": "y", "answer": "b"}]
    )
    assert preds["x"].answer == "a"
    with pytest.raises(PredictionError, match="duplicate"):
        predictions_from_pairs([{"id": "x", "answer": "a"}, {"id": "x", "answer": "b"}])


def test_run_evaluation_end_to_end(tmp_path: Path) -> None:
    """A full run writes reports and produces aggregate metrics."""
    golden = _golden(tmp_path)
    cfg = _config(tmp_path)

    # Build predictions: good answers for in/hybrid, refusals for ooc.
    items = []
    for pair in golden:
        if pair.expected_refusal:
            items.append(
                {"id": pair.id, "answer": "Không có đủ dữ liệu để trả lời."}
            )
        else:
            # Include all gold keywords + required citations to maximize score.
            answer = " ".join(pair.gold_keywords)
            if pair.required_citations:
                answer += " " + " ".join(f"[{c}]" for c in pair.required_citations)
            items.append(
                {
                    "id": pair.id,
                    "answer": answer,
                    "contexts": list(pair.gold_keywords),
                }
            )

    preds_path = _write_predictions(tmp_path / "preds.jsonl", items)
    result = run_evaluation(preds_path, golden=golden, config=cfg, write_reports=True)

    assert result.dataset_size == len(golden)
    assert result.aggregate.n_pairs == len(golden)
    assert result.per_pair[0].pair_id == golden.pairs[0].id
    assert result.report_json_path is not None and result.report_json_path.is_file()
    assert result.report_md_path is not None and result.report_md_path.is_file()
    # Golden hash sealed into the report
    assert len(result.golden_hash) == 64

    # Round-trip the JSON report
    payload = json.loads(result.report_json_path.read_text(encoding="utf-8"))
    assert payload["dataset_size"] == len(golden)
    assert "aggregate" in payload
    assert len(payload["per_pair"]) == len(golden)


def test_run_evaluation_missing_predictions_score_empty(tmp_path: Path) -> None:
    """Pairs without predictions are scored as empty answers."""
    golden = _golden(tmp_path)
    cfg = _config(tmp_path)
    # Only provide one prediction
    preds = predictions_from_pairs(
        [{"id": golden.pairs[0].id, "answer": "filler"}]
    )
    result = run_evaluation(preds, golden=golden, config=cfg, write_reports=False)
    assert result.dataset_size == len(golden)
    # Most pairs had no prediction -> correctness near 0 for them
    empty = [r for r in result.per_pair if r.pair_id != golden.pairs[0].id]
    assert all(r.correctness == 0.0 for r in empty if not r.details.get("expected_refusal"))


def test_run_evaluation_save_baseline(tmp_path: Path) -> None:
    golden = _golden(tmp_path)
    cfg = _config(tmp_path)
    preds = predictions_from_pairs([])
    result = run_evaluation(
        preds,
        golden=golden,
        config=cfg,
        write_reports=False,
        save_as_baseline=True,
    )
    assert cfg.baseline_path.is_file()
    baseline = json.loads(cfg.baseline_path.read_text(encoding="utf-8"))
    assert baseline["metrics"]["n_pairs"] == len(golden)
    assert baseline["metadata"]["golden_hash"] == result.golden_hash
