"""Unit tests for regression detection against a frozen baseline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from eval.config import EvalConfig
from eval.metrics import AggregatedMetrics
from eval.regression import (
    BaselineError,
    check_regression,
    load_baseline,
    save_baseline,
)


def _agg(
    faithfulness: float = 0.85,
    relevance: float = 0.75,
    correctness: float = 0.80,
    pass_rate: float = 0.90,
    refusal_accuracy: float = 1.0,
    vi_pass_rate: float = 0.85,
) -> AggregatedMetrics:
    return AggregatedMetrics(
        n_pairs=60,
        mean_faithfulness=faithfulness,
        mean_relevance=relevance,
        mean_correctness=correctness,
        pass_rate=pass_rate,
        refusal_accuracy=refusal_accuracy,
        vietnamese_pass_rate=vi_pass_rate,
    )


def _config(tmp_path: Path, baseline: Path | None = None) -> EvalConfig:
    return EvalConfig(
        golden_path=tmp_path / "golden.json",
        baseline_path=baseline or tmp_path / "baseline.json",
        output_dir=tmp_path / "reports",
        regression_tolerance=0.03,
    )


def test_no_baseline_means_no_regression(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    report = check_regression(_agg(), cfg)
    assert report.has_baseline is False
    assert report.is_regression is False


def test_identical_to_baseline_is_not_regression(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    save_baseline(baseline_path, _agg())
    cfg = _config(tmp_path, baseline_path)
    report = check_regression(_agg(), cfg)
    assert report.has_baseline is True
    assert report.is_regression is False
    assert report.regressions == ()


def test_drop_beyond_tolerance_is_regression(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    save_baseline(baseline_path, _agg())
    cfg = _config(tmp_path, baseline_path)
    worse = _agg(faithfulness=0.75, pass_rate=0.70)  # -0.10 and -0.20
    report = check_regression(worse, cfg)
    assert report.is_regression is True
    assert any("mean_faithfulness" in r for r in report.regressions)
    assert any("pass_rate" in r for r in report.regressions)


def test_drop_within_tolerance_is_ok(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    save_baseline(baseline_path, _agg())
    cfg = _config(tmp_path, baseline_path)
    slightly_worse = _agg(faithfulness=0.83)  # -0.02 within tolerance 0.03
    report = check_regression(slightly_worse, cfg)
    assert report.is_regression is False


def test_improvement_reported(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    save_baseline(baseline_path, _agg())
    cfg = _config(tmp_path, baseline_path)
    better = _agg(faithfulness=0.95)
    report = check_regression(better, cfg)
    assert report.is_regression is False
    assert any("mean_faithfulness" in i for i in report.improvements)


def test_new_gate_failure_is_regression(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    save_baseline(baseline_path, _agg(), gate_failures=[])
    cfg = _config(tmp_path, baseline_path)
    report = check_regression(
        _agg(),
        cfg,
        current_gate_failures=["mean_faithfulness 0.7000 < 0.7500"],
    )
    assert report.is_regression is True
    assert len(report.new_failures) == 1


def test_malformed_baseline_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(BaselineError, match="not valid JSON"):
        load_baseline(path)


def test_baseline_without_metrics_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad2.json"
    path.write_text(json.dumps({"foo": 1}), encoding="utf-8")
    with pytest.raises(BaselineError, match="metrics"):
        load_baseline(path)


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "bl.json"
    save_baseline(path, _agg(), gate_failures=["x"], metadata={"golden_hash": "abc"})
    loaded = load_baseline(path)
    assert loaded is not None
    assert loaded["metrics"]["mean_faithfulness"] == pytest.approx(0.85)
    assert loaded["gate_failures"] == ["x"]
    assert loaded["metadata"]["golden_hash"] == "abc"
    assert "frozen_at" in loaded
