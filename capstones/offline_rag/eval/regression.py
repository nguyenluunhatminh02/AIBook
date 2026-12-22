"""Regression detection against a frozen baseline metrics file.

A run is a regression when any headline metric drops more than
``regression_tolerance`` below the baseline, or when a previously-passing
gate now fails. Comparisons are deterministic and offline.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.config import EvalConfig
from eval.metrics import AggregatedMetrics

# Headline metrics compared against baseline (higher is better).
HIGHER_IS_BETTER = (
    "mean_faithfulness",
    "mean_relevance",
    "mean_correctness",
    "pass_rate",
    "refusal_accuracy",
    "vietnamese_pass_rate",
)


class BaselineError(ValueError):
    """Raised when a baseline file exists but cannot be parsed."""


@dataclass(frozen=True)
class RegressionReport:
    """Outcome of comparing a run against its baseline.

    Attributes:
        has_baseline: Whether a baseline file was found and loaded.
        baseline_path: Path of the baseline used (if any).
        regressions: One message per metric that dropped beyond tolerance.
        improvements: One message per metric that rose beyond tolerance.
        new_failures: Gate failures present now but absent in baseline.
        is_regression: True when any regression or new gate failure exists.
        deltas: Signed deltas (current - baseline) for each headline metric.
    """

    has_baseline: bool
    baseline_path: Path | None
    regressions: tuple[str, ...] = ()
    improvements: tuple[str, ...] = ()
    new_failures: tuple[str, ...] = ()
    is_regression: bool = False
    deltas: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dict."""
        return {
            "has_baseline": self.has_baseline,
            "baseline_path": str(self.baseline_path) if self.baseline_path else None,
            "regressions": list(self.regressions),
            "improvements": list(self.improvements),
            "new_failures": list(self.new_failures),
            "is_regression": self.is_regression,
            "deltas": {k: round(v, 4) for k, v in self.deltas.items()},
        }


def load_baseline(path: Path) -> dict[str, Any] | None:
    """Load a baseline JSON file.

    Args:
        path: Path to the baseline file.

    Returns:
        The parsed baseline dict, or ``None`` if the file does not exist.

    Raises:
        BaselineError: If the file exists but is not valid JSON or lacks a
            ``metrics`` object.
    """
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BaselineError(f"baseline {path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict) or "metrics" not in raw:
        raise BaselineError(f"baseline {path}: top-level object must contain 'metrics'")
    metrics = raw["metrics"]
    if not isinstance(metrics, dict):
        raise BaselineError(f"baseline {path}: 'metrics' must be an object")
    return raw


def save_baseline(
    path: Path,
    agg: AggregatedMetrics,
    *,
    gate_failures: list[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Write current aggregate metrics as the new frozen baseline.

    Args:
        path: Destination file path (parent dirs are created).
        agg: Aggregated metrics to freeze.
        gate_failures: Gate failures observed at freeze time.
        metadata: Extra fields (dataset hash, git sha, etc.).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "metrics": agg.to_dict(),
        "gate_failures": list(gate_failures or []),
        "metadata": dict(metadata or {}),
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def check_regression(
    agg: AggregatedMetrics,
    config: EvalConfig | None = None,
    *,
    baseline: Mapping[str, Any] | None = None,
    current_gate_failures: list[str] | None = None,
) -> RegressionReport:
    """Compare current aggregates against a baseline.

    Args:
        agg: Metrics from the current run.
        config: Eval config providing ``regression_tolerance`` and gate
            thresholds; defaults are used when omitted.
        baseline: Pre-loaded baseline dict. When ``None``, the baseline is
            loaded from ``config.baseline_path``.
        current_gate_failures: Gate failures from the current run (from
            :func:`eval.metrics.check_thresholds`).

    Returns:
        A :class:`RegressionReport`. ``is_regression`` is true when a
        headline metric dropped beyond tolerance or a new gate failed.

    Raises:
        BaselineError: If the baseline file exists but is malformed.
    """
    cfg = config or EvalConfig()

    if baseline is None:
        loaded = load_baseline(cfg.baseline_path)
    else:
        loaded = dict(baseline) if isinstance(baseline, Mapping) else None
        if loaded is not None and "metrics" not in loaded:
            # Allow passing the metrics dict directly.
            loaded = {"metrics": dict(baseline)}

    if loaded is None:
        return RegressionReport(
            has_baseline=False,
            baseline_path=cfg.baseline_path,
            is_regression=False,
        )

    base_metrics = loaded.get("metrics", {})
    if not isinstance(base_metrics, dict):
        raise BaselineError("baseline 'metrics' must be an object")

    current = agg.to_dict()
    tol = cfg.regression_tolerance
    regressions: list[str] = []
    improvements: list[str] = []
    deltas: dict[str, float] = {}

    for key in HIGHER_IS_BETTER:
        base_val = base_metrics.get(key)
        cur_val = current.get(key)
        if not isinstance(base_val, (int, float)) or not isinstance(
            cur_val, (int, float)
        ):
            continue
        delta = float(cur_val) - float(base_val)
        deltas[key] = delta
        if delta < -tol:
            regressions.append(
                f"{key}: {float(base_val):.4f} -> {float(cur_val):.4f} "
                f"(delta {delta:+.4f} < -{tol:.4f})"
            )
        elif delta > tol:
            improvements.append(
                f"{key}: {float(base_val):.4f} -> {float(cur_val):.4f} "
                f"(delta {delta:+.4f} > +{tol:.4f})"
            )

    base_failures = set(loaded.get("gate_failures") or [])
    current_failures = set(current_gate_failures or [])
    # Normalize messages to their metric prefix for stable comparison.
    new_failures = tuple(
        sorted(f for f in current_failures if f not in base_failures)
    )

    is_regression = bool(regressions) or bool(new_failures)

    return RegressionReport(
        has_baseline=True,
        baseline_path=cfg.baseline_path,
        regressions=tuple(regressions),
        improvements=tuple(improvements),
        new_failures=new_failures,
        is_regression=is_regression,
        deltas=deltas,
    )
