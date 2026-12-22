"""Automated evaluation runner.

Loads the golden dataset, scores a batch of system predictions, aggregates
metrics, checks gates, compares against the baseline for regressions, and
writes JSON + Markdown reports.

Predictions input format: a JSONL file with one object per line::

    {"id": "gq001", "answer": "...", "contexts": ["..."], "citations": ["S1"]}

``contexts`` and ``citations`` are optional (empty when absent). Every golden
pair must have a prediction; missing predictions score as empty answers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.config import EvalConfig
from eval.golden_dataset import GoldenDataset, load_golden_dataset
from eval.metrics import (
    AggregatedMetrics,
    MetricResult,
    aggregate_metrics,
    check_thresholds,
    compute_pair_metrics,
)
from eval.regression import RegressionReport, check_regression

logger = logging.getLogger(__name__)


class PredictionError(ValueError):
    """Raised when the predictions file is missing or malformed."""


@dataclass(frozen=True)
class Prediction:
    """One system prediction for a golden pair.

    Attributes:
        id: Golden pair id this prediction answers.
        answer: System answer text.
        contexts: Retrieved context chunks used to ground the answer.
        citations: Citation labels the system claims (informational;
            actual markers are also parsed from the answer text).
    """

    id: str
    answer: str
    contexts: tuple[str, ...] = ()
    citations: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunResult:
    """Full result of one evaluation run.

    Attributes:
        aggregate: Run-level aggregate metrics.
        per_pair: Per-pair metric results in golden-dataset order.
        gate_failures: Threshold gate failures (empty = green).
        regression: Regression comparison against the baseline.
        dataset_size: Number of golden pairs evaluated.
        duration_seconds: Wall-clock runtime of the scoring phase.
        golden_hash: SHA-256 of the golden dataset file (integrity seal).
        predictions_hash: SHA-256 of the predictions file (if loaded from
            disk; ``""`` when predictions were passed in memory).
        started_at: ISO-8601 UTC timestamp of the run.
        report_json_path: Where the JSON report was written (if saved).
        report_md_path: Where the Markdown report was written (if saved).
    """

    aggregate: AggregatedMetrics
    per_pair: tuple[MetricResult, ...]
    gate_failures: tuple[str, ...]
    regression: RegressionReport
    dataset_size: int
    duration_seconds: float
    golden_hash: str
    predictions_hash: str
    started_at: str
    report_json_path: Path | None = None
    report_md_path: Path | None = None

    @property
    def passed(self) -> bool:
        """True when gates are green and no regression was detected."""
        return not self.gate_failures and not self.regression.is_regression

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full run result to a JSON-friendly dict."""
        return {
            "schema_version": 1,
            "started_at": self.started_at,
            "duration_seconds": round(self.duration_seconds, 3),
            "dataset_size": self.dataset_size,
            "golden_hash": self.golden_hash,
            "predictions_hash": self.predictions_hash,
            "aggregate": self.aggregate.to_dict(),
            "gate_failures": list(self.gate_failures),
            "regression": self.regression.to_dict(),
            "passed": self.passed,
            "per_pair": [r.to_dict() for r in self.per_pair],
        }


def _sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def load_predictions(path: Path) -> dict[str, Prediction]:
    """Load predictions from a JSONL file.

    Args:
        path: Path to the JSONL predictions file.

    Returns:
        Mapping of golden pair id to :class:`Prediction`.

    Raises:
        PredictionError: If the file is missing, a line is not JSON, or a
            required field is absent/wrongly typed.
    """
    if not path.is_file():
        raise PredictionError(f"predictions file not found: {path}")

    predictions: dict[str, Prediction] = {}
    for line_no, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise PredictionError(
                f"{path}:{line_no}: invalid JSON: {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise PredictionError(f"{path}:{line_no}: each line must be a JSON object")
        pred = _prediction_from_mapping(raw, f"{path}:{line_no}")
        if pred.id in predictions:
            raise PredictionError(f"{path}:{line_no}: duplicate prediction id {pred.id!r}")
        predictions[pred.id] = pred
    return predictions


def _prediction_from_mapping(raw: Mapping[str, Any], ctx: str) -> Prediction:
    """Validate a raw mapping into a :class:`Prediction`."""
    pid = raw.get("id")
    if not isinstance(pid, str) or not pid.strip():
        raise PredictionError(f"{ctx}: missing or empty 'id'")

    answer = raw.get("answer", "")
    if not isinstance(answer, str):
        raise PredictionError(f"{ctx}: 'answer' must be a string")

    contexts_raw = raw.get("contexts", [])
    if not isinstance(contexts_raw, list) or not all(
        isinstance(c, str) for c in contexts_raw
    ):
        raise PredictionError(f"{ctx}: 'contexts' must be a list of strings")

    citations_raw = raw.get("citations", [])
    if not isinstance(citations_raw, list) or not all(
        isinstance(c, str) for c in citations_raw
    ):
        raise PredictionError(f"{ctx}: 'citations' must be a list of strings")

    return Prediction(
        id=pid.strip(),
        answer=answer,
        contexts=tuple(contexts_raw),
        citations=tuple(citations_raw),
    )


def predictions_from_pairs(
    items: Iterable[Mapping[str, Any]],
) -> dict[str, Prediction]:
    """Build a prediction map from an in-memory iterable of mappings.

    Args:
        items: Iterable of prediction dicts (same schema as JSONL lines).

    Returns:
        Mapping of pair id to :class:`Prediction`.

    Raises:
        PredictionError: On invalid items or duplicate ids.
    """
    predictions: dict[str, Prediction] = {}
    for index, raw in enumerate(items):
        pred = _prediction_from_mapping(raw, f"prediction at index {index}")
        if pred.id in predictions:
            raise PredictionError(f"duplicate prediction id {pred.id!r}")
        predictions[pred.id] = pred
    return predictions


def run_evaluation(
    predictions: Mapping[str, Prediction] | str | Path,
    *,
    golden: GoldenDataset | None = None,
    config: EvalConfig | None = None,
    write_reports: bool = True,
    save_as_baseline: bool = False,
) -> RunResult:
    """Run the full evaluation pipeline.

    Args:
        predictions: Either a mapping of id -> :class:`Prediction`, or a
            path to a JSONL predictions file.
        golden: Pre-loaded golden dataset; loaded from ``config`` when
            omitted.
        config: Evaluation config; ``EvalConfig.from_env()`` is used when
            omitted.
        write_reports: Write ``report.json`` and ``report.md`` under
            ``config.output_dir``.
        save_as_baseline: Also freeze the current aggregates as the new
            baseline at ``config.baseline_path``.

    Returns:
        A :class:`RunResult`.

    Raises:
        GoldenDatasetError: If the golden dataset is invalid.
        PredictionError: If predictions are invalid or incomplete is not
            enforced (missing ids score as empty answers).
    """
    cfg = config or EvalConfig.from_env()
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    if golden is None:
        golden = load_golden_dataset(cfg.golden_path)

    golden_hash = (
        _sha256_file(golden.source_path) if golden.source_path else ""
    )

    if isinstance(predictions, (str, Path)):
        pred_path = Path(predictions)
        pred_map = load_predictions(pred_path)
        predictions_hash = _sha256_file(pred_path)
    else:
        pred_map = dict(predictions)
        predictions_hash = ""

    results: list[MetricResult] = []
    for pair in golden:
        pred = pred_map.get(pair.id)
        answer = pred.answer if pred else ""
        contexts = pred.contexts if pred else ()
        if pred is None:
            logger.warning("no prediction for golden pair %s; scoring empty answer", pair.id)
        results.append(compute_pair_metrics(pair, answer, contexts, cfg))

    agg = aggregate_metrics(results)
    gate_failures = check_thresholds(agg, cfg)
    regression = check_regression(
        agg, cfg, current_gate_failures=list(gate_failures)
    )

    duration = time.perf_counter() - t0
    run = RunResult(
        aggregate=agg,
        per_pair=tuple(results),
        gate_failures=tuple(gate_failures),
        regression=regression,
        dataset_size=len(golden),
        duration_seconds=duration,
        golden_hash=golden_hash,
        predictions_hash=predictions_hash,
        started_at=started.isoformat(),
    )

    if write_reports:
        json_path, md_path = _write_reports(run, cfg, golden)
        run = RunResult(
            aggregate=run.aggregate,
            per_pair=run.per_pair,
            gate_failures=run.gate_failures,
            regression=run.regression,
            dataset_size=run.dataset_size,
            duration_seconds=run.duration_seconds,
            golden_hash=run.golden_hash,
            predictions_hash=run.predictions_hash,
            started_at=run.started_at,
            report_json_path=json_path,
            report_md_path=md_path,
        )

    if save_as_baseline:
        from eval.regression import save_baseline

        save_baseline(
            cfg.baseline_path,
            agg,
            gate_failures=list(gate_failures),
            metadata={
                "golden_hash": golden_hash,
                "predictions_hash": predictions_hash,
                "dataset_size": len(golden),
            },
        )
        logger.info("baseline frozen at %s", cfg.baseline_path)

    return run


def _write_reports(
    run: RunResult, cfg: EvalConfig, golden: GoldenDataset
) -> tuple[Path, Path]:
    """Write JSON and Markdown reports; return their paths."""
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = run.started_at.replace(":", "").replace("-", "")[:15]
    json_path = cfg.output_dir / f"report_{stamp}.json"
    md_path = cfg.output_dir / f"report_{stamp}.md"
    latest_json = cfg.output_dir / "report_latest.json"
    latest_md = cfg.output_dir / "report_latest.md"

    payload = run.to_dict()
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    json_path.write_text(text, encoding="utf-8")
    latest_json.write_text(text, encoding="utf-8")

    md = render_markdown_report(run, golden)
    md_path.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    return json_path, md_path


def render_markdown_report(run: RunResult, golden: GoldenDataset) -> str:
    """Render a human-readable Markdown evaluation report.

    Args:
        run: The completed run result.
        golden: The golden dataset (for counts by type/lang).

    Returns:
        Markdown document text.
    """
    agg = run.aggregate
    reg = run.regression
    lines: list[str] = []
    lines.append("# RAG Evaluation Report")
    lines.append("")
    lines.append(f"- **Started:** {run.started_at}")
    lines.append(f"- **Duration:** {run.duration_seconds:.2f}s")
    lines.append(f"- **Pairs:** {run.dataset_size}")
    lines.append(f"- **Golden SHA-256:** `{run.golden_hash or 'n/a'}`")
    if run.predictions_hash:
        lines.append(f"- **Predictions SHA-256:** `{run.predictions_hash}`")
    lines.append(
        f"- **Overall:** {'PASS' if run.passed else 'FAIL'}"
    )
    lines.append("")

    lines.append("## Headline metrics")
    lines.append("")
    lines.append("| Metric | Value | Gate |")
    lines.append("|---|---:|---:|")
    lines.append(
        f"| mean_faithfulness | {agg.mean_faithfulness:.4f} | >= {cfg_min('min_faithfulness')} |"
    )
    lines.append(
        f"| mean_relevance | {agg.mean_relevance:.4f} | >= {cfg_min('min_relevance')} |"
    )
    lines.append(
        f"| mean_correctness | {agg.mean_correctness:.4f} | >= {cfg_min('min_correctness')} |"
    )
    lines.append(
        f"| pass_rate | {agg.pass_rate:.4f} | >= {cfg_min('min_pass_rate')} |"
    )
    lines.append(f"| refusal_accuracy | {agg.refusal_accuracy:.4f} | 1.0000 |")
    lines.append(
        f"| vietnamese_pass_rate | {agg.vietnamese_pass_rate:.4f} | (monitored) |"
    )
    lines.append("")

    lines.append("## Breakdown")
    lines.append("")
    lines.append("### By pair type (mean correctness)")
    lines.append("")
    for t, v in sorted(agg.per_type.items()):
        lines.append(f"- `{t}`: {v:.4f}")
    lines.append("")
    lines.append("### By language (pass rate)")
    lines.append("")
    for lang, v in sorted(agg.per_lang.items()):
        lines.append(f"- `{lang}`: {v:.4f}")
    lines.append("")
    lines.append(
        f"Dataset composition: "
        f"in={len(golden.by_type['in'])}, "
        f"hybrid={len(golden.by_type['hybrid'])}, "
        f"ooc={len(golden.by_type['ooc'])}; "
        f"en={len(golden.by_lang['en'])}, "
        f"vi={len(golden.by_lang['vi'])}"
    )
    lines.append("")

    lines.append("## Gates")
    lines.append("")
    if run.gate_failures:
        for f in run.gate_failures:
            lines.append(f"- FAIL: {f}")
    else:
        lines.append("- All threshold gates passed.")
    lines.append("")

    lines.append("## Regression vs baseline")
    lines.append("")
    if not reg.has_baseline:
        lines.append(
            f"- No baseline at `{reg.baseline_path}` — first run, "
            "nothing to compare. Freeze with `--save-baseline`."
        )
    else:
        if reg.is_regression:
            lines.append("- **REGRESSION DETECTED**")
        else:
            lines.append("- No regression.")
        for r in reg.regressions:
            lines.append(f"  - regression: {r}")
        for nf in reg.new_failures:
            lines.append(f"  - new gate failure: {nf}")
        for i in reg.improvements:
            lines.append(f"  - improvement: {i}")
        if reg.deltas:
            lines.append("")
            lines.append("| Metric | Delta (current - baseline) |")
            lines.append("|---|---:|")
            for k, v in sorted(reg.deltas.items()):
                lines.append(f"| {k} | {v:+.4f} |")
    lines.append("")

    failed_pairs = [r for r in run.per_pair if not r.passed]
    lines.append("## Failed pairs")
    lines.append("")
    if not failed_pairs:
        lines.append("None.")
    else:
        lines.append("| Pair | Faithfulness | Relevance | Correctness | Issues |")
        lines.append("|---|---:|---:|---:|---|")
        for r in failed_pairs:
            issues: list[str] = []
            if r.missing_keywords:
                issues.append("missing kw: " + ", ".join(r.missing_keywords))
            if r.missing_citations:
                issues.append("missing cite: " + ", ".join(r.missing_citations))
            if not r.refusal_ok:
                issues.append("expected refusal")
            if r.unsupported_sentences:
                issues.append(f"{len(r.unsupported_sentences)} unsupported claim(s)")
            lines.append(
                f"| {r.pair_id} | {r.faithfulness:.3f} | {r.relevance:.3f} | "
                f"{r.correctness:.3f} | {'; '.join(issues) or 'gate'} |"
            )
    lines.append("")
    return "\n".join(lines)


def cfg_min(name: str) -> float:
    """Read a minimum threshold from the active environment config."""
    return getattr(EvalConfig.from_env(), name)
