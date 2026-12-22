#!/usr/bin/env python3
"""CLI entry point for the offline RAG evaluation framework.

Usage::

    # Score a predictions JSONL against the golden dataset
    python -m eval.run_eval --predictions predictions.jsonl

    # Freeze current aggregates as the new baseline
    python -m eval.run_eval --predictions predictions.jsonl --save-baseline

    # Validate the golden dataset only (no scoring)
    python -m eval.run_eval --validate-only

Exit codes:
    0 - all gates passed, no regression
    1 - gate failure or regression detected
    2 - usage / input error (bad args, invalid files)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from eval.config import EvalConfig
from eval.golden_dataset import GoldenDatasetError, load_golden_dataset
from eval.regression import BaselineError
from eval.runner import PredictionError, run_evaluation

logger = logging.getLogger("eval.run_eval")


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for the eval CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m eval.run_eval",
        description="Run offline RAG evaluation against the golden QA dataset.",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Path to predictions JSONL (one object per line with id/answer/contexts).",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=None,
        help="Path to golden dataset JSON (default: eval/data/golden_qa.json).",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Path to baseline JSON for regression comparison.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for report JSON/Markdown output.",
    )
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="Freeze this run's aggregates as the new baseline.",
    )
    parser.add_argument(
        "--no-reports",
        action="store_true",
        help="Skip writing report files (stdout summary only).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate the golden dataset and exit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_stdout",
        help="Print the full run result as JSON to stdout.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def _resolve_config(args: argparse.Namespace) -> EvalConfig:
    """Build an EvalConfig, applying CLI overrides on top of env defaults."""
    cfg = EvalConfig.from_env()
    kwargs = {}
    if args.golden is not None:
        kwargs["golden_path"] = args.golden
    if args.baseline is not None:
        kwargs["baseline_path"] = args.baseline
    if args.output_dir is not None:
        kwargs["output_dir"] = args.output_dir
    if kwargs:
        from dataclasses import replace

        cfg = replace(cfg, **kwargs)
    return cfg


def main(argv: list[str] | None = None) -> int:
    """Run the eval CLI.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 pass, 1 gate/regression failure, 2 input error.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        cfg = _resolve_config(args)
    except ValueError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    try:
        golden = load_golden_dataset(cfg.golden_path)
    except GoldenDatasetError as exc:
        print(f"golden dataset error: {exc}", file=sys.stderr)
        return 2

    print(
        f"Golden dataset: {genetic_pairs(golden)} pairs "
        f"from {golden.source_path}"
    )

    if args.validate_only:
        by_type = golden.by_type
        by_lang = golden.by_lang
        print(
            f"OK: in={len(by_type['in'])} hybrid={len(by_type['hybrid'])} "
            f"ooc={len(by_type['ooc'])} | en={len(by_lang['en'])} "
            f"vi={len(by_lang['vi'])}"
        )
        return 0

    if args.predictions is None:
        print(
            "error: --predictions is required unless --validate-only is set",
            file=sys.stderr,
        )
        return 2

    try:
        result = run_evaluation(
            args.predictions,
            golden=golden,
            config=cfg,
            write_reports=not args.no_reports,
            save_as_baseline=args.save_baseline,
        )
    except (PredictionError, GoldenDatasetError, BaselineError) as exc:
        print(f"eval error: {exc}", file=sys.stderr)
        return 2

    agg = result.aggregate
    print()
    print("=== Aggregate metrics ===")
    print(f"  n_pairs            = {agg.n_pairs}")
    print(f"  mean_faithfulness  = {agg.mean_faithfulness:.4f}")
    print(f"  mean_relevance     = {agg.mean_relevance:.4f}")
    print(f"  mean_correctness   = {agg.mean_correctness:.4f}")
    print(f"  pass_rate          = {agg.pass_rate:.4f}")
    print(f"  refusal_accuracy   = {agg.refusal_accuracy:.4f}")
    print(f"  vi_pass_rate       = {agg.vietnamese_pass_rate:.4f}")
    print(f"  duration           = {result.duration_seconds:.2f}s")

    if result.gate_failures:
        print("\n=== Gate failures ===")
        for failure in result.gate_failures:
            print(f"  FAIL: {failure}")

    reg = result.regression
    if reg.has_baseline:
        print("\n=== Regression vs baseline ===")
        if reg.is_regression:
            print("  REGRESSION DETECTED")
        else:
            print("  no regression")
        for item in reg.regressions:
            print(f"  regression: {item}")
        for item in reg.new_failures:
            print(f"  new gate failure: {item}")
        for item in reg.improvements:
            print(f"  improvement: {item}")
    else:
        print(f"\nNo baseline at {reg.baseline_path} (first run).")

    if args.json_stdout:
        print()
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))

    if result.report_json_path:
        print(f"\nReport JSON: {result.report_json_path}")
    if result.report_md_path:
        print(f"Report MD:   {result.report_md_path}")

    print(f"\nOverall: {'PASS' if result.passed else 'FAIL'}")
    return 0 if result.passed else 1


def genetic_pairs(golden) -> int:
    """Return the number of pairs in a golden dataset (tiny helper)."""
    return len(golden)


if __name__ == "__main__":
    sys.exit(main())
