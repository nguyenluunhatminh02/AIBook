"""Configuration for the RAG evaluation framework.

All tunables are read from environment variables so CI and local runs can
override thresholds without code changes. Every variable has a safe default
so ``import eval`` never requires setup.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_EVAL_PKG_DIR = Path(__file__).resolve().parent
DEFAULT_GOLDEN_PATH = _EVAL_PKG_DIR / "data" / "golden_qa.json"


def _env_str(name: str, default: str) -> str:
    """Read a string env var, falling back to ``default`` when unset/blank."""
    value = os.environ.get(name, "").strip()
    return value if value else default


def _env_float(name: str, default: float) -> float:
    """Read a float env var; raise ``ValueError`` on malformed values."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name}={raw!r} is not a valid float"
        ) from exc


def _env_int(name: str, default: int) -> int:
    """Read an int env var; raise ``ValueError`` on malformed values."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name}={raw!r} is not a valid integer"
        ) from exc


@dataclass(frozen=True)
class EvalConfig:
    """Immutable evaluation configuration resolved from the environment.

    Attributes:
        golden_path: Path to the golden QA dataset JSON file.
        baseline_path: Path to the baseline metrics JSON used for regression
            comparison. May not exist on the first run.
        output_dir: Directory where run reports are written.
        min_faithfulness: Minimum mean faithfulness score to pass.
        min_relevance: Minimum mean relevance score to pass.
        min_correctness: Minimum mean answer-correctness score to pass.
        min_keyword_coverage: Minimum fraction of gold keywords that must be
            present for an individual pair to count as correct.
        faithfulness_support_threshold: Minimum fraction of a sentence's
            content tokens that must appear in the retrieved contexts for the
            sentence to count as supported.
        regression_tolerance: Maximum allowed absolute drop per metric versus
            the baseline before the run is flagged as a regression.
        min_pass_rate: Minimum fraction of pairs that must be fully correct.
    """

    golden_path: Path = field(default=DEFAULT_GOLDEN_PATH)
    baseline_path: Path = field(
        default_factory=lambda: Path(
            _env_str(
                "RAG_EVAL_BASELINE_PATH",
                str(_EVAL_PKG_DIR / "data" / "baseline.json"),
            )
        )
    )
    output_dir: Path = field(
        default_factory=lambda: Path(
            _env_str("RAG_EVAL_OUTPUT_DIR", str(_EVAL_PKG_DIR / "reports"))
        )
    )
    min_faithfulness: float = field(
        default_factory=lambda: _env_float("RAG_EVAL_MIN_FAITHFULNESS", 0.75)
    )
    min_relevance: float = field(
        default_factory=lambda: _env_float("RAG_EVAL_MIN_RELEVANCE", 0.60)
    )
    min_correctness: float = field(
        default_factory=lambda: _env_float("RAG_EVAL_MIN_CORRECTNESS", 0.70)
    )
    min_keyword_coverage: float = field(
        default_factory=lambda: _env_float("RAG_EVAL_MIN_KEYWORD_COVERAGE", 0.60)
    )
    faithfulness_support_threshold: float = field(
        default_factory=lambda: _env_float("RAG_EVAL_FAITHFULNESS_THRESHOLD", 0.50)
    )
    regression_tolerance: float = field(
        default_factory=lambda: _env_float("RAG_EVAL_REGRESSION_TOLERANCE", 0.03)
    )
    min_pass_rate: float = field(
        default_factory=lambda: _env_float("RAG_EVAL_MIN_PASS_RATE", 0.80)
    )

    @classmethod
    def from_env(cls) -> EvalConfig:
        """Build a config from environment variables.

        Returns:
            A fully resolved :class:`EvalConfig`.

        Raises:
            ValueError: If any numeric env var is malformed.
        """
        return cls(
            golden_path=Path(
                _env_str("RAG_EVAL_GOLDEN_PATH", str(DEFAULT_GOLDEN_PATH))
            ),
            baseline_path=Path(
                _env_str(
                    "RAG_EVAL_BASELINE_PATH",
                    str(_EVAL_PKG_DIR / "data" / "baseline.json"),
                )
            ),
            output_dir=Path(
                _env_str("RAG_EVAL_OUTPUT_DIR", str(_EVAL_PKG_DIR / "reports"))
            ),
            min_faithfulness=_env_float("RAG_EVAL_MIN_FAITHFULNESS", 0.75),
            min_relevance=_env_float("RAG_EVAL_MIN_RELEVANCE", 0.60),
            min_correctness=_env_float("RAG_EVAL_MIN_CORRECTNESS", 0.70),
            min_keyword_coverage=_env_float("RAG_EVAL_MIN_KEYWORD_COVERAGE", 0.60),
            faithfulness_support_threshold=_env_float(
                "RAG_EVAL_FAITHFULNESS_THRESHOLD", 0.50
            ),
            regression_tolerance=_env_float("RAG_EVAL_REGRESSION_TOLERANCE", 0.03),
            min_pass_rate=_env_float("RAG_EVAL_MIN_PASS_RATE", 0.80),
        )
