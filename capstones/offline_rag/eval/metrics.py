"""Deterministic RAG evaluation metrics.

No LLM judge. Three complementary scores per QA pair:

- **faithfulness**: is every claim in the answer supported by the retrieved
  contexts? Measured by content-token overlap per sentence, plus citation
  resolution when citations are required.
- **relevance**: does the answer address the question? Measured by content
  token overlap between question and answer (ROUGE-L inspired token F1 +
  bigram overlap).
- **answer_correctness**: does the answer match the frozen gold rubric?
  Gold-keyword coverage against ``min_keywords``, citation requirements, and
  refusal-marker matching for out-of-corpus questions.

All scores are floats in ``[0, 1]``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from eval.config import EvalConfig
from eval.golden_dataset import GoldenPair

# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------

# Unicode-aware: keeps Vietnamese diacritics attached to their base letters.
_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_CITATION_RE = re.compile(r"\[S(\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")

# Function words / stopwords that carry little semantic weight for overlap.
_STOPWORDS = frozenset(
    """
    a an the and or but if then else when while of in on at to for from by
    with as is are was were be been being do does did done have has had
    this that these those it its he she they we you i me him her us them
    my your his their our not no yes so than too very can will just about
    into over under again further once here there all any both each few more
    most other some such only own same
    là là của là một là các là những là những là những
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase and split ``text`` into alphanumeric word tokens.

    Args:
        text: Raw text of any language (Unicode-aware for Vietnamese).

    Returns:
        A list of lowercased tokens with stopwords removed.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences for per-claim faithfulness analysis.

    Args:
        text: Raw answer text.

    Returns:
        A list of non-empty sentence strings.
    """
    parts = _SENTENCE_SPLIT_RE.split(text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def extract_citations(text: str) -> list[str]:
    """Extract citation labels like ``S1`` from ``[S1][S3]`` markers.

    Args:
        text: Text possibly containing citation markers.

    Returns:
        Deduplicated citation labels in order of first appearance.
    """
    seen: dict[str, None] = {}
    for match in _CITATION_RE.finditer(text):
        label = f"S{match.group(1)}"
        seen.setdefault(label, None)
    return list(seen)


# ---------------------------------------------------------------------------
# Metric result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricResult:
    """Per-pair metric scores and diagnostic details.

    Attributes:
        pair_id: Golden pair identifier.
        faithfulness: Supported-claim fraction in ``[0, 1]``.
        relevance: Question-answer token overlap in ``[0, 1]``.
        correctness: Gold rubric score in ``[0, 1]``.
        passed: Whether the pair passes all gates for its type.
        keyword_coverage: Fraction of gold keywords present (1.0 for
            refusal pairs that refuse correctly, 0.0 otherwise).
        citation_ok: Whether required citations resolved (True when the
            pair requires none).
        refusal_ok: Whether refusal behavior matched expectation (True
            when no refusal is expected).
        unsupported_sentences: Sentences judged unsupported by contexts.
        missing_keywords: Gold keywords absent from the answer.
        missing_citations: Required citation labels absent from the answer.
        details: Free-form diagnostics (thresholds, counts, etc.).
    """

    pair_id: str
    faithfulness: float
    relevance: float
    correctness: float
    passed: bool
    keyword_coverage: float = 1.0
    citation_ok: bool = True
    refusal_ok: bool = True
    unsupported_sentences: tuple[str, ...] = ()
    missing_keywords: tuple[str, ...] = ()
    missing_citations: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dict."""
        return {
            "pair_id": self.pair_id,
            "faithfulness": round(self.faithfulness, 4),
            "relevance": round(self.relevance, 4),
            "correctness": round(self.correctness, 4),
            "passed": self.passed,
            "keyword_coverage": round(self.keyword_coverage, 4),
            "citation_ok": self.citation_ok,
            "refusal_ok": self.refusal_ok,
            "unsupported_sentences": list(self.unsupported_sentences),
            "missing_keywords": list(self.missing_keywords),
            "missing_citations": list(self.missing_citations),
            "details": self.details,
        }


@dataclass(frozen=True)
class AggregatedMetrics:
    """Mean scores across a run plus pass rates.

    Attributes:
        n_pairs: Number of evaluated pairs.
        mean_faithfulness: Mean faithfulness score.
        mean_relevance: Mean relevance score.
        mean_correctness: Mean correctness score.
        pass_rate: Fraction of pairs with ``passed=True``.
        refusal_accuracy: Fraction of expected-refusal pairs refused
            correctly (1.0 when there are none).
        vietnamese_pass_rate: Pass rate over Vietnamese pairs (1.0 when
            there are none).
        per_type: Mean correctness grouped by pair type.
        per_lang: Mean pass rate grouped by language.
    """

    n_pairs: int
    mean_faithfulness: float
    mean_relevance: float
    mean_correctness: float
    pass_rate: float
    refusal_accuracy: float
    vietnamese_pass_rate: float
    per_type: dict[str, float] = field(default_factory=dict)
    per_lang: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dict."""
        return {
            "n_pairs": self.n_pairs,
            "mean_faithfulness": round(self.mean_faithfulness, 4),
            "mean_relevance": round(self.mean_relevance, 4),
            "mean_correctness": round(self.mean_correctness, 4),
            "pass_rate": round(self.pass_rate, 4),
            "refusal_accuracy": round(self.refusal_accuracy, 4),
            "vietnamese_pass_rate": round(self.vietnamese_pass_rate, 4),
            "per_type": {k: round(v, 4) for k, v in self.per_type.items()},
            "per_lang": {k: round(v, 4) for k, v in self.per_lang.items()},
        }


# ---------------------------------------------------------------------------
# Individual metric functions
# ---------------------------------------------------------------------------


def token_f1(predicted: Sequence[str], reference: Sequence[str]) -> float:
    """Token-level F1 between two token lists.

    Args:
        predicted: Predicted tokens.
        reference: Reference tokens.

    Returns:
        F1 score in ``[0, 1]``; 0.0 when either side is empty.
    """
    if not predicted or not reference:
        return 0.0
    pred_counts: dict[str, int] = {}
    for tok in predicted:
        pred_counts[tok] = pred_counts.get(tok, 0) + 1
    ref_counts: dict[str, int] = {}
    for tok in reference:
        ref_counts[tok] = ref_counts.get(tok, 0) + 1

    overlap = 0
    for tok, count in pred_counts.items():
        overlap += min(count, ref_counts.get(tok, 0))

    if overlap == 0:
        return 0.0
    precision = overlap / sum(pred_counts.values())
    recall = overlap / sum(ref_counts.values())
    return 2 * precision * recall / (precision + recall)


def bigram_overlap(predicted: Sequence[str], reference: Sequence[str]) -> float:
    """Fraction of reference bigrams present in predicted text.

    Args:
        predicted: Predicted tokens.
        reference: Reference tokens.

    Returns:
        Overlap ratio in ``[0, 1]``; 0.0 when fewer than 2 reference tokens.
    """
    if len(reference) < 2:
        return 1.0 if token_f1(predicted, reference) > 0 else 0.0
    ref_bigrams = {
        (reference[i], reference[i + 1]) for i in range(len(reference) - 1)
    }
    if not ref_bigrams:
        return 0.0
    pred_bigrams = {
        (predicted[i], predicted[i + 1]) for i in range(len(predicted) - 1)
    }
    hit = len(ref_bigrams & pred_bigrams)
    return hit / len(ref_bigrams)


def compute_relevance(question: str, answer: str) -> float:
    """Relevance = mean of token F1 and bigram overlap between Q and A.

    Args:
        question: The user question.
        answer: The system answer.

    Returns:
        Score in ``[0, 1]``. Empty answer scores 0.
    """
    if not answer or not answer.strip():
        return 0.0
    q_tokens = tokenize(question)
    a_tokens = tokenize(answer)
    if not q_tokens or not a_tokens:
        return 0.0
    f1 = token_f1(a_tokens, q_tokens)
    bigrams = bigram_overlap(a_tokens, q_tokens)
    # Keyword-hit boost: how many question content tokens appear in answer.
    q_set = set(q_tokens)
    hit_ratio = len(q_set & set(a_tokens)) / len(q_set) if q_set else 0.0
    return max(0.0, min(1.0, 0.4 * f1 + 0.3 * bigrams + 0.3 * hit_ratio))


def compute_faithfulness(
    answer: str,
    contexts: Sequence[str],
    *,
    support_threshold: float = 0.5,
    require_citations: bool = False,
    required_citations: Sequence[str] = (),
) -> tuple[float, list[str]]:
    """Score how well the answer is supported by retrieved contexts.

    Each sentence must share at least ``support_threshold`` of its content
    tokens with the concatenated contexts. When citations are required, the
    score is multiplied by the fraction of required citations present.

    Args:
        answer: System answer text.
        contexts: Retrieved context chunks (already labeled or raw).
        support_threshold: Minimum content-token overlap for a supported
            sentence.
        require_citations: Whether citation resolution gates the score.
        required_citations: Citation labels that must appear.

    Returns:
        A tuple of (score in ``[0, 1]``, list of unsupported sentences).
    """
    if not answer or not answer.strip():
        return 0.0, []

    sentences = split_sentences(answer)
    if not sentences:
        return 0.0, []

    context_tokens = set(tokenize("\n".join(contexts))) if contexts else set()
    unsupported: list[str] = []
    supported_count = 0

    for sentence in sentences:
        s_tokens = tokenize(sentence)
        if not s_tokens:
            continue
        # A sentence is trivially supported if it is only a citation marker
        # or very short (e.g. "See [S1].").
        if len(s_tokens) <= 2:
            supported_count += 1
            continue
        if not context_tokens:
            unsupported.append(sentence)
            continue
        overlap = sum(1 for t in s_tokens if t in context_tokens) / len(s_tokens)
        if overlap >= support_threshold:
            supported_count += 1
        else:
            unsupported.append(sentence)

    scorable = sum(1 for s in sentences if tokenize(s))
    base = supported_count / scorable if scorable else 0.0

    citation_factor = 1.0
    if require_citations and required_citations:
        found = set(extract_citations(answer))
        missing = [c for c in required_citations if c not in found]
        citation_factor = 1.0 - len(missing) / len(required_citations)

    score = base * citation_factor
    return max(0.0, min(1.0, score)), unsupported


def compute_correctness(
    pair: GoldenPair, answer: str
) -> tuple[float, float, bool, bool, list[str], list[str]]:
    """Score the frozen gold rubric for one pair.

    For refusal pairs: correct when any refusal marker appears in the answer.
    For normal pairs: keyword coverage (``found / required``) gated by
    ``min_keywords``, combined with citation resolution.

    Args:
        pair: The golden pair defining the rubric.
        answer: System answer text.

    Returns:
        Tuple of
        (correctness, keyword_coverage, citation_ok, refusal_ok,
         missing_keywords, missing_citations).
    """
    answer_l = answer or ""

    if pair.expected_refusal:
        refused = any(marker.lower() in answer_l.lower() for marker in pair.refusal_markers)
        # A refusal answer should not also dump fabricated gold keywords —
        # but we only score the refusal behavior itself.
        score = 1.0 if refused else 0.0
        return score, score, True, refused, [], []

    tokens = set(tokenize(answer_l))
    # Keyword match is case-insensitive substring OR token-set membership,
    # so multi-word keywords like "maximum margin" work.
    answer_lower = answer_l.lower()
    found: list[str] = []
    missing: list[str] = []
    for kw in pair.gold_keywords:
        kw_tokens = tokenize(kw)
        # Token-set match only when the keyword yields tokens; otherwise an
        # empty set would be a vacuous subset of any answer (e.g. "L2").
        token_match = bool(kw_tokens) and set(kw_tokens) <= tokens
        if kw.lower() in answer_lower or token_match:
            found.append(kw)
        else:
            missing.append(kw)

    if pair.gold_keywords:
        coverage = len(found) / len(pair.gold_keywords)
        keywords_ok = len(found) >= pair.min_keywords
    else:
        coverage = 1.0
        keywords_ok = True

    found_cites = set(extract_citations(answer_l))
    missing_cites = [c for c in pair.required_citations if c not in found_cites]
    citation_ok = not missing_cites

    # Correctness = coverage scaled down when gates fail (still continuous
    # so regressions are measurable, not just pass/fail flips).
    score = coverage
    if not keywords_ok:
        score *= 0.5
    if not citation_ok:
        score *= 0.5

    return (
        max(0.0, min(1.0, score)),
        coverage,
        citation_ok,
        True,
        missing,
        missing_cites,
    )


def compute_pair_metrics(
    pair: GoldenPair,
    answer: str,
    contexts: Sequence[str],
    config: EvalConfig | None = None,
) -> MetricResult:
    """Compute all metrics for a single golden pair.

    Args:
        pair: Golden pair under evaluation.
        answer: System answer text.
        contexts: Retrieved contexts for the question.
        config: Optional config; defaults are used when omitted.

    Returns:
        A :class:`MetricResult` with scores and diagnostics.
    """
    cfg = config or EvalConfig()

    faithfulness, unsupported = compute_faithfulness(
        answer,
        contexts,
        support_threshold=cfg.faithfulness_support_threshold,
        require_citations=pair.requires_citation,
        required_citations=pair.required_citations,
    )
    relevance = compute_relevance(pair.question, answer)
    (
        correctness,
        coverage,
        citation_ok,
        refusal_ok,
        missing_keywords,
        missing_citations,
    ) = compute_correctness(pair, answer)

    if pair.expected_refusal:
        # For refusals: faithfulness/relevance are secondary; the gate is
        # the refusal itself. Score them but gate only on refusal_ok.
        passed = refusal_ok
    else:
        passed = (
            citation_ok
            and coverage >= cfg.min_keyword_coverage
            and len(pair.gold_keywords) == 0
            or (
                citation_ok
                and (
                    not pair.gold_keywords
                    or coverage * len(pair.gold_keywords) >= pair.min_keywords
                )
            )
        )

    details: dict[str, Any] = {
        "type": pair.type,
        "lang": pair.lang,
        "min_keywords": pair.min_keywords,
        "n_gold_keywords": len(pair.gold_keywords),
        "expected_refusal": pair.expected_refusal,
        "support_threshold": cfg.faithfulness_support_threshold,
    }

    return MetricResult(
        pair_id=pair.id,
        faithfulness=faithfulness,
        relevance=relevance,
        correctness=correctness,
        passed=bool(passed),
        keyword_coverage=coverage,
        citation_ok=citation_ok,
        refusal_ok=refusal_ok,
        unsupported_sentences=tuple(unsupported),
        missing_keywords=tuple(missing_keywords),
        missing_citations=tuple(missing_citations),
        details=details,
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    """Arithmetic mean; 0.0 for an empty sequence."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def aggregate_metrics(results: Iterable[MetricResult]) -> AggregatedMetrics:
    """Aggregate per-pair results into run-level means and pass rates.

    Args:
        results: Per-pair metric results.

    Returns:
        An :class:`AggregatedMetrics` summary.
    """
    results_list = list(results)
    if not results_list:
        return AggregatedMetrics(
            n_pairs=0,
            mean_faithfulness=0.0,
            mean_relevance=0.0,
            mean_correctness=0.0,
            pass_rate=0.0,
            refusal_accuracy=1.0,
            vietnamese_pass_rate=1.0,
        )

    # Pair metadata needed for subgroup rates is carried in details.
    faithfulness = [r.faithfulness for r in results_list]
    relevance = [r.relevance for r in results_list]
    correctness = [r.correctness for r in results_list]
    passed = [1.0 if r.passed else 0.0 for r in results_list]

    refusal_pairs = [r for r in results_list if r.details.get("expected_refusal")]
    refusal_acc = (
        _mean([1.0 if r.refusal_ok else 0.0 for r in refusal_pairs])
        if refusal_pairs
        else 1.0
    )

    vi_pairs = [r for r in results_list if r.details.get("lang") == "vi"]
    vi_pass = (
        _mean([1.0 if r.passed else 0.0 for r in vi_pairs]) if vi_pairs else 1.0
    )

    per_type: dict[str, list[float]] = {}
    per_lang: dict[str, list[float]] = {}
    for r in results_list:
        t = str(r.details.get("type", "unknown"))
        lang = str(r.details.get("lang", "unknown"))
        per_type.setdefault(t, []).append(r.correctness)
        per_lang.setdefault(lang, []).append(1.0 if r.passed else 0.0)

    return AggregatedMetrics(
        n_pairs=len(results_list),
        mean_faithfulness=_mean(faithfulness),
        mean_relevance=_mean(relevance),
        mean_correctness=_mean(correctness),
        pass_rate=_mean(passed),
        refusal_accuracy=refusal_acc,
        vietnamese_pass_rate=vi_pass,
        per_type={k: _mean(v) for k, v in per_type.items()},
        per_lang={k: _mean(v) for k, v in per_lang.items()},
    )


def check_thresholds(
    agg: AggregatedMetrics, config: EvalConfig | None = None
) -> list[str]:
    """Check aggregate metrics against configured gates.

    Args:
        agg: Aggregated metrics from a run.
        config: Optional config; defaults are used when omitted.

    Returns:
        A list of human-readable gate failure messages (empty = all pass).
    """
    cfg = config or EvalConfig()
    failures: list[str] = []
    if agg.n_pairs == 0:
        return ["no pairs evaluated"]

    if agg.mean_faithfulness < cfg.min_faithfulness:
        failures.append(
            f"mean_faithfulness {agg.mean_faithfulness:.4f} < "
            f"{cfg.min_faithfulness:.4f}"
        )
    if agg.mean_relevance < cfg.min_relevance:
        failures.append(
            f"mean_relevance {agg.mean_relevance:.4f} < {cfg.min_relevance:.4f}"
        )
    if agg.mean_correctness < cfg.min_correctness:
        failures.append(
            f"mean_correctness {agg.mean_correctness:.4f} < "
            f"{cfg.min_correctness:.4f}"
        )
    if agg.pass_rate < cfg.min_pass_rate:
        failures.append(
            f"pass_rate {agg.pass_rate:.4f} < {cfg.min_pass_rate:.4f}"
        )
    return failures
