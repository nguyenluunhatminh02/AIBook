"""Unit tests for deterministic RAG evaluation metrics."""

from __future__ import annotations

import pytest
from eval.golden_dataset import GoldenPair
from eval.metrics import (
    AggregatedMetrics,
    MetricResult,
    aggregate_metrics,
    bigram_overlap,
    check_thresholds,
    compute_correctness,
    compute_faithfulness,
    compute_pair_metrics,
    compute_relevance,
    extract_citations,
    split_sentences,
    token_f1,
    tokenize,
)

# ---------------------------------------------------------------------------
# Tokenization helpers
# ---------------------------------------------------------------------------


def test_tokenize_lowercase_and_strip_stopwords() -> None:
    tokens = tokenize("The quick brown fox jumps over the lazy dog")
    assert "quick" in tokens
    assert "brown" in tokens
    assert "the" not in tokens
    assert "over" not in tokens


def test_tokenize_preserves_vietnamese_diacritics() -> None:
    tokens = tokenize("Mô hình học sâu hoạt động tốt")
    assert "mô" in tokens or "hình" in tokens
    assert "học" in tokens
    assert "sâu" in tokens


def test_split_sentences_basic() -> None:
    text = "First sentence. Second sentence! Third?"
    parts = split_sentences(text)
    assert len(parts) == 3


def test_extract_citations_dedup() -> None:
    text = "See [S1] and [S3] and [S1] again."
    cites = extract_citations(text)
    assert cites == ["S1", "S3"]


# ---------------------------------------------------------------------------
# Token F1 and bigram overlap
# ---------------------------------------------------------------------------


def test_token_f1_perfect_match() -> None:
    tokens = ["a", "b", "c"]
    assert token_f1(tokens, tokens) == pytest.approx(1.0)


def test_token_f1_empty() -> None:
    assert token_f1([], ["a"]) == 0.0
    assert token_f1(["a"], []) == 0.0


def test_token_f1_partial_overlap() -> None:
    pred = ["a", "b", "c"]
    ref = ["b", "c", "d"]
    score = token_f1(pred, ref)
    # overlap = 2, precision = 2/3, recall = 2/3, F1 = 2/3
    assert score == pytest.approx(2 / 3)


def test_bigram_overlap_perfect() -> None:
    tokens = ["a", "b", "c", "d"]
    assert bigram_overlap(tokens, tokens) == pytest.approx(1.0)


def test_bigram_overlap_no_match() -> None:
    pred = ["x", "y", "z"]
    ref = ["a", "b", "c"]
    assert bigram_overlap(pred, ref) == 0.0


def test_bigram_overlap_short_reference() -> None:
    # Single-token reference falls back to token F1 behavior
    assert bigram_overlap(["a"], ["a"]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Relevance
# ---------------------------------------------------------------------------


def test_relevance_empty_answer() -> None:
    assert compute_relevance("What is ML?", "") == 0.0


def test_relevance_perfect_match() -> None:
    q = "What is overfitting in machine learning"
    a = "Overfitting in machine learning is when the model memorizes noise"
    score = compute_relevance(q, a)
    assert 0.5 < score <= 1.0


def test_relevance_unrelated() -> None:
    q = "What is overfitting?"
    a = "The weather is sunny today"
    score = compute_relevance(q, a)
    assert score < 0.3


# ---------------------------------------------------------------------------
# Faithfulness
# ---------------------------------------------------------------------------


def test_faithfulness_empty_answer() -> None:
    score, unsupported = compute_faithfulness("", ["context"])
    assert score == 0.0
    assert unsupported == []


def test_faithfulness_fully_supported() -> None:
    contexts = ["Overfitting happens when a model learns noise in training data."]
    answer = "Overfitting happens when a model learns noise."
    score, unsupported = compute_faithfulness(answer, contexts)
    assert score > 0.5
    assert len(unsupported) == 0


def test_faithfulness_unsupported_claim() -> None:
    contexts = ["Overfitting is a machine learning concept."]
    answer = "Overfitting is bad. The moon is made of cheese."
    score, unsupported = compute_faithfulness(answer, contexts)
    assert score < 1.0
    assert any("moon" in s.lower() for s in unsupported)


def test_faithfulness_citation_gate() -> None:
    contexts = ["Some context about overfitting."]
    answer = "Overfitting is bad [S1]."
    score, _ = compute_faithfulness(
        answer,
        contexts,
        require_citations=True,
        required_citations=["S1", "S2"],
    )
    # Missing S2 should reduce score
    assert score < 1.0


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------


def test_correctness_refusal_success() -> None:
    pair = GoldenPair.from_dict(
        {
            "id": "r1",
            "question": "What is the weather?",
            "type": "ooc",
            "lang": "en",
            "expected_refusal": True,
        },
        0,
    )
    score, cov, cite_ok, ref_ok, _, _ = compute_correctness(
        pair, "Không có đủ dữ liệu để trả lời."
    )
    assert score == 1.0
    assert ref_ok is True


def test_correctness_refusal_failure() -> None:
    pair = GoldenPair.from_dict(
        {
            "id": "r2",
            "question": "What is the weather?",
            "type": "ooc",
            "lang": "en",
            "expected_refusal": True,
        },
        0,
    )
    score, _, _, ref_ok, _, _ = compute_correctness(
        pair, "The weather is sunny today."
    )
    assert score == 0.0
    assert ref_ok is False


def test_correctness_keywords_full_coverage() -> None:
    pair = GoldenPair.from_dict(
        {
            "id": "k1",
            "question": "What is overfitting?",
            "type": "in",
            "lang": "en",
            "gold_keywords": ["overfitting", "noise", "training"],
            "min_keywords": 2,
        },
        0,
    )
    answer = "Overfitting is when the model learns noise from training data."
    score, cov, cite_ok, _, missing, _ = compute_correctness(pair, answer)
    assert score == pytest.approx(1.0)
    assert cov == pytest.approx(1.0)
    assert missing == []


def test_correctness_keywords_partial_coverage() -> None:
    pair = GoldenPair.from_dict(
        {
            "id": "k2",
            "question": "What is overfitting?",
            "type": "in",
            "lang": "en",
            "gold_keywords": ["overfitting", "noise", "training", "generalization"],
            "min_keywords": 3,
        },
        0,
    )
    answer = "Overfitting is bad."
    score, cov, _, _, missing, _ = compute_correctness(pair, answer)
    assert cov < 1.0
    assert len(missing) >= 2
    # Below min_keywords -> score penalized
    assert score < 1.0


def test_correctness_citation_missing() -> None:
    pair = GoldenPair.from_dict(
        {
            "id": "c1",
            "question": "What is ML?",
            "type": "in",
            "lang": "en",
            "gold_keywords": ["ml", "learning"],
            "min_keywords": 1,
            "required_citations": ["S1"],
        },
        0,
    )
    answer = "ML is machine learning."
    score, _, cite_ok, _, _, missing_cites = compute_correctness(pair, answer)
    assert cite_ok is False
    assert "S1" in missing_cites
    assert score < 1.0


# ---------------------------------------------------------------------------
# Pair-level integration
# ---------------------------------------------------------------------------


def test_compute_pair_metrics_in_pair() -> None:
    pair = GoldenPair.from_dict(
        {
            "id": "p1",
            "question": "What is overfitting?",
            "type": "in",
            "lang": "en",
            "gold_keywords": ["overfitting", "noise", "training"],
            "min_keywords": 2,
            "required_citations": ["S1"],
        },
        0,
    )
    answer = "Overfitting is when a model learns noise from training data [S1]."
    contexts = ["Overfitting happens when a model learns noise in training data."]
    result = compute_pair_metrics(pair, answer, contexts)
    assert result.pair_id == "p1"
    assert result.faithfulness > 0.5
    assert result.relevance > 0.2
    assert result.correctness > 0.5
    assert result.passed is True


def test_compute_pair_metrics_ooc_refusal() -> None:
    pair = GoldenPair.from_dict(
        {
            "id": "p2",
            "question": "Weather today?",
            "type": "ooc",
            "lang": "en",
            "expected_refusal": True,
        },
        0,
    )
    answer = "Không có đủ dữ liệu để trả lời câu hỏi này."
    result = compute_pair_metrics(pair, answer, [])
    assert result.passed is True
    assert result.refusal_ok is True
    assert result.correctness == 1.0


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def test_aggregate_metrics_empty() -> None:
    agg = aggregate_metrics([])
    assert agg.n_pairs == 0
    assert agg.mean_faithfulness == 0.0
    assert agg.refusal_accuracy == 1.0


def test_aggregate_metrics_basic() -> None:
    results = [
        MetricResult(
            pair_id="a",
            faithfulness=0.8,
            relevance=0.7,
            correctness=0.9,
            passed=True,
            details={"type": "in", "lang": "en", "expected_refusal": False},
        ),
        MetricResult(
            pair_id="b",
            faithfulness=0.6,
            relevance=0.5,
            correctness=0.4,
            passed=False,
            details={"type": "in", "lang": "vi", "expected_refusal": False},
        ),
    ]
    agg = aggregate_metrics(results)
    assert agg.n_pairs == 2
    assert agg.mean_faithfulness == pytest.approx(0.7)
    assert agg.pass_rate == pytest.approx(0.5)
    assert agg.vietnamese_pass_rate == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Threshold gates
# ---------------------------------------------------------------------------


def test_check_thresholds_all_pass() -> None:
    agg = AggregatedMetrics(
        n_pairs=10,
        mean_faithfulness=0.9,
        mean_relevance=0.8,
        mean_correctness=0.85,
        pass_rate=0.9,
        refusal_accuracy=1.0,
        vietnamese_pass_rate=0.8,
    )
    failures = check_thresholds(agg)
    assert failures == []


def test_check_thresholds_faithfulness_fail() -> None:
    agg = AggregatedMetrics(
        n_pairs=10,
        mean_faithfulness=0.5,
        mean_relevance=0.8,
        mean_correctness=0.85,
        pass_rate=0.9,
        refusal_accuracy=1.0,
        vietnamese_pass_rate=0.8,
    )
    failures = check_thresholds(agg)
    assert any("faithfulness" in f for f in failures)


def test_check_thresholds_empty_run() -> None:
    agg = AggregatedMetrics(
        n_pairs=0,
        mean_faithfulness=0.0,
        mean_relevance=0.0,
        mean_correctness=0.0,
        pass_rate=0.0,
        refusal_accuracy=1.0,
        vietnamese_pass_rate=1.0,
    )
    failures = check_thresholds(agg)
    assert any("no pairs" in f for f in failures)
