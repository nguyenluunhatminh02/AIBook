"""Information retrieval metrics: P@k, R@k, AP, MAP, MRR and nDCG."""
import math
import numpy as np


def precision_at_k(ranked_ids, relevant_ids, k=5):
    top = ranked_ids[:k]
    return sum(x in set(relevant_ids) for x in top) / max(k, 1)


def recall_at_k(ranked_ids, relevant_ids, k=5):
    rel = set(relevant_ids)
    if not rel:
        return 0.0
    return sum(x in rel for x in ranked_ids[:k]) / len(rel)


def average_precision(ranked_ids, relevant_ids, k=None):
    rel = set(relevant_ids)
    if not rel:
        return 0.0
    ranked = ranked_ids if k is None else ranked_ids[:k]
    hits, total = 0, 0.0
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in rel:
            hits += 1
            total += hits / rank
    denom = min(len(rel), len(ranked)) if k is not None else len(rel)
    return total / max(denom, 1)


def mean_average_precision(rankings, qrels, k=None):
    vals = [average_precision(rankings[q], qrels[q], k=k) for q in qrels]
    return float(np.mean(vals)) if vals else 0.0


def reciprocal_rank(ranked_ids, relevant_ids):
    rel = set(relevant_ids)
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids, relevance, k=5):
    gains = [float(relevance.get(doc_id, 0)) for doc_id in ranked_ids[:k]]
    dcg = sum((2 ** gain - 1) / math.log2(i + 2) for i, gain in enumerate(gains))
    ideal = sorted((float(v) for v in relevance.values()), reverse=True)[:k]
    idcg = sum((2 ** gain - 1) / math.log2(i + 2) for i, gain in enumerate(ideal))
    return dcg / idcg if idcg else 0.0
