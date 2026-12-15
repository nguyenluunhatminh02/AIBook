"""Grounded RAG and advanced retrieval orchestration demos."""
from __future__ import annotations
from .retrieval import reciprocal_rank_fusion


def build_context(results: list[dict], max_chars: int = 1800) -> str:
    parts, used = [], 0
    for rank, doc in enumerate(results, start=1):
        block = f"[Source {doc['id']}] {doc['title']}\n{doc['text']}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def rag_prompt(question: str, context: str) -> str:
    return (
        "Answer the question using only the evidence in the context. "
        "If the context does not contain the answer, say that the available sources are insufficient. "
        "Cite supporting source IDs in square brackets.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def extractive_answer(question: str, results: list[dict], max_sources: int = 3) -> dict:
    """No-LLM baseline: returns evidence excerpts and source IDs, not generated natural-language reasoning."""
    selected = results[:max_sources]
    context = build_context(selected)
    return {
        "mode": "extractive_evidence_only",
        "question": question,
        "answer": "Offline mode does not call a language model. Review the retrieved evidence below and compose an answer grounded in these sources.",
        "sources": [{"id": d["id"], "title": d["title"], "text": d["text"]} for d in selected],
        "prompt_for_llm": rag_prompt(question, context),
    }


def rewrite_query(query: str) -> str:
    """Simple deterministic rewrite demo; real systems typically use an LLM or learned query model."""
    import re
    q = re.sub(r"\b(could you please explain|could you explain|can you tell me|please explain|i would like to know|please tell me)\b", " ", query, flags=re.I)
    q = re.sub(r"\s+", " ", q).strip(" ?.,")
    return q


def make_multi_queries(query: str) -> list[str]:
    base = rewrite_query(query)
    return [base, f"definition and explanation of {base}", f"practical details and examples for {base}"]


def multi_query_retrieve(query: str, bm25, dense, top_k=5) -> list[dict]:
    result_lists = []
    for q in make_multi_queries(query):
        result_lists.append(bm25.search(q, top_k=top_k))
        result_lists.append(dense.search(q, top_k=top_k))
    return reciprocal_rank_fusion(result_lists, top_n=top_k)


def route_query(query: str, collections: dict[str, list[dict]]) -> str:
    """Transparent keyword router for an offline demo, not an LLM agent."""
    q = query.lower()
    # More specific routes must be checked before broad categories such as "rag".
    rules = {
        "advanced_rag": ["multi-hop", "multi query", "multi-query", "query routing", "query rewrite", "agentic"],
        "chunking": ["chunk", "overlap", "long document"],
        "evaluation": ["map", "precision", "recall", "metric", "evaluate"],
        "reranking": ["rerank", "cross-encoder", "ranking"],
        "retrieval": ["embedding", "vector", "bm25", "semantic", "dense", "hybrid", "nearest"],
        "rag": ["rag", "citation", "grounded", "hallucination", "answer from"],
    }
    for category, terms in rules.items():
        if any(term in q for term in terms) and category in collections:
            return category
    return "all"


def multi_hop_retrieve(question: str, bm25, dense, top_k=3) -> list[dict]:
    """Small staged retrieval demonstration; the second hop is derived deterministically."""
    first = reciprocal_rank_fusion([bm25.search(question, top_k=top_k), dense.search(question, top_k=top_k)], top_n=top_k)
    intermediate_terms = " ".join(d["title"] for d in first[:2])
    second_query = f"{question} {intermediate_terms}"
    second = reciprocal_rank_fusion([bm25.search(second_query, top_k=top_k), dense.search(second_query, top_k=top_k)], top_n=top_k)
    return reciprocal_rank_fusion([first, second], top_n=top_k)


def citation_precision(predicted_source_ids, supporting_source_ids):
    pred, support = set(predicted_source_ids), set(supporting_source_ids)
    return len(pred & support) / len(pred) if pred else 0.0


def citation_recall(predicted_source_ids, supporting_source_ids):
    pred, support = set(predicted_source_ids), set(supporting_source_ids)
    return len(pred & support) / len(support) if support else 0.0
