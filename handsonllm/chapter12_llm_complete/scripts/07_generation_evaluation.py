"""Small text-generation evaluation utilities: exact match, ROUGE-L, and rubric checklist."""
from __future__ import annotations
import re
from common import OUTPUT_DIR, write_json

def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

def lcs_len(a: list[str], b: list[str]) -> int:
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, start=1):
            old = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j-1])
            prev = old
    return dp[-1]

def rouge_l(pred: str, ref: str) -> dict:
    a, b = tokens(pred), tokens(ref)
    if not a or not b:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    lcs = lcs_len(a, b)
    p, r = lcs / len(a), lcs / len(b)
    return {"precision": p, "recall": r, "f1": 2*p*r/(p+r) if p+r else 0.0}

examples = [
    {"prediction": "A vector database stores embeddings and supports similarity search.", "reference": "A vector database stores vector embeddings and retrieves similar items."},
    {"prediction": "Fine tuning adapts a pretrained model to a target dataset.", "reference": "Fine-tuning adapts a pretrained model for a target task or dataset."}
]
results = []
for ex in examples:
    m = rouge_l(ex["prediction"], ex["reference"])
    results.append({**ex, "exact_match": ex["prediction"].strip() == ex["reference"].strip(), "rouge_l": m})
    print(m)
rubric = ["Follows the instruction", "Factually correct", "Relevant and complete", "Clear and well structured", "Safe and policy compliant"]
write_json(OUTPUT_DIR / "generation_evaluation_examples.json", {"examples": results, "human_evaluation_rubric": rubric, "caveat": "ROUGE-L is a lexical overlap metric, not a complete measure of answer quality."})
