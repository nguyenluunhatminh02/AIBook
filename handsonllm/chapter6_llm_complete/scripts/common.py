"""Shared offline utilities for Chapter 6 prompt-engineering labs.

The offline components are pedagogical simulations, not language models.
Use the optional Phi-3 script for actual pretrained-model generation.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence
import numpy as np

def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable temperature-scaled softmax."""
    logits = np.asarray(logits, dtype=float)
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if temperature == 0:
        out = np.zeros_like(logits, dtype=float)
        out[np.argmax(logits)] = 1.0
        return out
    z = logits / temperature
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()

def top_k_filter(probs: np.ndarray, k: int) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    if k <= 0:
        raise ValueError("k must be positive")
    if k >= probs.size:
        return probs / probs.sum()
    idx = np.argpartition(probs, -k)[-k:]
    out = np.zeros_like(probs)
    out[idx] = probs[idx]
    return out / out.sum()

def top_p_filter(probs: np.ndarray, p: float) -> np.ndarray:
    """Nucleus sampling: retain smallest sorted prefix whose mass >= p."""
    probs = np.asarray(probs, dtype=float)
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    order = np.argsort(probs)[::-1]
    sorted_probs = probs[order]
    cumulative = np.cumsum(sorted_probs)
    keep_sorted = cumulative - sorted_probs < p
    keep_sorted[0] = True
    keep = order[keep_sorted]
    out = np.zeros_like(probs)
    out[keep] = probs[keep]
    return out / out.sum()

def sample_token(tokens: Sequence[str], probs: np.ndarray, rng: Optional[np.random.Generator]=None) -> str:
    rng = rng or np.random.default_rng()
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum()
    return str(rng.choice(list(tokens), p=probs))

@dataclass
class PromptSpec:
    persona: str = ""
    instruction: str = ""
    context: str = ""
    output_format: str = ""
    audience: str = ""
    tone: str = ""
    data: str = ""
    def render(self) -> str:
        parts = [self.persona, self.instruction, self.context,
                 self.output_format, self.audience, self.tone, self.data]
        return "\n\n".join(p.strip() for p in parts if p and p.strip())

def build_few_shot_prompt(examples: Sequence[tuple[str,str]], query: str, instruction: str) -> str:
    blocks = [instruction.strip()]
    for text, label in examples:
        blocks.append(f"Input: {text}\nOutput: {label}")
    blocks.append(f"Input: {query}\nOutput:")
    return "\n\n".join(blocks)

def majority_vote(answers: Sequence[str]) -> tuple[str, float]:
    if not answers:
        raise ValueError("answers cannot be empty")
    counts = {}
    for ans in answers:
        key = str(ans).strip()
        counts[key] = counts.get(key, 0) + 1
    # stable tie-break: first answer among tied winners
    max_count = max(counts.values())
    winner = next(str(a).strip() for a in answers if counts[str(a).strip()] == max_count)
    return winner, max_count / len(answers)

def validate_review_payload(payload: object) -> tuple[bool, list[str]]:
    errors=[]
    if not isinstance(payload, dict):
        return False, ["Root value must be a JSON object."]
    required={"sentiment", "confidence", "reason"}
    missing=required-set(payload)
    extra=set(payload)-required
    if missing: errors.append(f"Missing keys: {sorted(missing)}")
    if extra: errors.append(f"Unexpected keys: {sorted(extra)}")
    if "sentiment" in payload and payload["sentiment"] not in {"positive","negative","neutral"}:
        errors.append("sentiment must be positive, negative, or neutral")
    if "confidence" in payload:
        val=payload["confidence"]
        if not isinstance(val,(int,float)) or isinstance(val,bool) or not 0 <= val <= 1:
            errors.append("confidence must be a number between 0 and 1")
    if "reason" in payload and not isinstance(payload["reason"],str):
        errors.append("reason must be a string")
    return not errors, errors
