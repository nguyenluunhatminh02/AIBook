#!/usr/bin/env python3
"""Verify autoregressive KV-cache equivalence and benchmark tiny-model decoding."""
from pathlib import Path
import sys
import time
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tiny_transformer import CharTokenizer, make_demo_model


def main():
    torch.manual_seed(42)
    corpus = "A small transformer processes tokens with attention and predicts the next token."
    tok = CharTokenizer(corpus)
    ids = torch.tensor([tok.encode("A small transformer")], dtype=torch.long)
    model = make_demo_model(tok.vocab_size)
    model.eval()
    with torch.no_grad():
        full = model(ids).logits
        cache = None
        incremental_logits = []
        for pos in range(ids.shape[1]):
            out = model(ids[:, pos:pos+1], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            incremental_logits.append(out.logits)
        incremental = torch.cat(incremental_logits, dim=1)
        max_diff = (full - incremental).abs().max().item()
        print("Full-sequence logits:", tuple(full.shape))
        print("Incremental logits:", tuple(incremental.shape))
        print(f"Max absolute difference (full vs cached): {max_diff:.8f}")
        assert max_diff < 3e-5, "KV cache output should match full causal forward pass"

        # A small CPU benchmark; timings are informational and may favor either path
        # depending on hardware, sequence length, and Python/PyTorch overhead.
        prompt = ids
        new_tokens = 24
        t0 = time.perf_counter()
        _ = model.generate(prompt, max_new_tokens=new_tokens, use_cache=False)
        no_cache = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = model.generate(prompt, max_new_tokens=new_tokens, use_cache=True)
        with_cache = time.perf_counter() - t0
        print(f"No-cache elapsed: {no_cache:.4f}s")
        print(f"Cached elapsed:   {with_cache:.4f}s")
        print("Timing is hardware-dependent; parity is the correctness check.")

if __name__ == "__main__":
    main()
