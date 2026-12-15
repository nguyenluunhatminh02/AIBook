#!/usr/bin/env python3
"""Chapter 3 offline self-checks for core Transformer mechanics."""
from pathlib import Path
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tiny_transformer import CharTokenizer, make_demo_model
from src.decoding import greedy, top_k_filter, top_p_filter
from src.attention_variants import causal_mask, attention_layout, apply_rope


def run_checks():
    torch.manual_seed(42)
    text = "Transformer language models predict the next token."
    tok = CharTokenizer(text)
    ids = torch.tensor([tok.encode("Transformer")])
    model = make_demo_model(tok.vocab_size)
    out = model(ids)
    assert out.logits.shape == (1, ids.shape[1], tok.vocab_size)
    assert greedy(out.logits[:, -1]).shape == (1,)
    assert top_k_filter(torch.tensor([1., 2., 3., 4.]), 2).isfinite().sum().item() == 2
    assert torch.isfinite(top_p_filter(torch.tensor([1., 2., 3., 4.]), 0.8)).any()
    mask = causal_mask(5)
    assert not mask[0, 1] and mask[1, 0]
    assert attention_layout(8, 2)["queries_per_kv_head"] == 4
    z = torch.randn(1, 5, 8)
    assert torch.allclose(z.norm(dim=-1), apply_rope(z).norm(dim=-1), atol=1e-5)
    # KV-cache parity
    with torch.no_grad():
        full = model(ids).logits
        cache, pieces = None, []
        for i in range(ids.shape[1]):
            result = model(ids[:, i:i+1], past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            pieces.append(result.logits)
        inc = torch.cat(pieces, dim=1)
        max_diff = (full - inc).abs().max().item()
    assert max_diff < 3e-5
    print("All Chapter 3 offline checks passed.")
    print("KV-cache parity max error:", f"{max_diff:.8f}")

if __name__ == "__main__":
    run_checks()
