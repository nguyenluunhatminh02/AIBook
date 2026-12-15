#!/usr/bin/env python3
"""Inspect token IDs, embeddings, Transformer blocks, hidden states, and LM logits."""
from pathlib import Path
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tiny_transformer import CharTokenizer, make_demo_model

CORPUS = "A transformer reads tokens and predicts the next token. Attention mixes context."

def main():
    tokenizer = CharTokenizer(CORPUS)
    prompt = "A transformer"
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    model = make_demo_model(tokenizer.vocab_size)
    with torch.no_grad():
        embedded = model.token_embeddings(ids)
        output = model(ids)
        next_logits = output.logits[:, -1, :]
        probs = torch.softmax(next_logits, dim=-1)
        values, indices = torch.topk(probs, k=min(5, probs.shape[-1]), dim=-1)
    print("Prompt:", repr(prompt))
    print("Token IDs:", ids.tolist())
    print("Input IDs shape [batch, sequence]:", tuple(ids.shape))
    print("Token embeddings shape [batch, sequence, d_model]:", tuple(embedded.shape))
    print("Hidden states shape:", tuple(output.hidden_states.shape))
    print("LM head logits shape [batch, sequence, vocab]:", tuple(output.logits.shape))
    print("Top next-token candidates (randomly initialized model; illustration only):")
    for token_id, probability in zip(indices[0].tolist(), values[0].tolist()):
        print(f"  {tokenizer.decode([token_id])!r}: {probability:.4f}")
    print("\nA randomly initialized network does not generate meaningful language.")
    print("Use scripts/01_autoregressive_generation.py --phi3 for pretrained Phi-3 inference.")

if __name__ == "__main__":
    main()
