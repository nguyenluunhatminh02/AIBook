"""Small, educational decoder-only Transformer used for offline Chapter 3 labs.

This is an original teaching implementation, not a pretrained language model.
It is intentionally tiny and is designed to expose tensor shapes, causal
attention, autoregressive decoding, and KV-cache mechanics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
from torch import nn
import torch.nn.functional as F


class CharTokenizer:
    """Character tokenizer for deterministic, dependency-light experiments."""
    def __init__(self, text: str):
        chars = sorted(set(text))
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.stoi = {ch: i for i, ch in self.itos.items()}
        self.unk_id = len(self.stoi)
        self.vocab_size = self.unk_id + 1

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.itos.get(int(i), "�") for i in ids)


@dataclass
class TransformerOutput:
    logits: torch.Tensor
    hidden_states: torch.Tensor
    past_key_values: Optional[tuple] = None


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, past_key_value=None, use_cache: bool = False):
        batch, query_len, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        def split_heads(t):
            return t.view(batch, -1, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        past_len = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            past_len = past_k.shape[-2]
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)

        key_len = k.shape[-2]
        # A query at absolute position (past_len + i) may attend to keys <= that position.
        q_positions = past_len + torch.arange(query_len, device=x.device)
        k_positions = torch.arange(key_len, device=x.device)
        causal_mask = k_positions.unsqueeze(0) <= q_positions.unsqueeze(1)
        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        scores = scores.masked_fill(~causal_mask.view(1, 1, query_len, key_len), torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1)
        weights = F.dropout(weights, p=self.dropout, training=self.training)
        attended = weights @ v
        attended = attended.transpose(1, 2).contiguous().view(batch, query_len, self.d_model)
        output = self.out_proj(attended)
        present = (k, v) if use_cache else None
        return output, weights, present


class FeedForward(nn.Module):
    def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, expansion * d_model),
            nn.GELU(),
            nn.Linear(expansion * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm block with residual attention and feedforward paths."""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, dropout=dropout)

    def forward(self, x, past_key_value=None, use_cache: bool = False):
        attn_out, attn_weights, present = self.attn(
            self.ln1(x), past_key_value=past_key_value, use_cache=use_cache
        )
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, attn_weights, present


class TinyCausalLM(nn.Module):
    """A tiny causal LM exposing a Hugging Face-like logits/cache interface."""
    def __init__(self, vocab_size: int, d_model: int = 48, n_heads: int = 4,
                 n_layers: int = 2, max_seq_len: int = 256, dropout: float = 0.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        self.position_embeddings = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embeddings.weight
        # Small initialization keeps the untrained demo logits from saturating.
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, past_key_values=None,
                use_cache: bool = False) -> TransformerOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        batch, seq_len = input_ids.shape
        past_key_values = past_key_values or [None] * len(self.blocks)
        past_len = 0 if past_key_values[0] is None else past_key_values[0][0].shape[-2]
        if past_len + seq_len > self.max_seq_len:
            raise ValueError(f"sequence length exceeds max_seq_len={self.max_seq_len}")
        pos = torch.arange(past_len, past_len + seq_len, device=input_ids.device)
        x = self.token_embeddings(input_ids) + self.position_embeddings(pos).unsqueeze(0)
        new_cache, last_weights = [], None
        for block, past in zip(self.blocks, past_key_values):
            x, last_weights, present = block(x, past_key_value=past, use_cache=use_cache)
            if use_cache:
                new_cache.append(present)
        hidden = self.final_norm(x)
        logits = self.lm_head(hidden)
        return TransformerOutput(logits, hidden, tuple(new_cache) if use_cache else None)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 20,
                 use_cache: bool = True, temperature: float = 0.0) -> torch.Tensor:
        self.eval()
        generated = input_ids
        past = None
        for _ in range(max_new_tokens):
            if use_cache and past is not None:
                model_input = generated[:, -1:]
            else:
                model_input = generated
            out = self(model_input, past_key_values=past, use_cache=use_cache)
            past = out.past_key_values if use_cache else None
            logits = out.logits[:, -1, :]
            if temperature <= 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_id], dim=1)
            if generated.shape[1] >= self.max_seq_len:
                break
        return generated


def make_demo_model(vocab_size: int, seed: int = 42) -> TinyCausalLM:
    torch.manual_seed(seed)
    model = TinyCausalLM(vocab_size=vocab_size, d_model=48, n_heads=4,
                         n_layers=2, max_seq_len=256, dropout=0.0)
    return model.eval()
