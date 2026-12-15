# Chapter 3 scope and source mapping

Source: *Hands-On Large Language Models* by Jay Alammar and Maarten Grootendorst (O'Reilly, 2024), Chapter 3, “Looking Inside Large Language Models”. The chapter begins on printed page 117 and ends before Chapter 4 on printed page 160 in the supplied PDF.

| Book section / topic | Package material |
|---|---|
| An Overview of Transformer Models | README, Notebook 01 |
| Inputs and outputs; autoregressive token-by-token generation | Notebook 01, `scripts/01_autoregressive_generation.py` |
| Components of the forward pass: tokenizer, Transformer blocks, LM head | Notebook 02, `scripts/02_forward_pass_and_lm_head.py` |
| Choosing a token: sampling / decoding | Notebook 03, `scripts/03_decoding_strategies.py` |
| Parallel token processing and context size | Notebook 05 |
| Speeding up generation with KV cache | Notebook 05, `scripts/05_kv_cache_demo.py` |
| Inside the Transformer block: feedforward network and attention | Notebooks 02 and 04 |
| Attention: relevance scoring and combining information; Q/K/V and heads | Notebook 04, `scripts/04_attention_mechanics.py` |
| Recent improvements: local/sparse attention | Notebook 06 |
| Multi-query and grouped-query attention | Notebook 06 |
| FlashAttention | Notebook 06 (discussion and PyTorch SDPA availability check) |
| Transformer block tweaks: residual paths, normalization, activation | README and Notebook 06 |
| Positional embeddings (RoPE) | Notebook 06, `src/attention_variants.py` |
| Other architectural experiments | Documented as survey/context in README; not implemented as full alternative models because this is a short overview section in the book |

## Code fidelity notes

- The book's practical model example uses `microsoft/Phi-3-mini-4k-instruct` through Hugging Face Transformers. `scripts/generate_phi3.py` reproduces this model-loading and text-generation workflow in a clean standalone form.
- A full Phi-3 checkpoint is large and is not downloaded by default. The offline notebooks use a tiny, randomly initialized decoder-only Transformer built specifically for teaching tensor shapes, causal attention, and cache equivalence. It is **not trained** and should not be expected to generate meaningful text.
- The Q/K/V, causal-mask, MHA/MQA/GQA, sliding-window, and RoPE demonstrations are small educational implementations written for this package. They are not copied verbatim from the book's source code.
- FlashAttention is an IO-aware optimized implementation. The package checks PyTorch's `scaled_dot_product_attention` availability but does not claim that a specific FlashAttention kernel was selected on every device.
