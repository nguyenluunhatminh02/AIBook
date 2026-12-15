# Chapter 3 — Validation Results

## Environment used for offline checks

- Python 3.11
- PyTorch available (CPU execution)
- NumPy and Matplotlib available
- `transformers` and `accelerate` were not installed in the validation environment

## Verified

- All Python files compile with `compileall`.
- Offline scripts 01–07 execute successfully via `scripts/run_all_offline.py`.
- All 7 source notebooks were executed after the final code changes; 0 cell errors.
- The decoding distribution chart is generated.
- The causal attention and attention-weight chart is generated.
- The full-attention vs. local-attention mask chart is generated.
- KV-cache incremental logits match full-sequence causal logits to floating-point tolerance. In the final offline run, the max absolute difference was approximately `1.8e-7` in the cache demonstration.
- The simple RoPE implementation preserves vector norms within floating-point tolerance (max norm difference approximately `2.4e-7`).
- MHA/MQA/GQA head-layout checks pass.
- The offline self-check script prints `All Chapter 3 offline checks passed.`

## Not verified in this environment

- The optional Phi-3 download/generation was not run because `transformers` and `accelerate` were not installed and loading the checkpoint is compute-intensive.
- The tiny Transformer has random weights and is not trained. No natural-language generation quality is claimed for it.
- The KV-cache elapsed-time comparison is a small CPU microbenchmark and is not a general performance claim.
- PyTorch SDPA availability does not prove that a FlashAttention kernel was selected by the runtime/device.
