# Chapter 3 — Looking Inside Large Language Models

**Book:** *Hands-On Large Language Models* — Jay Alammar & Maarten Grootendorst (O'Reilly, 2024)

This package provides offline, runnable labs for the main Chapter 3 ideas, plus an optional real-model script using the Phi-3 model used in the book.

## What is included

| Lesson | Topic | Main files |
|---|---|---|
| 3.1 | Autoregressive generation | `notebooks/01_autoregressive_generation.ipynb`, `scripts/01_autoregressive_generation.py` |
| 3.2 | Tokenizer → Transformer blocks → LM head | `notebooks/02_forward_pass_and_lm_head.ipynb`, `scripts/02_forward_pass_and_lm_head.py` |
| 3.3 | Sampling and decoding | `notebooks/03_decoding_strategies.ipynb`, `scripts/03_decoding_strategies.py` |
| 3.4 | Q/K/V, causal self-attention, multi-head attention | `notebooks/04_attention_mechanics.ipynb`, `scripts/04_attention_mechanics.py` |
| 3.5 | Parallel token processing, context length, KV cache | `notebooks/05_context_and_kv_cache.ipynb`, `scripts/05_kv_cache_demo.py` |
| 3.6 | Local attention, MQA/GQA, FlashAttention, Transformer block, RoPE | `notebooks/06_attention_architecture_improvements.ipynb`, `scripts/06_attention_architecture_improvements.py` |
| 3.7 | Review and exercises | `notebooks/07_chapter3_review_exercises.ipynb`, `scripts/07_chapter3_review.py` |

Also included: reusable PyTorch modules under `src/`, plots under `outputs/`, `EXERCISES.md`, `docs/CHAPTER3_SCOPE.md`, and validation notes in `CHAPTER3_RESULTS.md`.

## Quick start on Linux

```bash
unzip chapter3_llm_complete.zip
cd chapter3_llm_complete

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# Run all offline demonstrations
python scripts/run_all_offline.py

# Open the notebooks
jupyter lab notebooks
```

The offline labs use a tiny, randomly initialized PyTorch decoder-only Transformer so you can inspect tensor shapes, causal attention, decoding, and KV-cache mechanics without downloading multi-gigabyte weights.

> **Important:** the tiny model is not trained. Its generated token preferences are not meaningful language. The offline implementation is for understanding the computation graph and verifying mechanics, not for evaluating an LLM's quality.

## Run the pretrained Phi-3 example from the book

The book's Chapter 3 code example loads `microsoft/Phi-3-mini-4k-instruct` with Hugging Face Transformers. The package includes an equivalent standalone workflow:

```bash
pip install -r requirements-llm.txt
python scripts/generate_phi3.py --max-new-tokens 50
```

You may change the prompt:

```bash
python scripts/generate_phi3.py \
  --prompt "Explain how self-attention uses queries, keys, and values." \
  --max-new-tokens 80
```

This command downloads tokenizer/model files on first use and needs enough RAM/VRAM for the checkpoint. It is optional; it is not run by `scripts/run_all_offline.py`. The book describes a Colab T4 with 16 GB VRAM as its suggested environment for its generative-model examples. A smaller GPU may require offloading, quantization, or a hosted notebook runtime.

## Project structure

```text
chapter3_llm_complete/
├── README.md
├── requirements.txt
├── requirements-llm.txt
├── CHAPTER3_RESULTS.md
├── EXERCISES.md
├── MANIFEST.md
├── interactive_chapter3_overview.html
├── docs/CHAPTER3_SCOPE.md
├── src/
│   ├── __init__.py
│   ├── tiny_transformer.py
│   ├── decoding.py
│   ├── attention_variants.py
│   └── phi3_helpers.py
├── scripts/
│   ├── 01_autoregressive_generation.py
│   ├── 02_forward_pass_and_lm_head.py
│   ├── 03_decoding_strategies.py
│   ├── 04_attention_mechanics.py
│   ├── 05_kv_cache_demo.py
│   ├── 06_attention_architecture_improvements.py
│   ├── 07_chapter3_review.py
│   ├── generate_phi3.py
│   ├── check_environment.py
│   └── run_all_offline.py
├── notebooks/
│   ├── 01_...ipynb
│   ├── ...
│   └── executed/
└── outputs/
```

## Notes on fidelity and scope

- The supplied PDF's Chapter 3 covers autoregressive generation, the forward pass, decoding, context length, KV cache, Transformer blocks, feedforward layers, self-attention, Q/K/V, multi-head attention, local/sparse attention, MQA/GQA, FlashAttention, Transformer-block refinements, and RoPE.
- The official companion repository provides one Chapter 3 notebook: [Chapter 3 — Looking Inside LLMs.ipynb](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models/blob/main/chapter03/Chapter%203%20-%20Looking%20Inside%20LLMs.ipynb).
- This package is a supplementary set of original teaching implementations; it is not a verbatim copy of the book's source notebook. See `docs/CHAPTER3_SCOPE.md` for a section-by-section map.
- The FlashAttention lab checks PyTorch's scaled dot-product attention interface. It does not guarantee that a specific optimized FlashAttention kernel is selected on every device.

## Troubleshooting

- **`ModuleNotFoundError: torch`** — activate `.venv` and install `requirements.txt`.
- **`ModuleNotFoundError: transformers`** — install `requirements-llm.txt` only for the Phi-3 lab.
- **Out of memory when loading Phi-3** — skip the optional real-model command and use the offline notebooks, or use a suitable hosted GPU environment.
- **Notebook cannot import `src`** — launch Jupyter from the package root (`jupyter lab notebooks`).

## Attribution

Book concepts and section organization are based on Jay Alammar and Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024. The offline teaching implementation in `src/` and `scripts/` was written for this package. The official companion repository is linked above.
