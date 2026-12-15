# Hands-On Large Language Models — Chapter 6 Complete Code

## Prompt Engineering

This project accompanies Chapter 6 of *Hands-On Large Language Models* (Jay Alammar and Maarten Grootendorst). The chapter topics are listed in `docs/CHAPTER6_SCOPE.md`.

## Package contents

- 7 Jupyter notebooks (lessons 6.1–6.7)
- 10 Python scripts (01–08 plus `check_environment.py` and `common.py`), including optional Phi-3 inference
- Offline prompt examples and generated outputs
- Exercises, scope notes, and validation report

## Linux setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all_offline.py
jupyter lab notebooks
```

## Optional real model inference (Phi-3)

The book uses `microsoft/Phi-3-mini-4k-instruct`. This requires downloading model weights and suitable RAM/VRAM.

```bash
pip install -r requirements-llm.txt
python scripts/08_phi3_generation.py --max-new-tokens 120 --temperature 0.7 --top-p 0.9 --top-k 50
```

The package does **not** download the model in offline mode. Model loading/inference has not been runtime-verified in the package-building environment.

## Important distinction: offline demos vs. LLM output

The offline labs demonstrate prompt construction, decoding mathematics, chaining, candidate voting, and output validation. Some intermediate outputs are deterministic teaching fixtures, **not LLM generations**. For real generations, run the optional Phi-3 integration.

`temperature`, `top_k`, and `top_p` are sampling controls. To use sampling in Transformers generation, `do_sample=True` is required.

## Files

```text
chapter6_llm_complete/
├── data/
├── docs/
├── notebooks/
├── outputs/
├── scripts/
├── CHAPTER6_RESULTS.md
├── MANIFEST.md
├── PRACTICE_EXERCISES.md
├── interactive_chapter6_overview.html
├── requirements.txt
├── requirements-llm.txt
└── run_all_offline.py
```
