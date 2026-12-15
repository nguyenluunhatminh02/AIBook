# Chapter 7 — Advanced Text Generation Techniques and Tools

A practical code companion for Chapter 7 of *Hands-On Large Language Models* (Jay Alammar & Maarten Grootendorst).

## What's included

- 6 runnable offline Python labs + 1 optional GGUF inference script
- 6 Jupyter notebooks and executed notebook copies
- Model quantization intuition and GGUF loading pathway
- PromptTemplate, single chain, sequential chains
- Conversation Buffer, Windowed Buffer, Summary Memory
- Tools and a ReAct-style local agent trace
- Integrated assistant composition demo
- Exercises, outputs, scope and compatibility notes

**Important distinction:** offline labs use `MockLLM` and explicit local routing so the code can run without downloading a model. They demonstrate software orchestration, not real LLM language quality or autonomous planning. The quantization plot uses a simple symmetric educational quantizer; it is not the GGUF quantization algorithm.

## Linux setup

```bash
unzip chapter7_llm_complete.zip
cd chapter7_llm_complete
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all_offline.py
jupyter lab notebooks
```

## Optional: run a real GGUF model

You must supply your own compatible `.gguf` file. Model weights are not included in this ZIP.

```bash
pip install -r requirements-llm.txt
python scripts/07_optional_gguf_inference.py \
  --model /path/to/your-model.gguf \
  --n-ctx 2048 \
  --n-gpu-layers 0
```

Set `--n-gpu-layers` only after confirming your hardware/build supports GPU offload. Start with `0` for CPU inference. Larger context windows and model files require more RAM/VRAM.

## Notebooks

1. `notebooks/01_model_io_quantization_gguf.ipynb`
2. `notebooks/02_prompt_templates_and_chains.ipynb`
3. `notebooks/03_conversation_memory.ipynb`
4. `notebooks/04_agents_and_react.ipynb`
5. `notebooks/05_integrated_llm_system.ipynb`
6. `notebooks/06_chapter7_review_exercises.ipynb`

Executed copies are in `notebooks/executed/`.

## Dependencies

- Core/offline: Python 3.10+, NumPy, Matplotlib, Jupyter, nbformat.
- Optional inference: `llama-cpp-python` (install a build appropriate for CPU/CUDA/Metal).
- LangChain: see `docs/LANGCHAIN_COMPATIBILITY.md`; the book's APIs are version-sensitive. The core package deliberately does not require LangChain.

## Tests and limitations

`CHAPTER7_RESULTS.md` records actual offline checks. No LLM model is bundled, no API key is required for offline labs, and no web/search tool is invoked by the sample ReAct agent. The GGUF inference path is optional and requires a model file and compatible runtime.
