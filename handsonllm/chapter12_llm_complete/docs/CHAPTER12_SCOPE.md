# Chapter 12 — Scope

The supplied PDF names this chapter **Fine-Tuning Generation Models**. Its central organization is:

1. The three LLM training steps: pretraining, supervised fine-tuning, and preference tuning.
2. SFT, full fine-tuning, and parameter-efficient fine-tuning (PEFT), including adapters and LoRA.
3. Quantization and QLoRA; instruction-data templating; TinyLlama QLoRA training configuration, training, and merging adapter weights.
4. Evaluating generative models: word-level metrics, public benchmarks, and human evaluation.
5. Preference tuning / alignment / RLHF; reward-model inputs/outputs and pairwise training; PPO as a reward-model-based route.
6. DPO as a no-separate-reward-model alternative; chosen/rejected preference templating; quantized model loading, training configuration, and weight merging.

See `../CHAPTER12_THEORY.md` for equations used by the teaching labs. See `MODEL_BACKED_GUIDE.md` for the optional runnable model training paths.
