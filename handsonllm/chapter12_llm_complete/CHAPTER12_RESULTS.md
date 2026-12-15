# Chapter 12 — Validation Results

## Offline tests

- `scripts/10_run_all_offline.py`: **passed** (7 offline lesson scripts).
- `scripts/11_build_visualizations.py`: **passed** (4 PNG charts created).
- Python compilation: all 13 Python files (including the shared helper) compile.
- Jupyter notebooks: 8/8 executed successfully with no cell errors.
- ZIP integrity: passed (`unzip -t`).

## Key offline outputs

- LoRA parameter count for a 4096×4096 projection: rank 4 adds 32,768 trainable parameters (0.195% of the full matrix); rank 64 adds 524,288 (3.125%).
- Raw weight storage for a 1.1B-parameter model: FP32 4.4 GB; FP16/BF16 2.2 GB; INT8 1.1 GB; 4-bit 0.55 GB (decimal units, weights only).
- Synthetic reward-model pairwise loss decreased from about 0.663 to 0.032 over 400 steps.
- Synthetic DPO loss decreased from about 0.693 to 0.338 over 300 steps.

## Model-backed limitations

The environment used to build this package did not include `transformers`, `datasets`, `trl`, `peft`, or `bitsandbytes`, and no model weights were downloaded. Therefore:

- `scripts/08_optional_qlora_sft.py` is syntax-checked only; no TinyLlama/UltraChat fine-tuning was performed.
- `scripts/09_optional_dpo.py` is syntax-checked only; no real DPO training was performed.
- `scripts/12_optional_merge_adapter.py` is syntax-checked only; no adapter merge was performed.
- Offline reward/DPO demos use synthetic numeric features and synthetic log probabilities. They are objective demonstrations, not reward-model training or DPO fine-tuning of a language model.

## Reproduction

From the package root:

```bash
python scripts/10_run_all_offline.py
python scripts/11_build_visualizations.py
```
