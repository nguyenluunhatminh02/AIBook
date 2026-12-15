# Hands-On Large Language Models — Chapter 12 Code Package

**Chapter 12: Fine-Tuning Generation Models**

This package contains self-contained learning labs aligned to the Chapter 12 topics in *Hands-On Large Language Models*. The implementation is newly authored for learning; it is not a copy of the book's source code.

## Package structure

```text
chapter12_llm_complete/
├── notebooks/                  # 8 source notebooks
│   └── executed/               # executed copies
├── scripts/                    # offline demos + optional GPU training
├── data/                       # tiny synthetic SFT/preference examples
├── outputs/                    # metrics, JSON and plots
├── docs/                       # source alignment and model setup notes
├── CHAPTER12_RESULTS.md        # validation results
├── CHAPTER12_THEORY.md         # key equations
├── EXERCISES.md                # end-of-chapter exercises
├── MANIFEST.md                 # package file manifest
├── README.md
├── interactive_chapter12_overview.html  # interactive chapter overview
├── requirements.txt
└── requirements-models.txt     # optional GPU stack
```

## Lessons

| Lesson | Topic | Notebook |
|---|---|---|
| 12.1 | The three training stages | `notebooks/01_three_training_stages.ipynb` |
| 12.2 | SFT data formatting and loss masking | `notebooks/02_sft_data_and_loss_masking.ipynb` |
| 12.3 | Full fine-tuning vs PEFT / LoRA | `notebooks/03_full_finetuning_vs_peft.ipynb` |
| 12.4 | Quantization and QLoRA | `notebooks/04_quantization_and_qlora.ipynb` |
| 12.5 | Preference data and reward models | `notebooks/05_preference_data_and_reward_models.ipynb` |
| 12.6 | Direct Preference Optimization | `notebooks/06_direct_preference_optimization.ipynb` |
| 12.7 | Evaluating generative models | `notebooks/07_evaluating_generation_models.ipynb` |
| 12.8 | Review and integrated offline lab | `notebooks/08_chapter12_review_and_integrated_lab.ipynb` |

## Run on Linux

```bash
unzip chapter12_llm_complete.zip
cd chapter12_llm_complete
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/10_run_all_offline.py
python scripts/11_build_visualizations.py
jupyter lab
```

Run Jupyter from the package root so the notebooks can find `scripts/` and `outputs/`.

## Offline vs. real model training

The default notebooks and scripts run offline. They demonstrate:

- The difference between pretraining, SFT, and preference tuning.
- Tinyllama-style chat data serialization and the idea of masking prompt tokens with `-100` in the loss labels.
- Full fine-tuning vs. LoRA trainable parameter counts.
- Raw weight-storage estimates for FP32, FP16/BF16, INT8, and 4-bit weights.
- A pairwise reward-model objective on synthetic numeric features.
- The DPO objective using synthetic policy/reference log probabilities.
- A small ROUGE-L utility and a human-evaluation checklist.

**These offline labs do not fine-tune a real LLM.** Tiny data and NumPy simulations are included so you can understand the mechanics without downloading multi-gigabyte model weights.

## Optional QLoRA SFT with TinyLlama

The book's applied SFT example uses TinyLlama, a small filtered UltraChat SFT split, 4-bit NF4 quantization, double quantization, LoRA adapters, and `trl.SFTTrainer`. This package provides an optional implementation:

```bash
pip install -r requirements-models.txt
python scripts/08_optional_qlora_sft.py --max-samples 300 --epochs 1
```

Use a CUDA-capable GPU. The book used a Colab T4-class GPU (16 GB VRAM) for its fine-tuning examples. Even when 4-bit weights fit, activations, trainable adapters, optimizer states, temporary buffers, and runtime overhead also need memory. Start with a small sample and a short run.

## Merge a trained LoRA adapter

After the SFT or DPO adapter has been saved, the optional merge utility can combine it with the base model:

```bash
python scripts/12_optional_merge_adapter.py --adapter outputs/tinyllama-qlora-sft --output-dir outputs/merged-tinyllama
```

This requires sufficient RAM/VRAM to load the merge model, typically in higher precision than the 4-bit training weights.

## Optional DPO

The optional DPO script uses preference rows containing `prompt`, `chosen`, and `rejected`. It accepts an instruction-tuned model checkpoint:

```bash
python scripts/09_optional_dpo.py \
  --model /path/to/instruction-tuned-model \
  --max-samples 200 \
  --epochs 1
```

Check `docs/MODEL_BACKED_GUIDE.md` for dataset and TRL compatibility notes. The optional pretrained-model scripts were **not** run while building this offline package because the environment did not contain Transformers, TRL, PEFT, bitsandbytes, or Hugging Face Datasets.

## What was tested

- 7 offline Python labs run successfully.
- 8 notebooks were executed in the package environment.
- 3 optional model-backed scripts passed Python compilation but were not run as training jobs.
- ZIP archive integrity was checked.

See `CHAPTER12_RESULTS.md` for precise validation details.
