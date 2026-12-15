# Model-backed training guide

The optional scripts are for GPU environments. They are not part of the default offline tests.

## QLoRA SFT

The SFT script follows the book's broad recipe: TinyLlama base model, UltraChat SFT examples, model chat-template formatting, 4-bit NF4/double quantization, LoRA adapters, and TRL's SFT trainer.

```bash
pip install -r requirements-models.txt
python scripts/08_optional_qlora_sft.py --max-samples 300 --epochs 1
```

Begin with a small sample. The full dataset/model training can require significant GPU time and memory. The book uses a Colab T4-class GPU as its practical reference environment.

## DPO

The DPO script accepts an instruction-tuned model checkpoint as `--model`. Its dataset schema is prompt/chosen/rejected after filtering the preference-pairs dataset.

```bash
python scripts/09_optional_dpo.py --model /path/to/instruction-tuned-model --max-samples 200 --epochs 1
```

The Transformers/TRL APIs evolve. The scripts use current high-level classes and inspect the `processing_class` vs `tokenizer` constructor argument, but you should validate package versions and perform a very small run before committing to a longer training job.

## GPU memory

QLoRA reduces memory required for frozen base weights. It does not remove memory costs from activations, LoRA parameters/gradients, optimizer states, attention workspaces, batch padding, or framework overhead. Raw bit-width arithmetic is only a lower-bound weight-storage estimate.


## Merge adapter weights

```bash
python scripts/12_optional_merge_adapter.py --adapter outputs/tinyllama-qlora-sft --output-dir outputs/merged-tinyllama
```

The merge step loads the adapter and base weights, merges the low-rank update, and saves a standalone model. It needs additional memory and is not a 4-bit training-memory operation.
