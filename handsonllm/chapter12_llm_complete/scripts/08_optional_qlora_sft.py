"""Optional real QLoRA SFT for TinyLlama, following the Chapter 12 workflow.

Requires a CUDA GPU and the model/dataset downloads. API/model inference was not run
when this package was built. Check versions in requirements-models.txt.
"""
from __future__ import annotations
import argparse
import inspect
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
CHAT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL_NAME)
    p.add_argument("--max-samples", type=int, default=300)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--output-dir", default="outputs/tinyllama-qlora-sft")
    p.add_argument("--max-length", type=int, default=512)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for this training example. Use a Colab T4 or another supported GPU.")
    template_tokenizer = AutoTokenizer.from_pretrained(CHAT_MODEL)
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft").shuffle(seed=42)
    ds = ds.select(range(min(args.max_samples, len(ds))))
    def format_row(row):
        return {"text": template_tokenizer.apply_chat_template(row["messages"], tokenize=False)}
    # Drop 'messages' so SFTTrainer tokenizes the pre-formatted 'text' column
    # instead of re-applying the chat template with the training tokenizer
    # (the default base model's tokenizer has no chat_template).
    ds = ds.map(format_row, remove_columns=ds.column_names)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map="auto")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    peft_config = LoraConfig(r=64, lora_alpha=32, lora_dropout=0.1, bias="none", task_type="CAUSAL_LM", target_modules=["k_proj", "gate_proj", "v_proj", "up_proj", "q_proj", "o_proj", "down_proj"])
    model = get_peft_model(model, peft_config)
    # trl < 0.16 names this field max_seq_length; trl >= 0.16 renames it to max_length.
    max_len_kwarg = {"max_length": args.max_length} if "max_length" in inspect.signature(SFTConfig).parameters else {"max_seq_length": args.max_length}
    config = SFTConfig(output_dir=args.output_dir, per_device_train_batch_size=2, gradient_accumulation_steps=4, learning_rate=2e-4, lr_scheduler_type="cosine", num_train_epochs=args.epochs, logging_steps=10, fp16=True, gradient_checkpointing=True, dataset_text_field="text", report_to="none", **max_len_kwarg)
    trainer_kwargs = {"model": model, "args": config, "train_dataset": ds}
    sig = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sig:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved LoRA adapter to {args.output_dir}")

if __name__ == "__main__":
    main()
