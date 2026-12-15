"""Optional real DPO fine-tuning from a prepared instruction model and preference pairs."""
from __future__ import annotations
import argparse
import inspect
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Instruction-tuned causal LM or merged SFT checkpoint")
    p.add_argument("--dataset", default="argilla/distilabel-intel-orca-dpo-pairs")
    p.add_argument("--max-samples", type=int, default=500)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--output-dir", default="outputs/tinyllama-dpo")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required. This script is an optional model-backed example.")
    ds = load_dataset(args.dataset, split="train")
    columns = set(ds.column_names)
    def keep_row(row):
        # Quality columns come from the default argilla dataset; documented
        # prompt/chosen/rejected datasets simply skip the filters they lack.
        if "status" in columns and row.get("status") == "tie":
            return False
        if "chosen_score" in columns and row.get("chosen_score", 0) < 8:
            return False
        if "in_gsm8k_train" in columns and row.get("in_gsm8k_train", False):
            return False
        return True
    ds = ds.filter(keep_row).select(range(min(args.max_samples, len(ds))))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos = tokenizer.eos_token or ""
    chat_template = getattr(tokenizer, "chat_template", None)
    if not chat_template:
        print("Tokenizer has no chat template; formatting prompts as plain text instead of model-specific special tokens.")
    def fmt(row):
        system = row.get("system") or "You are a helpful assistant."
        user = row.get("prompt") or row.get("input") or ""
        if chat_template:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = f"{system}\n{user}\n"
        def end(text):
            return text if not eos or text.endswith(eos) else text + eos
        return {"prompt": prompt, "chosen": end(row["chosen"]), "rejected": end(row["rejected"])}
    keep = ds.map(fmt, remove_columns=ds.column_names)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto", quantization_config=bnb)
    model.config.use_cache = False
    peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.1, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    config_kwargs = dict(output_dir=args.output_dir, per_device_train_batch_size=1, gradient_accumulation_steps=8, learning_rate=5e-5, num_train_epochs=args.epochs, logging_steps=10, fp16=True, report_to="none", max_length=512)
    # max_prompt_length existed through TRL 0.21 but was removed in TRL 1.x.
    if "max_prompt_length" in inspect.signature(DPOConfig).parameters:
        config_kwargs["max_prompt_length"] = 256
    config = DPOConfig(**config_kwargs)
    trainer_kwargs = {"model": model, "args": config, "train_dataset": keep, "peft_config": peft_config}
    sig = inspect.signature(DPOTrainer.__init__).parameters
    if "processing_class" in sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sig:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = DPOTrainer(**trainer_kwargs)
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved DPO model/adapter to {args.output_dir}")

if __name__ == "__main__":
    main()
