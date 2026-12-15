"""Merge a saved PEFT LoRA adapter into its base model for standalone inference."""
from __future__ import annotations
import argparse
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True, help="Directory containing a saved PEFT adapter")
    p.add_argument("--output-dir", default="outputs/merged-model")
    p.add_argument("--device-map", default="auto")
    args = p.parse_args()
    model = AutoPeftModelForCausalLM.from_pretrained(args.adapter, low_cpu_mem_usage=True, device_map=args.device_map)
    merged = model.merge_and_unload()
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    merged.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Merged model and tokenizer saved to {args.output_dir}")

if __name__ == "__main__":
    main()
