#!/usr/bin/env python3
"""Run Phi-3-mini generation as in Chapter 3 (optional model download)."""
from pathlib import Path
import sys
import argparse
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.phi3_helpers import load_phi3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/Phi-3-mini-4k-instruct")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--prompt", default="Write a short email explaining why attention helps language models use context.")
    args = parser.parse_args()
    from transformers import pipeline
    tokenizer, model = load_phi3(args.model, args.device_map)
    generator = pipeline("text-generation", model=model, tokenizer=tokenizer,
                         return_full_text=False, max_new_tokens=args.max_new_tokens,
                         do_sample=False)
    messages = [{"role": "user", "content": args.prompt}]
    result = generator(messages)
    print(result[0]["generated_text"])

if __name__ == "__main__":
    main()
