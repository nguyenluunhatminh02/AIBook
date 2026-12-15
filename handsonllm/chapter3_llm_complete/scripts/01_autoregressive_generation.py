#!/usr/bin/env python3
"""Chapter 3 lab: autoregressive generation and optional Phi-3 inference.

Offline mode uses a deterministic next-token toy to reveal the generation loop.
It is not a language model and is not meant to produce natural language.
Use --phi3 to run the pretrained model used in the book (downloads weights).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def toy_autoregressive_demo(max_tokens: int = 6):
    prompt_tokens = ["The", " capital", " of", " France", " is"]
    planned_continuation = [" Paris", ".", " The", " city", " is", " beautiful"]
    print("OFFLINE MECHANICS DEMO (deterministic toy; not an LLM)")
    print("Initial prompt:", "".join(prompt_tokens))
    for step, token in enumerate(planned_continuation[:max_tokens], start=1):
        prompt_tokens.append(token)
        print(f"forward pass {step:02d} -> next token {token!r}")
    print("Final text:", "".join(prompt_tokens))
    print("\nKey idea: append one generated token, then run the next forward pass.")


def phi3_demo(prompt: str, max_new_tokens: int = 50, device_map: str = "auto"):
    from src.phi3_helpers import load_phi3
    from transformers import pipeline
    tokenizer, model = load_phi3(device_map=device_map)
    generator = pipeline(
        "text-generation", model=model, tokenizer=tokenizer,
        return_full_text=False, max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    messages = [{"role": "user", "content": prompt}]
    output = generator(messages)
    print(output[0]["generated_text"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phi3", action="store_true", help="download and run microsoft/Phi-3-mini-4k-instruct")
    parser.add_argument("--prompt", default="Write a short explanation of why attention is useful.")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()
    if args.phi3:
        phi3_demo(args.prompt, args.max_new_tokens, args.device_map)
    else:
        toy_autoregressive_demo()
