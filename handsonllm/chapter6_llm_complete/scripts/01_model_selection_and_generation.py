from __future__ import annotations
import argparse, json
from pathlib import Path

def model_selection_guide():
    rows = [
        {"criterion":"Task","consider":"instruction following, reasoning, extraction, generation"},
        {"criterion":"Deployment","consider":"local/open-weight model vs hosted/proprietary API"},
        {"criterion":"Resource budget","consider":"parameters, VRAM/RAM, latency, throughput"},
        {"criterion":"Context window","consider":"maximum prompt + generated tokens"},
        {"criterion":"License and privacy","consider":"commercial terms, data retention, residency"},
        {"criterion":"Evaluation","consider":"task-specific quality, robustness, cost"},
    ]
    print("MODEL-SELECTION CHECKLIST (not a model leaderboard)")
    for r in rows: print(f"- {r['criterion']}: {r['consider']}")
    print("\nBook example: microsoft/Phi-3-mini-4k-instruct; this optional integration is not downloaded in offline mode.")
    return rows

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--phi3", action="store_true", help="Load Phi-3 from Hugging Face and generate text")
    parser.add_argument("--prompt", default="Create a concise explanation of why prompt specificity matters.")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    args=parser.parse_args()
    model_selection_guide()
    if args.phi3:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        except ImportError as exc:
            raise SystemExit("Install requirements-llm.txt first") from exc
        model_id="microsoft/Phi-3-mini-4k-instruct"
        tokenizer=AutoTokenizer.from_pretrained(model_id)
        model=AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", torch_dtype="auto", trust_remote_code=True
        )
        generator=pipeline("text-generation", model=model, tokenizer=tokenizer,
                           return_full_text=False, max_new_tokens=args.max_new_tokens,
                           do_sample=False)
        messages=[{"role":"user","content":args.prompt}]
        result=generator(messages)
        print("\nGENERATED TEXT\n", result[0]["generated_text"])
