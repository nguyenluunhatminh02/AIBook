"""Generate text with Microsoft's Phi-3-mini, following Chapter 1's example.

The model is downloaded from Hugging Face on first run. For the easiest
setup, use a Colab T4 runtime. On a local machine, --device-map auto lets
Accelerate place layers on available devices/CPU, but CPU inference may be slow.
"""
import argparse

MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model ID")
    parser.add_argument("--prompt", default="Create a funny joke about chickens.")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--device-map", default="auto",
                        help="Use 'auto' (recommended) or 'cuda' when a suitable GPU is available")
    parser.add_argument("--disable-cache", action="store_true",
                        help="Work around certain Transformers/KV-cache compatibility errors")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Allow repository-provided custom model code; disabled by default")
    return parser.parse_args()

def main():
    args = parse_args()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    except ImportError as exc:
        raise SystemExit(
            "Missing model dependencies. Install PyTorch for your platform, then run:\n"
            "  pip install -r requirements-llm.txt"
        ) from exc

    print(f"Loading {args.model} ...")
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map=args.device_map,
        torch_dtype="auto",
        trust_remote_code=args.trust_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        return_full_text=False,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
    )
    messages = [{"role": "user", "content": args.prompt}]
    generation_kwargs = {}
    if args.disable_cache:
        generation_kwargs["use_cache"] = False

    try:
        output = generator(messages, **generation_kwargs)
    except AttributeError as exc:
        if "get_max_length" in str(exc) or "DynamicCache" in str(exc):
            raise SystemExit(
                "A Transformers/KV-cache compatibility error occurred. Try again with "
                "--disable-cache, or install the versions listed in requirements-llm.txt."
            ) from exc
        raise

    generated = output[0]["generated_text"]
    if isinstance(generated, list):
        # Some pipeline/model versions return chat messages rather than a plain string.
        generated = generated[-1].get("content", str(generated[-1]))
    print("\n--- Generated text ---\n")
    print(generated)

if __name__ == "__main__":
    main()
