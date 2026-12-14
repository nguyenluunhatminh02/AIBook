"""Explore BERT-style masked language modeling using a pretrained fill-mask pipeline."""
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("text", nargs="?", default="The capital of France is [MASK].")
    p.add_argument("--model", default="google-bert/bert-base-uncased")
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args()
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise SystemExit("Install optional Hugging Face dependencies: pip install transformers torch") from exc
    fill = pipeline("fill-mask", model=args.model)
    if fill.tokenizer.mask_token not in args.text:
        raise SystemExit(f"Input must contain the model mask token: {fill.tokenizer.mask_token}")
    for item in fill(args.text, top_k=args.top_k):
        print(f"{item['score']:.4f}  {item['sequence']}")


if __name__ == "__main__":
    main()
