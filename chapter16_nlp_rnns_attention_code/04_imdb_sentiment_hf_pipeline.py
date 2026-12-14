"""Run a pretrained Hugging Face sentiment-analysis pipeline."""
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("texts", nargs="*", default=[
        "The story was moving and the actors were excellent.",
        "I found the movie dull and predictable."
    ])
    p.add_argument("--model", default="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
    p.add_argument("--device", default="-1", help="-1 CPU, 0 first CUDA GPU")
    args = p.parse_args()
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise SystemExit("Install optional Hugging Face dependencies: pip install transformers torch") from exc
    classifier = pipeline("sentiment-analysis", model=args.model, device=int(args.device))
    for text, result in zip(args.texts, classifier(args.texts, truncation=True)):
        print(f"{result['label']:>10} {result['score']:.4f} | {text}")


if __name__ == "__main__":
    main()
