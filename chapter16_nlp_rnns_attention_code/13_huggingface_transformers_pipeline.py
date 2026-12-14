"""Hugging Face pipeline and explicit tokenizer/model usage (PyTorch backend)."""
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["sentiment", "text-generation", "fill-mask"], default="sentiment")
    p.add_argument("--text", default="Transformers make it easier to reuse pretrained language models.")
    p.add_argument("--model", default="")
    args = p.parse_args()
    try:
        from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    except ImportError as exc:
        raise SystemExit("Install optional Hugging Face dependencies: pip install transformers torch") from exc
    defaults = {
        "sentiment": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "text-generation": "openai-community/gpt2",
        "fill-mask": "google-bert/bert-base-uncased",
    }
    task = {"sentiment": "sentiment-analysis", "text-generation": "text-generation", "fill-mask": "fill-mask"}[args.task]
    model_name = args.model or defaults[args.task]
    runner = pipeline(task, model=model_name)
    sample = args.text
    if args.task == "fill-mask" and runner.tokenizer.mask_token not in sample:
        sample = f"The answer is {runner.tokenizer.mask_token}."
    result = runner(sample, max_new_tokens=40) if args.task == "text-generation" else runner(sample)
    print(result)
    if args.task == "sentiment":
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        encoded = tokenizer(sample, return_tensors="pt", truncation=True)
        outputs = model(**encoded)
        print("Logits shape:", tuple(outputs.logits.shape))
        print("Tokenizer/model loaded explicitly:", tokenizer.__class__.__name__, model.__class__.__name__)


if __name__ == "__main__":
    main()
