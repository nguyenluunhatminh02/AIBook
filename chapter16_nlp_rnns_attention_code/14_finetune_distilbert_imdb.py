"""Fine-tune DistilBERT on IMDb using Hugging Face Datasets + PyTorch Trainer."""
import argparse
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="distilbert/distilbert-base-uncased")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="0 uses full IMDb train/test splits")
    p.add_argument("--output-dir", default="outputs/distilbert-imdb")
    args = p.parse_args()
    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
        import evaluate
    except ImportError as exc:
        raise SystemExit("Install optional dependencies: pip install transformers datasets evaluate accelerate torch") from exc
    raw = load_dataset("imdb")
    if args.limit:
        raw["train"] = raw["train"].select(range(min(args.limit, len(raw["train"]))))
        raw["test"] = raw["test"].select(range(min(max(100, args.limit // 4), len(raw["test"]))))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)
    tokenized = raw.map(tokenize, batched=True, remove_columns=["text"])
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    metric = evaluate.load("accuracy")
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        return metric.compute(predictions=np.argmax(logits, axis=-1), references=labels)
    training_args = TrainingArguments(
        output_dir=args.output_dir, eval_strategy="epoch", save_strategy="epoch",
        learning_rate=2e-5, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, num_train_epochs=args.epochs,
        weight_decay=0.01, load_best_model_at_end=True, metric_for_best_model="accuracy",
        logging_steps=50, report_to="none"
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized["train"],
                      eval_dataset=tokenized["test"], processing_class=tokenizer, compute_metrics=compute_metrics)
    trainer.train()
    print(trainer.evaluate())
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
