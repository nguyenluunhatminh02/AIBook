"""Optional model-backed examples for the three losses discussed in Chapter 10.

Modes:
  softmax : train a BERT-base bi-encoder with SoftmaxLoss on MNLI (3 labels)
  cosine  : train a BERT-base bi-encoder with CosineSimilarityLoss on STS-B
  mnr     : train all-MiniLM-L6-v2 with MultipleNegativesRankingLoss on MNLI entailments

Requires Internet, model/dataset downloads, and preferably a GPU.
"""
import argparse
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, losses
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator


def build_evaluator(limit=1000):
    val = load_dataset("glue", "stsb", split="validation")
    if limit and len(val) > limit:
        val = val.select(range(limit))
    return EmbeddingSimilarityEvaluator(
        sentences1=val["sentence1"],
        sentences2=val["sentence2"],
        scores=[float(x) / 5.0 for x in val["label"]],
        main_similarity="cosine",
        name="stsb-validation",
    )


def make_args(output, epochs, batch_size):
    return SentenceTransformerTrainingArguments(
        output_dir=output,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        save_strategy="epoch",
        report_to="none",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["softmax", "cosine", "mnr"], required=True)
    parser.add_argument("--max-train", type=int, default=5000)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", default=None)
    parser.add_argument("--eval-limit", type=int, default=1000)
    args = parser.parse_args()

    evaluator = build_evaluator(args.eval_limit)

    if args.mode == "softmax":
        # The book uses BERT base uncased with a 3-way MNLI label space.
        ds = load_dataset("glue", "mnli", split="train").select(range(args.max_train))
        ds = ds.select_columns(["premise", "hypothesis", "label"])
        ds = ds.rename_columns({"premise": "sentence1", "hypothesis": "sentence2"})
        model = SentenceTransformer("bert-base-uncased")
        loss = losses.SoftmaxLoss(
            model=model,
            sentence_embedding_dimension=model.get_sentence_embedding_dimension(),
            num_labels=3,
        )
        default_output = "outputs/bert_mnli_softmax"

    elif args.mode == "cosine":
        ds = load_dataset("glue", "stsb", split="train").select(range(args.max_train))
        ds = ds.select_columns(["sentence1", "sentence2", "label"])
        ds = ds.rename_column("label", "score")
        ds = ds.map(lambda row: {"score": float(row["score"]) / 5.0})
        model = SentenceTransformer("bert-base-uncased")
        loss = losses.CosineSimilarityLoss(model=model)
        default_output = "outputs/bert_stsb_cosine"

    else:
        ds = load_dataset("glue", "mnli", split="train").select(range(args.max_train))
        # MNLI label mapping: 0=entailment, 1=neutral, 2=contradiction.
        ds = ds.filter(lambda row: row["label"] == 0)
        ds = ds.select_columns(["premise", "hypothesis"])
        ds = ds.rename_columns({"premise": "anchor", "hypothesis": "positive"})
        if len(ds) < 2:
            raise RuntimeError("MNR needs at least two positive pairs to form in-batch negatives.")
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        loss = losses.MultipleNegativesRankingLoss(model=model)
        default_output = "outputs/minilm_mnli_mnr"

    output = args.output or default_output
    trainer = SentenceTransformerTrainer(
        model=model,
        args=make_args(output, args.epochs, args.batch_size),
        train_dataset=ds,
        loss=loss,
        evaluator=evaluator,
    )
    trainer.train()
    print("Final STS-B validation evaluation:", evaluator(model))
    model.save(output)
    print("Saved model to:", output)


if __name__ == "__main__":
    main()
