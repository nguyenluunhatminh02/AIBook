# Model-backed training guide

These commands download pretrained checkpoints and GLUE datasets. Use a GPU if available, start with small subsets, and check RAM/VRAM before scaling up.

## Three losses discussed in the chapter

```bash
pip install -r requirements-models.txt

# SoftmaxLoss: BERT-base + three-way MNLI labels
python scripts/12_optional_train_loss_variants.py --mode softmax --max-train 5000 --epochs 1 --batch-size 16

# CosineSimilarityLoss: BERT-base + STS-B similarity scores
python scripts/12_optional_train_loss_variants.py --mode cosine --max-train 5000 --epochs 1 --batch-size 16

# MNR: all-MiniLM-L6-v2 + MNLI entailment pairs
python scripts/12_optional_train_loss_variants.py --mode mnr --max-train 5000 --epochs 1 --batch-size 16
```

The MNLI label mapping used in the book is `0=entailment`, `1=neutral`, `2=contradiction`. The MNR path keeps entailment examples as positive anchor/positive pairs; other positives in the batch act as in-batch negatives.

## Augmented SBERT

```bash
python scripts/13_optional_augmented_sbert.py --gold-size 2000 --candidate-size 3000 --epochs-teacher 1 --epochs-student 1
```

This optional script fine-tunes an NLI cross-encoder teacher on a compact gold subset, labels candidate sentence pairs, selects high-confidence entailment predictions as silver positives, and trains a SentenceTransformer bi-encoder with MNR loss on combined positives. Results depend on the teacher checkpoint, threshold, data, and compute.

## TSDAE

```bash
python scripts/09_optional_tsdae_training.py --corpus data/domain_corpus.txt --epochs 1 --batch-size 8
```

This starter uses Sentence Transformers' `DenoisingAutoEncoderLoss`. The data column/loss API can vary between package releases; review your installed version's documentation if needed.

## Datasets and evaluation

Offline CSVs are synthetic. For book-aligned experiments, use GLUE/MNLI for NLI pairs and GLUE/STSB for semantic similarity evaluation. The book uses an MNLI subset of 50,000 examples in its compact training example and STS-B validation for evaluation. MTEB is a broader benchmark; select tasks relevant to your intended application.
