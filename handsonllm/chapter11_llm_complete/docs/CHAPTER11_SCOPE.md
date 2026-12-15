# Chapter 11 scope — source alignment

Source: the user's uploaded *Hands-On Large Language Models* PDF, Chapter 11, “Fine-Tuning Representation Models for Classification” (PDF pages 447–485 in the provided copy).

The chapter introduction names four main parts:
1. **Supervised Classification** — fine-tune a pretrained BERT representation model and classification head jointly; compare freezing all layers and freezing early encoder layers.
2. **Few-Shot Classification** — SetFit, organized into sampling training examples, generating positive/negative pairs, fine-tuning sentence embeddings, and training a classifier.
3. **Continued Pretraining with Masked Language Modeling** — continue training an already pretrained BERT model on domain text with random token masking, then use the updated model for classification.
4. **Named-Entity Recognition** — token-level classification using CoNLL-2003, BIO tags, word-to-subtoken alignment, and `-100` for special tokens ignored by loss.

## Specific book examples preserved

- Supervised task: Rotten Tomatoes movie reviews; `bert-base-cased`; two labels; dynamic padding; F1 metric; `Trainer`.
- Training arguments in the illustrated example: learning rate `2e-5`, per-device train/eval batch size `16`, one epoch, weight decay `0.01`.
- Reported F1 in the PDF: full fine-tuning ≈ `0.8492`; only classifier head trainable ≈ `0.6331`; freezing early BERT layers in the described configuration ≈ `0.80`.
- SetFit example: 16 labeled examples per class, `sentence-transformers/all-mpnet-base-v2`, three contrastive epochs and `num_iterations=20`; reported F1 ≈ `0.8364`.
- MLM example: `bert-base-cased`, `DataCollatorForLanguageModeling`, `mlm_probability=0.15`.
- NER: CoNLL-2003; labels `O`, `B/I-PER`, `B/I-ORG`, `B/I-LOC`, `B/I-MISC`; `DataCollatorForTokenClassification`; seqeval overall F1.

## Source ambiguity recorded, not silently reconciled

In the MLM section, the displayed `TrainingArguments` code shows `num_train_epochs=10`, while a later prose sentence says the model is trained for 20 epochs. The optional script exposes `--epochs` and defaults to 1 for a quick smoke run; set it to 10 or 20 when intentionally experimenting. The book excerpt itself is inconsistent on this value.

## What's supplemental

The included offline datasets and tiny demos are created for reproducible practice. They are not the Rotten Tomatoes or CoNLL-2003 source datasets and do not reproduce the book's BERT/SetFit benchmark F1 values. The full model-backed scripts use the datasets and model names from the chapter.
