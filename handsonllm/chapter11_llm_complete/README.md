# Chapter 11 — Fine-Tuning Representation Models for Classification

This package follows Chapter 11 of *Hands-On Large Language Models* (Jay Alammar & Maarten Grootendorst). It contains small offline mechanics labs plus separate model-backed scripts for the actual pretrained-model workflows.

## What's included

- **Supervised classification:** fine-tune BERT on Rotten Tomatoes; compare full fine-tuning with freezing the entire encoder or early layers.
- **Few-shot classification:** SetFit's three-step procedure (sample labels → generate positive/negative pairs and tune the embedding body → train a classifier).
- **Continued pretraining:** masked language modeling (MLM), with 15% token masking and domain corpus adaptation.
- **NER:** CoNLL-2003 word labels, subword-token alignment, `-100` ignored positions, token-level BERT classification and seqeval metrics.

## Offline first

The default labs use the included synthetic review, NER, and domain-text data. They run without downloading Hugging Face models or datasets. They are **mechanics demos**, not pretrained BERT/SetFit/MLM training results.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all_offline.py
jupyter lab notebooks
```

Outputs are written under `outputs/`.

## Model-backed training (Internet required)

Install the optional packages:

```bash
pip install -r requirements-models.txt
```

Small smoke-test settings:

```bash
# BERT full fine-tuning, then compare head-only / partially frozen encoder
python scripts/finetune_rotten_tomatoes.py --mode full --max-train 1000 --max-test 300 --epochs 1
python scripts/finetune_rotten_tomatoes.py --mode head-only --max-train 1000 --max-test 300 --epochs 1
python scripts/finetune_rotten_tomatoes.py --mode freeze-first --freeze-layers 10 --max-train 1000 --max-test 300 --epochs 1

# Few-shot SetFit (16 examples per class by default)
python scripts/run_setfit_fewshot.py --shots-per-class 16 --max-test 300

# Continued MLM on review text (default is 1 epoch for a small run)
python scripts/continued_pretraining_mlm.py --max-train 2000 --max-eval 500 --epochs 1

# Token-level NER on CoNLL-2003
python scripts/finetune_ner_conll2003.py --max-train 2000 --max-test 500 --epochs 1
```

These commands download pretrained weights and datasets and may use substantial RAM/VRAM. The scripts are provided but were **not run in the package-building environment**, which did not have `transformers`, `datasets`, `evaluate`, or `setfit` installed.

## Important distinction

- `offline_supervised_classification.py` is a TF-IDF + Logistic Regression baseline on synthetic reviews. It is not BERT fine-tuning.
- `offline_setfit_mechanics.py` demonstrates pair generation and few-shot classification using a lightweight TF-IDF baseline. It is not the SetFit contrastive embedding-training algorithm.
- `offline_mlm_mechanics.py` demonstrates random token masking. It does not update BERT weights.
- `offline_ner_alignment.py` demonstrates word-to-subtoken BIO alignment using a toy tokenizer. Actual BERT token classification is in `finetune_ner_conll2003.py`.

See `docs/CHAPTER11_SCOPE.md`, `docs/MODEL_BACKED_GUIDE.md`, and `CHAPTER11_RESULTS.md` for details and validation boundaries.
