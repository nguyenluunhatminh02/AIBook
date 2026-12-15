# Chapter 11 — Validation Results

## Verified in this build

- Python scripts compiled: **11/11**.
- Source notebooks: **7/7** valid.
- Executed notebooks: **7/7** completed.
- Notebook execution errors: **0**.
- Offline runner: `python scripts/run_all_offline.py` completed successfully.
- NER BIO alignment assertion passed, including special-token `-100` masks and continuation subtoken `B-PER -> I-PER` conversion.
- ZIP integrity verified after packaging.

## Offline lab results

### Synthetic review baseline

- Rows: 500 synthetic examples; 400 train / 100 test.
- TF-IDF + Logistic Regression accuracy: **1.0000**.
- F1: **1.0000**.

This is intentionally templated synthetic data. The perfect score is a smoke-test outcome and **must not be interpreted as real Rotten Tomatoes performance or BERT fine-tuning**.

### Few-shot mechanics

- 8 labeled examples per class (16 total).
- Generated positive pairs: 56.
- Generated negative pairs: 64.
- TF-IDF few-shot baseline F1: **0.7103**.

This demonstrates sampling and pair construction only. It does not contrastively fine-tune a SentenceTransformer model as SetFit does.

### MLM and NER

- MLM: generated 15%-masking examples from the synthetic domain corpus; no BERT weights were updated.
- NER: demonstrated CoNLL-style BIO labels and subtoken alignment; the toy tokenizer is for illustration, not a pretrained WordPiece tokenizer.

## Not run in this environment

The model-backed scripts (`scripts/finetune_rotten_tomatoes.py`, `scripts/run_setfit_fewshot.py`, `scripts/continued_pretraining_mlm.py`, and `scripts/finetune_ner_conll2003.py`) were syntax-checked but not run. This environment does not have `evaluate` or `setfit` installed (`transformers` and `datasets` are available), and no pretrained model or real dataset was downloaded. Use `requirements-models.txt` and the commands in the README to run those paths yourself.

## Source-reported values (not reproduced here)

The PDF reports approximately: full BERT fine-tuning F1 0.8492; head-only F1 0.6331; its partially frozen configuration F1 0.80; SetFit few-shot F1 0.8364. Those values describe the book's run and are not a guarantee for this package or a different runtime.
