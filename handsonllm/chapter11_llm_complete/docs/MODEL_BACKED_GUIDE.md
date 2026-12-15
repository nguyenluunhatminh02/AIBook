# Model-backed training guide

The scripts in `scripts/` use current Hugging Face APIs where possible. Training APIs evolve; verify installed package versions if your environment differs.

## 1) Supervised BERT fine-tuning

`finetune_rotten_tomatoes.py` loads `rotten_tomatoes`, `bert-base-cased`, `AutoModelForSequenceClassification`, and `DataCollatorWithPadding`. It computes F1 and accuracy. Modes:

- `full`: update BERT and the classification head.
- `head-only`: freeze all parameters except `classifier.*`.
- `freeze-first`: freeze embeddings and the first N encoder layers while leaving later layers and the classification head trainable.

This named-module implementation is easier to inspect than hardcoding a raw parameter index.

## 2) SetFit

`run_setfit_fewshot.py` follows the chapter's 16 examples per class and MPNet starting point. It uses the current `setfit.Trainer` and `setfit.TrainingArguments` interfaces. Current SetFit documentation exposes `num_epochs`, `num_iterations`, `batch_size`, `eval_strategy`, and `report_to`; the code deliberately keeps its arguments modest. See the official current docs: https://huggingface.co/docs/setfit/quickstart and https://huggingface.co/docs/setfit/reference/trainer.

## 3) Continued MLM

`continued_pretraining_mlm.py` converts review text to token IDs and uses `DataCollatorForLanguageModeling(mlm=True, mlm_probability=0.15)`. It saves the tokenizer and MLM model to the output directory. The saved MLM checkpoint can then initialize `AutoModelForSequenceClassification` for task fine-tuning.

## 4) NER

`finetune_ner_conll2003.py` loads the English CoNLL-2003 dataset. It aligns original word-level labels to tokenized subtokens:

- `[CLS]`, `[SEP]`, and other special positions: `-100`.
- First subtoken: original BIO label.
- Continuation subtoken: `B-X` becomes `I-X`; `I-X` remains `I-X`; `O` remains `O`.

The trainer uses `DataCollatorForTokenClassification` and `evaluate.load('seqeval')` to calculate entity-level metrics.

## Resource note

`bert-base-cased` and `all-mpnet-base-v2` are model downloads. Full training on the complete datasets can require GPU memory and time. Begin with small `--max-train` and `--max-test` settings.
