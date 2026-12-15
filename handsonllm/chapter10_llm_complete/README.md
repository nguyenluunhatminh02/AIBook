# Chapter 10 — Creating Text Embedding Models

A runnable study package aligned with Chapter 10 of *Hands-On Large Language Models* by Jay Alammar and Maarten Grootendorst.

## What's included
- **7 Jupyter notebooks** (each divided into small learning cells) and 7 executed copies.
- **13 Python scripts**: offline demonstrations plus optional Sentence Transformers training, Augmented SBERT, and TSDAE scripts.
- Synthetic NLI, STS-style, and unlabeled domain text datasets so the offline labs run without downloads.
- A tiny trainable PyTorch mean-pooling bi-encoder for inspecting contrastive learning mechanics.
- Training curves, similarity predictions, NLI distribution, and metrics in `outputs/`.

## Important distinction
The offline tiny encoder is an educational model, **not BERT/SBERT and not a pretrained Transformer**. The CSV datasets are synthetic pedagogical examples; their metrics are smoke-test results, not STS-B/MTEB or book results. The model-backed paths download real checkpoints and GLUE datasets and are kept optional.

## Linux setup — offline labs
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/10_run_all_offline.py
jupyter lab notebooks
```

## Optional: compare training losses on real GLUE data
```bash
pip install -r requirements-models.txt

# Introductory SoftmaxLoss on MNLI (three labels)
python scripts/12_optional_train_loss_variants.py --mode softmax --max-train 5000 --epochs 1

# CosineSimilarityLoss on STS-B
python scripts/12_optional_train_loss_variants.py --mode cosine --max-train 5000 --epochs 1

# MultipleNegativesRankingLoss on MNLI entailment pairs
python scripts/12_optional_train_loss_variants.py --mode mnr --max-train 5000 --epochs 1
```

## Optional: supervised fine-tuning and Augmented SBERT
```bash
python scripts/08_optional_sentence_transformer_training.py --max-train 5000 --epochs 1 --batch-size 16
python scripts/13_optional_augmented_sbert.py --gold-size 2000 --candidate-size 3000 --epochs-teacher 1 --epochs-student 1
```

Augmented SBERT needs a model download and can use substantial compute. It fine-tunes a cross-encoder teacher on a small gold MNLI subset, pseudo-labels candidate pairs to make silver examples, then trains a bi-encoder on gold + silver positive pairs.

## Optional: TSDAE domain adaptation
```bash
python scripts/09_optional_tsdae_training.py --corpus data/domain_corpus.txt --epochs 1 --batch-size 8
```

The TSDAE starter uses the Sentence Transformers denoising auto-encoder loss API. Constructor and trainer APIs are version-sensitive; see `docs/MODEL_BACKED_TRAINING.md` and verify the installed version if adjustments are needed.

## Outputs
Offline experiments write to `outputs/`: training loss, similarity predictions, toy encoder weights, synthetic gold/silver data examples, and TSDAE corruption examples. The saved `.pt` file is only for the tiny educational encoder.

## Source alignment
See `docs/CHAPTER10_SCOPE.md` and `docs/MODEL_BACKED_TRAINING.md`. The official companion code is at:
https://github.com/HandsOnLLM/Hands-On-Large-Language-Models/tree/main/chapter10
