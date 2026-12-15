# Chapter 10 — Validation Results

## Offline tests completed

- 7/7 Jupyter notebooks executed with zero cell errors.
- 7/7 offline lesson scripts completed successfully through `scripts/10_run_all_offline.py`.
- 13/13 Python scripts passed syntax compilation.
- The 4 optional model-backed scripts passed compilation but were not run because `sentence-transformers`, `datasets`, and `transformers` are not installed in the build environment and model downloads were not performed.
- ZIP archive integrity verified after packaging.

## Offline dataset

- 144 synthetic NLI rows: 48 entailment, 48 neutral, 48 contradiction.
- 144 synthetic STS-style sentence pairs: paraphrase, related-but-not-equivalent, and different-topic examples.
- 96 unlabeled domain sentences for TSDAE corruption demonstrations.

## Tiny bi-encoder smoke-test metrics

| Metric | Value |
|---|---:|
| Spearman correlation on synthetic STS pairs | 0.7210 |
| Pearson correlation on synthetic STS pairs | 0.8622 |
| Mean cosine for synthetic paraphrase pairs | 0.9153 |
| Mean cosine for synthetic different-topic pairs | -0.0118 |
| Recall@1 on the same positive-pair training set | 1.0000 |

These are **not** STS-B, MTEB, or book benchmark results. Recall@1 is measured on the same positive examples used for toy-model training, so it is a training sanity check, not a held-out generalization result.

## Explicitly not verified at runtime

- BERT / all-MiniLM fine-tuning with Sentence Transformers.
- Cross-encoder teacher training and Augmented SBERT pseudo-labeling.
- TSDAE Transformer training.

Those scripts require additional packages, network downloads, and suitable compute. The package labels them optional rather than implying they were executed.
