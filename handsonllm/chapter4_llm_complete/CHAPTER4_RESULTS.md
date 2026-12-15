# Chapter 4 validation report

## Offline checks performed

- The included offline CSV contains 450 synthetic review-like examples (not Rotten Tomatoes).
- `scripts/run_offline_baseline.py` executed successfully using TF-IDF + Logistic Regression.
- The offline smoke test produced a metrics CSV and confusion-matrix image. Its accuracy is not a benchmark because the synthetic examples are deliberately templated.
- All 7 source notebooks passed nbformat validation and executed in default offline mode, with 0 notebook execution errors.
- All Python scripts passed compilation.

## Reference results from the authors' official notebook

`outputs/official_notebook_reported_results.csv` records the metrics printed in the public Chapter 4 notebook for the Rotten Tomatoes test split (1,066 examples). These are reference outputs reported by the authors, not measurements reproduced by this package. Small differences can occur with library versions, model revisions, hardware, prompts, and data processing.

## Not validated in this environment

The environment used to build this package did not have `datasets`, `transformers`, or `sentence-transformers`; the OpenAI SDK and credentials were not available either. Therefore, this report does not claim that RoBERTa, MPNet, FLAN-T5, or hosted API inference was executed here. Run those optional paths on your machine to verify model downloads, resource requirements, and API credentials.

## Interpretation warning

Do not compare metrics from the synthetic offline CSV with the official Rotten Tomatoes numbers. Use the official dataset and pretrained models for book-aligned experiments.
