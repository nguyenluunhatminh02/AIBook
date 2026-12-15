# Chapter 4 — Text Classification

Code companion for *Hands-On Large Language Models* (Jay Alammar & Maarten Grootendorst), Chapter 4.

## What is included

This package follows the book chapter and official author notebook: Rotten Tomatoes binary sentiment classification using (1) a task-specific RoBERTa model, (2) sentence embeddings with a supervised classifier, (3) class-embedding/prototype and zero-shot similarity, (4) FLAN-T5 text-to-text generation, and (5) ChatGPT/API-based classification. The official chapter uses `rotten_tomatoes`, `cardiffnlp/twitter-roberta-base-sentiment-latest`, `sentence-transformers/all-mpnet-base-v2`, `google/flan-t5-small`, and a hosted API example.

## Important data distinction

`data/offline_movie_reviews.csv` is a **small synthetic dataset** created for offline smoke tests. It is not the Rotten Tomatoes dataset and its scores must not be compared with the book's reported scores. The book dataset can be loaded with `datasets.load_dataset("rotten_tomatoes")` by running the optional model scripts/notebooks with Internet access.

## Environment setup (Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all_offline.py
jupyter lab notebooks
```

## Optional pretrained-model experiments

```bash
pip install -r requirements-llm.txt
python run_chapter4.py roberta --max-test 300
python run_chapter4.py embedding --max-train 2000 --max-test 500
python run_chapter4.py zero-shot --max-train 2000 --max-test 500
python run_chapter4.py flan-t5 --max-test 100
```

The first run downloads model weights from Hugging Face. Model inference may need a GPU for faster execution, but smaller runs can work on CPU.

## OpenAI API experiment (optional, may incur cost)

The book's notebook used an older GPT-3.5 Chat Completions example. This package uses the current Responses API pattern. Set the key and a model ID available to your API project in environment variables; do not hardcode or commit secrets.

```bash
export OPENAI_API_KEY="..."
export OPENAI_MODEL="your-available-model-id"
python run_chapter4.py openai --limit 10
```

The script defaults to at most 10 examples to avoid unexpected API usage. Use `--limit 0` only after estimating usage and cost.

## Notebook order

1. `01_data_and_baseline.ipynb` — dataset, labels, offline baseline.
2. `02_task_specific_roberta.ipynb` — pretrained task-specific classifier.
3. `03_supervised_embedding_classifier.ipynb` — frozen embeddings + Logistic Regression.
4. `04_centroid_and_zero_shot.ipynb` — prototype and zero-shot label vectors.
5. `05_flan_t5_generative.ipynb` — encoder-decoder generation for labels.
6. `06_openai_responses_classification.ipynb` — API-based classification.
7. `07_review_and_exercises.ipynb` — review and supplementary practice.

## Reference results from the authors

The following artifacts record metrics shown in the authors' public Chapter 4 notebook. They are reference outputs, not results re-run by this package:

- `outputs/official_notebook_reported_results.csv`
- `outputs/official_notebook_reported_accuracy.png`

## Validation

The offline script and all notebooks are designed to run without downloading model weights. Pretrained-model and hosted-API code is optional and must be run separately. See `CHAPTER4_RESULTS.md` for the exact checks performed.
