# Chapter 1 — An Introduction to Large Language Models

Code package based on Chapter 1 of *Hands-On Large Language Models* by Jay Alammar and Maarten Grootendorst (O'Reilly, 2024).

## Important scope note

Chapter 1 is primarily an introduction. The official repository provides one main notebook for Chapter 1: loading Microsoft's Phi-3-mini model, creating a Transformers text-generation pipeline, and generating a first response. The book discusses Bag-of-Words, word2vec, RNNs with attention, Transformers, BERT-like encoder-only models, and GPT-like decoder-only models primarily through prose and illustrations.

This package separates:
- **Book-aligned main lab:** `notebooks/01_chapter1_first_generation_phi3.ipynb` and `scripts/generate_phi3.py`.
- **Supplementary reimplementation:** Bag-of-Words example from the chapter using `CountVectorizer` (`notebooks/02_supplementary_bag_of_words.ipynb`, `scripts/bag_of_words_demo.py`).
- **Reference helper:** `scripts/model_types_reference.py` summarizes the model families introduced in the chapter; it does not load or train those models.

## Hardware and model requirements

The chapter uses `microsoft/Phi-3-mini-4k-instruct` (3.8B parameters). The book recommends a Google Colab T4 with 16 GB VRAM for the examples. Your Quadro T1200-class local GPU may have less VRAM than the recommended setup; use Colab for the most reliable experience. `device_map="auto"` may offload layers to CPU, but CPU generation can be slow and memory-intensive. The package does not promise that Phi-3 will fit entirely on every local GPU.

## Linux setup

```bash
unzip chapter1_complete.zip
cd chapter1_complete
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
jupyter lab
```

For Phi-3, install a PyTorch build appropriate for your OS/CUDA first, then:

```bash
pip install -r requirements-llm.txt
python scripts/check_environment.py
python scripts/generate_phi3.py --device-map auto
```

If a Transformers/KV-cache compatibility error mentioning `DynamicCache` or `get_max_length` appears, try:

```bash
python scripts/generate_phi3.py --device-map auto --disable-cache
```

Disabling KV caching can make generation slower. If running out of memory, use a Colab T4 runtime or reduce `--max-new-tokens`.

## Offline code

The Bag-of-Words lab does not download a model:

```bash
python scripts/bag_of_words_demo.py
```

It writes `outputs/bag_of_words_matrix.csv` and `outputs/bag_of_words_vocabulary.json`.

## Files

```text
chapter1_complete/
├── README.md
├── EXERCISES.md
├── MANIFEST.md
├── requirements.txt
├── requirements-llm.txt
├── docs/
│   └── CHAPTER1_SCOPE.md
├── scripts/
│   ├── check_environment.py
│   ├── bag_of_words_demo.py
│   ├── generate_phi3.py
│   └── model_types_reference.py
├── notebooks/
│   ├── 01_chapter1_first_generation_phi3.ipynb
│   └── 02_supplementary_bag_of_words.ipynb
├── data/chapter1_concepts.csv
└── outputs/
    ├── bag_of_words_matrix.csv
    ├── bag_of_words_vocabulary.json
    └── bag_of_words_matrix.png
```

## Attribution and references

- Book: *Hands-On Large Language Models*, Jay Alammar and Maarten Grootendorst, O'Reilly, 2024.
- Official code repository: https://github.com/HandsOnLLM/Hands-On-Large-Language-Models
- Official Chapter 1 notebook: https://github.com/HandsOnLLM/Hands-On-Large-Language-Models/blob/main/chapter01/Chapter%201%20-%20Introduction%20to%20Language%20Models.ipynb

The main script is a clean, configurable implementation of the book's short Phi-3 generation workflow. The Bag-of-Words lab is an original supplementary implementation of the chapter's two-sentence illustration. This package is not the authors' original repository.
