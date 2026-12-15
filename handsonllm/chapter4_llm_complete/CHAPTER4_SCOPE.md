# Chapter 4 scope map

Source-derived chapter organization (from the attached 3rd-edition book and the authors' official Chapter 4 notebook):

1. The Sentiment of Movie Reviews — Rotten Tomatoes, binary positive/negative labels.
2. Text Classification with Representation Models.
   - Model Selection.
   - Using a Task-Specific Model (CardiffNLP sentiment RoBERTa).
   - Classification Tasks That Leverage Embeddings.
   - Supervised Classification (SentenceTransformer embeddings + Logistic Regression).
   - What If We Do Not Have Labeled Data? (zero-shot label embeddings and cosine similarity).
3. Text Classification with Generative Models.
   - Using the Text-to-Text Transfer Transformer (FLAN-T5).
   - ChatGPT for Classification (prompt-based API call).
4. Summary.

Package mapping: notebooks 01–07 and scripts `run_roberta_classifier.py`, `run_embedding_classifier.py`, `run_embedding_zero_shot.py`, `run_flan_t5.py`, and `run_openai_responses.py`.

Supplementary, not a named book section: the tiny synthetic offline CSV and TF-IDF baseline are included only so the package can be smoke-tested without model downloads.
