# Chapter 4 — Supplementary Practice Exercises

These exercises were written for this code package; they are not presented as verbatim end-of-chapter exercises from the book.

1. Explain the difference between a task-specific representation model and a general-purpose embedding model.
2. Use the pretrained sentiment model on 20 manually written reviews. Inspect negative, neutral, and positive scores. How does the notebook map three scores to binary labels?
3. Train Logistic Regression on frozen sentence embeddings. Compare it with the supplementary TF-IDF baseline.
4. Replace class-centroid vectors with label-description embeddings. Explain why the prototype and zero-shot approaches use different information.
5. Try 3 different natural-language label descriptions and record how predictions change.
6. Run FLAN-T5 on 10 reviews. Record ambiguous outputs rather than silently converting them.
7. Create a strict output parser for the hosted model and test it with malformed responses.
8. Write a short data-governance note: what review text may be sent to a hosted API, and what should stay local?

## Expected outputs

- A metrics table with accuracy, precision, recall and F1.
- A confusion matrix for each method.
- A brief comparison of latency, resource requirements and data privacy.
