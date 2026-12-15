# Chapter 11 — practice exercises (supplemental)

These are original practice tasks based on the chapter topics, not a reproduction of a book exercise section.

1. Compare full BERT fine-tuning, head-only training, and freezing the first 10 encoder layers. Record trainable parameter counts, F1, wall time, and GPU memory.
2. Plot F1 against the number of trainable encoder layers. Explain the compute/performance trade-off.
3. For a two-class dataset, derive the number of unique positive pairs from `n` examples in a class: `n(n-1)/2`. Then count cross-class negative pairs.
4. Run SetFit with 4, 8, and 16 labeled examples per class. Use at least three random seeds and report mean ± standard deviation.
5. Explain why random in-batch negative pairs may be easy negatives and propose a hard-negative mining strategy.
6. Compare MLM masking rates of 10%, 15%, and 20% on a small domain corpus. Inspect masked-token predictions before and after continued pretraining.
7. Implement word-to-subtoken label alignment for a word such as `Maarten -> Ma, ##arte, ##n`. Show why the correct labels are `B-PER, I-PER, I-PER`.
8. Evaluate NER with entity-level precision, recall, and F1. Explain why token accuracy alone can be misleading when `O` dominates.

## Reflection

- What changes when the encoder is frozen?
- Why does SetFit create positive and negative pairs before fine-tuning embeddings?
- Why is MLM a domain-adaptation step rather than the final classification task?
- Why must special tokens be ignored in NER loss?
