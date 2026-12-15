# Chapter 10 Scope — Creating Text Embedding Models

This package follows the Chapter 10 content inspected in the supplied PDF:

1. Embedding models and the role of dense sentence/document representations.
2. Contrastive learning: similar texts should be close in embedding space, dissimilar texts farther apart.
3. Generating contrastive examples from NLI, including entailment, neutral, and contradiction labels.
4. Training an embedding model and evaluating semantic similarity on STS-B.
5. Loss functions: introductory SoftmaxLoss, CosineSimilarityLoss, and Multiple Negatives Ranking (MNR) Loss.
6. Fine-tuning an embedding model with supervised data.
7. Augmented SBERT: a cross-encoder teacher creates silver labels to augment a small gold dataset for a bi-encoder.
8. Unsupervised embedding learning with TSDAE.
9. Domain adaptation using an unsupervised target-domain corpus, followed by optional supervised fine-tuning.

The offline tiny bi-encoder is an additional educational implementation used to inspect tensors and training mechanics. It is not the BERT/SBERT model used in the book. The synthetic CSV corpus is for code validation only. Real data/model paths are optional and separated in the scripts.
