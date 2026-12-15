# Chapter 2 — Review and Exercises

Try these before looking at the suggested direction. These are original review prompts aligned to the chapter, not copied book exercises.

## Concept questions

1. Explain the difference between text, tokens, token IDs, and embeddings.
2. Compare word-level, subword-level, character-level, and byte-level tokenization. Give one advantage and one limitation for each.
3. What are BPE and WordPiece trying to achieve? Why can their output differ for the same input?
4. Why do tokenizers have special tokens? Give examples of sequence-boundary and padding roles.
5. Why can two models tokenize the same sentence into different token counts? Discuss method, parameters, vocabulary, and training domain.
6. Why is an embedding table indexed by token IDs? What are its dimensions?
7. Explain how a contextual embedding for “bank” can differ in a financial sentence and a river sentence.
8. Compare token embeddings, sentence embeddings, and document embeddings.
9. Explain Word2Vec skip-gram and the role of negative sampling.
10. Why can playlist co-occurrence be used to learn song embeddings? What does a recommendation score mean?

## Coding exercises

### Exercise A — Tokenizer comparison
Run `python scripts/tokenization_demo.py --hf`. Compare BERT and GPT-2 on English, Vietnamese, code, punctuation, and emoji examples. Record token counts and note where boundaries differ.

### Exercise B — Context changes representation
Run `python scripts/contextual_embeddings.py`. Locate the token `bank` in both sentences and compare its contextual vectors. Use cosine similarity to quantify the difference.

### Exercise C — Sentence vector baseline
In Notebook 04, compare mean Word2Vec sentence vectors with `all-mpnet-base-v2`. Explain why pooling static word vectors is a weaker sentence representation.

### Exercise D — Recommendation
In Notebook 03, change the query song ID. Try different `vector_size` (and `seed`) parameters in `train_playlist_word2vec` — `window` is fixed at 4 inside the function, so it is not exposed as an argument. Observe how recommendations change. A small synthetic dataset is useful for code mechanics only; do not treat its scores as production recommendation quality.

## Suggested answers (brief)

- Token IDs are integer vocabulary indices; embeddings are learned dense vectors looked up or computed from those IDs.
- Subword tokenization reuses common pieces to handle rare forms without a vocabulary containing every complete word.
- Contextual embeddings are sequence-conditioned; static word embeddings do not vary by sentence context.
- A sentence embedding compresses the full sentence into one vector, trading away token-level detail.
- Word2Vec learns vectors from neighboring-token context; negative sampling creates contrastive noise pairs to train the model efficiently.
- In playlist recommendation, songs sharing similar playlist contexts can become neighbors in the learned vector space; cosine similarity ranks these neighbors.
