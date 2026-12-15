# Chapter 3 — Review and Practice Exercises

These are original practice questions based on the chapter's topics, not a reproduction of the book's text.

## Concept questions

1. Why is a decoder-only text-generation model called autoregressive?
2. Name the three major parts in the forward pass described in the chapter.
3. What does the LM head produce, and why is it called a head?
4. Why does a model process earlier token positions when only the last position is used to choose the next token?
5. Explain the roles of queries, keys, and values in self-attention.
6. Why does a causal mask prevent a position from attending to future tokens?
7. What is model context length? What is not the same as the number of tokens generated in one call?
8. Explain why a KV cache can reduce repeated work during autoregressive decoding.
9. Compare MHA, MQA, and GQA in terms of how K/V heads are shared.
10. What trade-off does local/sliding-window attention introduce?
11. What problem does FlashAttention target? Why is it described as IO-aware?
12. What does RoPE add to the attention calculation?

## Coding exercises

1. Change `n_heads` in `TinyCausalLM` while keeping `d_model` divisible by it. Record Q/K/V tensor shapes.
2. Plot the causal mask for sequence lengths 8, 32, and 64. Count how many query-key pairs remain active under a sliding window of 8.
3. Compare greedy, temperature, top-k, and top-p distributions using `src/decoding.py`.
4. Verify full-sequence and cached incremental logits match for prompt lengths 4, 8, 16, and 32. Report the maximum absolute numerical difference.
5. Change the number of KV heads while holding query heads fixed at 8. Explain memory-sharing differences for MHA, GQA, and MQA.
6. Apply RoPE at different token positions and inspect how the rotated query/key vectors change. Confirm that the simple rotation preserves vector norms.
7. Run `scripts/generate_phi3.py` if the optional dependencies and compute resources are available. Compare greedy generation (`do_sample=False`) with a sampling configuration in your own experiment.

## Suggested answers / checks

- Q1: the model predicts the next token and then feeds its own prediction back as part of the next input.
- Q2: tokenizer, stack of Transformer blocks, LM head.
- Q3: a vocabulary-sized vector of scores (logits) for candidate next tokens.
- Q4: prior-position states provide context through attention and the cached K/V matrices.
- Q5: Q is the current position's query; K is compared for relevance; V carries information to be combined according to the relevance weights.
- Q6: without causal masking, training/inference at a position could use future tokens that are unavailable at generation time.
- Q7: the maximum input sequence length the model can process in a context; it is not simply a promise about how many new tokens a call will generate.
- Q8: previously computed keys and values are reused instead of recomputing all previous positions at each next-token step.
- Q9: MHA has a distinct K/V head per query head; MQA shares one K/V head across query heads; GQA shares K/V within groups.
- Q10: lower attention computation/memory for long sequences, but each query sees less history.
- Q11: it reduces data movement between GPU memory levels while calculating attention; performance depends on hardware and kernels.
- Q12: positional information is applied to query/key vectors in attention so the operation captures position relationships.
