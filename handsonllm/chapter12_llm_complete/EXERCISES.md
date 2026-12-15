# Chapter 12 — Supplementary Practice Exercises

The supplied Chapter 12 material is organized around SFT, PEFT/LoRA/QLoRA, generative-model evaluation, reward models, PPO, and DPO. The items below are additional learning exercises written for this package, not a transcription of a numbered exercise list from the book.

1. Format three system/user/assistant messages using the TinyLlama chat markers. Which spans should contribute to the assistant next-token loss?
2. For a 4096 × 4096 projection, calculate the trainable parameter count for LoRA ranks 4, 8, 16, and 64. Compare each with full fine-tuning.
3. Explain why a 4-bit weight-storage estimate is not the same as peak training VRAM.
4. For each preference pair, compute the reward margin `r_chosen - r_rejected`. What does a negative margin mean?
5. Write the DPO logit using policy and reference log-probabilities. What is the effect of increasing beta?
6. Compare PPO-style reward-model-based preference optimization with DPO's reference-policy comparison.
7. Give one limitation of perplexity and one limitation of ROUGE when evaluating instruction-following responses.
8. Design a human evaluation rubric for helpfulness, correctness, instruction following, clarity, and safety.

## Verification targets

- Prompt tokens are ignored in the assistant-only toy loss mask (`-100`).
- LoRA trainable parameter count is `r * (d_in + d_out)` for one targeted projection.
- The reward-model pairwise loss decreases on the synthetic preference dataset.
- The toy DPO loss decreases as the policy's chosen-vs-rejected log-ratio shifts in the preferred direction.
- Explain explicitly why these synthetic demonstrations are not evidence of real LLM training quality.
