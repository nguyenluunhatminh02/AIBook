# Chapter 6 — Practice Exercises

These are original practice questions aligned with the chapter topics, not a transcription of copyrighted end-of-chapter text.

1. Write a prompt with persona, instruction, context, format, audience, tone, and data for summarizing a software incident.
2. Create zero-shot, one-shot, and few-shot prompts for classifying support tickets. Compare token budgets and expected trade-offs.
3. Given a fixed logits vector, show how temperature changes entropy, and compare top-k and top-p candidate sets.
4. Build a two-stage prompt chain: extract requirements, then draft a release note. Validate the intermediate JSON.
5. Implement majority voting for five independent answer candidates. Add tie handling and vote-share reporting.
6. Build a tree-search with branching factor 3 and depth 2. Define a transparent scoring function and prune weaker paths.
7. Validate generated JSON for required keys, types, allowed values, and additional properties.
8. Explain the difference between post-generation validation and grammar-constrained decoding.
9. Run the optional Phi-3 lab under two parameter combinations and record changes in output diversity.
10. Design a prompt evaluation table with task success, format validity, factuality, latency, and cost.

## Suggested answer checks
- The prompt must delimit user data from instructions.
- Few-shot examples should be representative, concise, and consistently formatted.
- Greedy decoding is deterministic for fixed model/input settings, while sampling introduces randomness.
- Self-consistency votes on final answers, not on whether hidden reasoning is true.
- A valid JSON document can still contain factually incorrect claims.
