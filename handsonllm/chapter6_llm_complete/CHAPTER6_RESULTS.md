# Chapter 6 — Validation Results

## Offline validation

- All 10 Python files in `scripts/` passed compilation.
- `run_all_offline.py` completed all 7 offline lesson scripts successfully.
- 7 source Jupyter notebooks were executed individually and written to `notebooks/executed/`.
- Output validation accepted the well-formed sample and rejected the deliberately malformed sample (unexpected key, unsupported label, invalid confidence, wrong field type).
- Temperature, top-k, and top-p distributions were generated from a fixed illustrative logits vector.

## Important scope notes

- The probability vector in the decoding lab is synthetic and is not produced by a trained LLM.
- Prompt-construction labs construct prompts but do not invoke an LLM.
- The chain-prompt, self-consistency, and tree-style offline examples use deterministic teaching fixtures. They demonstrate orchestration and validation, not model reasoning quality.
- The Phi-3 integration is optional. It was not run in this environment because model weights were not downloaded and pretrained-model dependencies/hardware were not verified.
- No external API calls or paid services are needed for the default offline labs.

## Recommended runtime check on the learner's machine

Install `requirements-llm.txt`, confirm RAM/VRAM, and run `scripts/08_phi3_generation.py` with a short prompt. Model downloads can be several gigabytes depending on the checkpoint and cache state.
