"""Compute and optimize a tiny DPO objective from synthetic log probabilities."""
from __future__ import annotations
import numpy as np
from common import DATA_DIR, OUTPUT_DIR, read_jsonl, write_json

rows = read_jsonl(DATA_DIR / "preference_pairs.jsonl")
# Each row has fixed reference-policy log probabilities used to illustrate the objective.
policy_chosen = np.array([r["policy_logp_chosen_init"] for r in rows], dtype=float)
policy_rejected = np.array([r["policy_logp_rejected_init"] for r in rows], dtype=float)
ref_chosen = np.array([r["reference_logp_chosen"] for r in rows], dtype=float)
ref_rejected = np.array([r["reference_logp_rejected"] for r in rows], dtype=float)
beta = 0.1
# Single scalar offset theta increases chosen-vs-rejected policy log-ratio.
theta = 0.0
history = []
for step in range(301):
    pi_logratio = (policy_chosen + theta) - policy_rejected
    ref_logratio = ref_chosen - ref_rejected
    z = beta * (pi_logratio - ref_logratio)
    # DPO loss = -log sigmoid(z) = softplus(-z)
    loss = np.logaddexp(0.0, -z)
    grad = -beta / (1.0 + np.exp(np.clip(z, -40, 40)))
    g = float(np.mean(grad))
    if step < 300:
        theta -= 0.8 * g
    if step % 30 == 0 or step == 300:
        history.append({"step": step, "mean_dpo_loss": float(np.mean(loss)), "theta": float(theta), "mean_logit": float(np.mean(z))})
        print(f"step={step:3d} mean_DPO_loss={np.mean(loss):.4f} theta={theta:.4f}")
write_json(OUTPUT_DIR / "dpo_toy_training.json", {"beta": beta, "theta": theta, "history": history, "note": "Scalar illustrative optimization over synthetic log probabilities; not LLM training."})
