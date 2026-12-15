"""Compare trainable parameter counts for full tuning and LoRA."""
from __future__ import annotations
import numpy as np
from common import OUTPUT_DIR, write_json

# A linear projection W in R^(d_out x d_in), LoRA uses B @ A with rank r.
def counts(d_in: int, d_out: int, rank: int) -> dict:
    full = d_in * d_out
    lora = rank * d_in + d_out * rank
    return {"d_in": d_in, "d_out": d_out, "rank": rank,
            "full_parameters": full, "lora_parameters": lora,
            "trainable_fraction": lora / full,
            "parameter_reduction_x": full / lora}

results = [counts(4096, 4096, r) for r in (4, 8, 16, 32, 64)]
for r in results:
    print(f"rank={r['rank']:2d}: LoRA params={r['lora_parameters']:,}; "
          f"trainable={100*r['trainable_fraction']:.3f}% of full projection")
# Verify low-rank update shape and scaling.
rng = np.random.default_rng(42)
d_in = d_out = 32
rank = 4
A = rng.normal(0, 0.02, size=(rank, d_in))
B = np.zeros((d_out, rank))
alpha = 8
W = rng.normal(size=(d_out, d_in))
x = rng.normal(size=(d_in,))
base = W @ x
adapted = (W + (alpha / rank) * (B @ A)) @ x
assert np.allclose(base, adapted)  # zero-initialized B leaves initial function unchanged
B = rng.normal(0, 0.02, size=(d_out, rank))
updated = (W + (alpha / rank) * (B @ A)) @ x
print("\nLoRA update shape:", (B @ A).shape, "initial delta max:", float(np.abs(base-adapted).max()))
print("After adapter update, output changed:", not np.allclose(base, updated))
write_json(OUTPUT_DIR / "peft_parameter_counts.json", results)
