"""Estimate weight storage under different precisions (theoretical, not VRAM use)."""
from __future__ import annotations
from common import OUTPUT_DIR, write_json

params = 1.1e9
formats = [
    ("FP32", 32, 0),
    ("FP16/BF16", 16, 0),
    ("INT8", 8, 0),
    ("4-bit", 4, 0),
]
rows = []
for name, bits, _ in formats:
    gb = params * bits / 8 / 1e9
    rows.append({"format": name, "bits_per_parameter": bits, "weight_storage_GB_decimal": gb})
    print(f"{name:10s}: {gb:.3f} GB raw weight storage for 1.1B parameters")
print("\nImportant: this estimates model weights only. Training also needs activations, gradients/adapter weights, optimizer state, temporary buffers, and runtime overhead.")
write_json(OUTPUT_DIR / "quantization_memory_estimates.json", rows)
