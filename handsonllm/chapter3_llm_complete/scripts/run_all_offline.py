#!/usr/bin/env python3
"""Run the offline Chapter 3 labs in order. Phi-3 weights are not downloaded."""
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    "01_autoregressive_generation.py",
    "02_forward_pass_and_lm_head.py",
    "03_decoding_strategies.py",
    "04_attention_mechanics.py",
    "05_kv_cache_demo.py",
    "06_attention_architecture_improvements.py",
    "07_chapter3_review.py",
]
for script in SCRIPTS:
    print(f"\n{'='*18} {script} {'='*18}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=True)
print("\nAll offline Chapter 3 labs completed.")
