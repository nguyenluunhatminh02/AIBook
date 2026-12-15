from __future__ import annotations
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
for name in [
    "01_training_stages.py", "02_sft_data_formatting.py", "03_full_vs_peft.py",
    "04_qlora_memory.py", "05_preference_and_reward_model.py", "06_dpo_math.py",
    "07_generation_evaluation.py",
]:
    print(f"\n{'='*18} {name} {'='*18}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / name)], cwd=ROOT, check=True)
print("\nAll offline labs passed.")
