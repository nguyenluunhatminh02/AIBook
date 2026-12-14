#!/usr/bin/env python3
"""Run all offline Chapter 5 experiments. California Housing (Exercise 11) is optional."""
from pathlib import Path
import subprocess, sys
ROOT=Path(__file__).resolve().parent
scripts=[
 "lesson_5_1_linear_svm.py",
 "lesson_5_2_hard_soft_margin.py",
 "lesson_5_3_nonlinear_svm.py",
 "lesson_5_4_svm_regression.py",
 "lesson_5_5_under_the_hood.py",
 "lesson_5_6_exercises.py",
]
for script in scripts:
    print(f"\n===== {script} =====", flush=True)
    subprocess.run([sys.executable, str(ROOT/"lessons"/script)], check=True, cwd=ROOT)
print("\nAll offline Chapter 5 experiments completed.")
