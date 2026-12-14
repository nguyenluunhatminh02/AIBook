#!/usr/bin/env python3
"""Run every Chapter 4 lesson script in order."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    ROOT / "lessons/lesson_4_1/lesson_4_1_linear_regression.py",
    ROOT / "lessons/lesson_4_2_gradient_descent/lesson_4_2_gradient_descent.py",
    ROOT / "lessons/lesson_4_3_polynomial_learning_curves/lesson_4_3_polynomial_learning_curves.py",
    ROOT / "lessons/lesson_4_4_regularization/lesson_4_4_regularization.py",
    ROOT / "lessons/lesson_4_5_early_stopping_bias_variance/lesson_4_5_early_stopping_bias_variance.py",
    ROOT / "lessons/lesson_4_6_logistic_regression/lesson_4_6_logistic_regression.py",
    ROOT / "lessons/lesson_4_7_softmax_regression/lesson_4_7_softmax_regression.py",
]

for index, script in enumerate(SCRIPTS, start=1):
    print(f"\n{'=' * 72}\n[{index}/{len(SCRIPTS)}] {script.name}\n{'=' * 72}", flush=True)
    subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)
print("\nAll Chapter 4 lesson scripts completed successfully.")
