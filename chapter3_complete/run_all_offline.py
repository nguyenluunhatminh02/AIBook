from __future__ import annotations
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    ROOT / "lessons/lesson_3_1_binary/lesson_3_1_binary.py",
    ROOT / "lessons/lesson_3_2_performance/lesson_3_2_performance_measures.py",
    ROOT / "lessons/lesson_3_3_multiclass/lesson_3_3_multiclass_error_analysis.py",
    ROOT / "lessons/lesson_3_4_multilabel_multioutput/lesson_3_4_multilabel_multioutput.py",
    ROOT / "lessons/lesson_3_5_exercises/lesson_3_5_chapter_exercises.py",
]
for script in SCRIPTS:
    print("\n" + "="*80 + "\nRUNNING " + str(script.relative_to(ROOT)) + "\n" + "="*80, flush=True)
    subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)
print("\nAll offline lessons completed successfully.")
