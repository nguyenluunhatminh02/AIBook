"""Static validation for Chapter 17 files; no TensorFlow or downloads required."""
from pathlib import Path
import importlib
import py_compile
import sys
import nbformat
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    py_files = list(ROOT.rglob("*.py"))
    for path in py_files:
        py_compile.compile(str(path), doraise=True)
    module_names = [
        "common",
        "lessons.lesson_17_1_autoencoders",
        "lessons.lesson_17_2_conv_recurrent",
        "lessons.lesson_17_3_denoising_sparse",
        "lessons.lesson_17_4_vae",
        "lessons.lesson_17_5_gan_dcgan",
        "lessons.lesson_17_5_gan_variants",
        "lessons.lesson_17_6_ddpm",
        "lessons.lesson_17_7_exercises",
    ]
    for name in module_names:
        importlib.import_module(name)
    notebook_count = 0
    for path in (ROOT / "notebooks").glob("*.ipynb"):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for i, cell in enumerate(notebook.cells):
            if cell.cell_type == "code":
                compile(cell.source, f"{path.name}:cell{i}", "exec")
        notebook_count += 1
    print(f"PASS: {len(py_files)} Python files compiled/imported; {notebook_count} notebooks structurally and syntactically validated.")
    print("TensorFlow training is not part of this static check; install requirements.txt to run neural network experiments.")


if __name__ == "__main__":
    main()
