"""Lab 02 — inspect a SavedModel's signatures, inputs, and outputs."""
import argparse
from pathlib import Path

from common import MODELS_DIR, require_tensorflow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="mnist")
    parser.add_argument("--version", default="1")
    args = parser.parse_args()
    tf = require_tensorflow()
    path = MODELS_DIR / args.model_name / args.version
    if not (path / "saved_model.pb").exists():
        raise SystemExit(f"SavedModel not found: {path}. Run lab 01 first.")
    loaded = tf.saved_model.load(str(path))
    print("Path:", path)
    print("Available signatures:", list(loaded.signatures.keys()))
    for name, fn in loaded.signatures.items():
        print(f"\nSignature: {name}")
        print("Structured inputs:", fn.structured_input_signature)
        print("Structured outputs:", fn.structured_outputs)
    print("\nCLI equivalent:")
    print(f"saved_model_cli show --dir '{path}' --all")


if __name__ == "__main__":
    main()
