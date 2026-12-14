"""Lab 01 — train a compact MNIST classifier and export versioned SavedModels."""
import argparse
from pathlib import Path

from common import (ARTIFACTS, MODELS_DIR, build_mnist_model, export_saved_model,
                    load_mnist, require_tensorflow, save_json, seed_everything)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="mnist")
    parser.add_argument("--version", default="1")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--sample-size", type=int, default=12000,
                        help="Training subset size for a quick local run; 0 means full set")
    parser.add_argument("--hidden-units", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tf = require_tensorflow()
    seed_everything(args.seed)
    sample_size = None if args.sample_size <= 0 else args.sample_size
    (x_train, y_train), (x_test, y_test) = load_mnist(sample_size, args.seed)
    model = build_mnist_model(args.hidden_units, args.learning_rate)
    model.summary()
    history = model.fit(x_train, y_train, epochs=args.epochs, batch_size=128,
                        validation_split=0.1, verbose=2)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

    model_name = args.model_name
    version = str(args.version)
    version_path = MODELS_DIR / model_name / version
    version_path.parent.mkdir(parents=True, exist_ok=True)
    if version_path.exists():
        raise SystemExit(f"Refusing to overwrite existing version: {version_path}")
    export_saved_model(model, version_path)

    keras_path = ARTIFACTS / f"{model_name}_v{version}.keras"
    model.save(keras_path)
    metadata = {
        "model_name": model_name,
        "version": version,
        "saved_model_path": str(version_path),
        "keras_model_path": str(keras_path),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "epochs": args.epochs,
        "sample_size": sample_size or len(x_train),
        "hidden_units": args.hidden_units,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "tensorflow_version": tf.__version__,
        "last_train_accuracy": float(history.history["accuracy"][-1]),
        "last_val_accuracy": float(history.history["val_accuracy"][-1]),
    }
    save_json(ARTIFACTS / f"{model_name}_v{version}.json", metadata)
    print("SavedModel:", version_path)
    print("Keras model:", keras_path)
    print(f"Test accuracy: {test_accuracy:.4f}")
    print("Next: docker compose up -d")


if __name__ == "__main__":
    main()
