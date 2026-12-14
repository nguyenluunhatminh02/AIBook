"""Lab 18 — optional quantization-aware training (requires tfmot compatibility)."""
from pathlib import Path

from common import ARTIFACTS, build_mnist_model, load_mnist, require_tensorflow, seed_everything


def main():
    try:
        import tensorflow_model_optimization as tfmot
    except ImportError as exc:
        raise SystemExit("Install optional dependency: pip install -r requirements-qat.txt") from exc
    tf = require_tensorflow()
    seed_everything(42)
    (x_train, y_train), (x_test, y_test) = load_mnist(sample_size=12000)
    base_model = build_mnist_model()
    base_model.fit(x_train, y_train, epochs=2, batch_size=128, validation_split=0.1, verbose=2)
    try:
        qat_model = tfmot.quantization.keras.quantize_model(base_model)
    except Exception as exc:
        raise SystemExit(
            "The installed TensorFlow/Keras and tensorflow-model-optimization versions "
            "are not compatible. Use a mutually supported TensorFlow/Keras 2 environment. "
            f"Details: {type(exc).__name__}: {exc}"
        ) from exc
    qat_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    qat_model.fit(x_train, y_train, epochs=2, batch_size=128, validation_split=0.1, verbose=2)
    loss, accuracy = qat_model.evaluate(x_test, y_test, verbose=0)
    out = ARTIFACTS / "mnist_qat.keras"
    out.parent.mkdir(parents=True, exist_ok=True)
    qat_model.save(out)
    print(f"QAT test accuracy: {accuracy:.4f}; saved: {out}")


if __name__ == "__main__":
    main()
