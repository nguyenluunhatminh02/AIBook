"""Lab 14 — Vertex AI custom training entry point.

Vertex AI supplies AIP_MODEL_DIR, AIP_CHECKPOINT_DIR, and
AIP_TENSORBOARD_LOG_DIR environment variables for artifact output.
"""
import argparse
import os
from pathlib import Path

from common import build_mnist_model, load_mnist, require_tensorflow, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--sample-size", type=int, default=12000)
    parser.add_argument("--hidden-units", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--optimizer", default="adam")
    args = parser.parse_args()
    tf = require_tensorflow()
    seed_everything(42)
    (x_train, y_train), (x_test, y_test) = load_mnist(args.sample_size)
    model = build_mnist_model(args.hidden_units, args.learning_rate, args.optimizer)
    log_dir = os.environ.get("AIP_TENSORBOARD_LOG_DIR", "outputs/vertex_tensorboard")
    checkpoint_dir = os.environ.get("AIP_CHECKPOINT_DIR", "outputs/vertex_checkpoints")
    tf.io.gfile.makedirs(log_dir)
    tf.io.gfile.makedirs(checkpoint_dir)
    callbacks = [
        tf.keras.callbacks.TensorBoard(log_dir=log_dir),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, "checkpoint.weights.h5"),
            save_weights_only=True, save_best_only=True, monitor="val_accuracy"),
    ]
    history = model.fit(x_train, y_train, epochs=args.epochs, batch_size=128,
                        validation_data=(x_test, y_test), callbacks=callbacks, verbose=2)
    # Vertex AI Hyperparameter Tuning reads the metric reported by this helper.
    try:
        import hypertune
        hypertune.HyperTune().report_hyperparameter_tuning_metric(
            hyperparameter_metric_tag="accuracy",
            metric_value=float(max(history.history["val_accuracy"])),
            global_step=int(model.optimizer.iterations.numpy()),
        )
    except ImportError:
        print("hypertune package unavailable; skipping HPT metric reporting (normal for local runs).")
    model_dir = os.environ.get("AIP_MODEL_DIR", "artifacts/vertex_model")
    # A version subdirectory gives a predictable SavedModel location.
    export_dir = os.path.join(model_dir, "1")
    tf.io.gfile.makedirs(export_dir)

    @tf.function(input_signature=[tf.TensorSpec([None, 28, 28, 1], tf.float32, name="inputs")])
    def serving_default(inputs):
        return {"outputs": model(inputs, training=False)}

    tf.saved_model.save(model, export_dir, signatures={"serving_default": serving_default})
    print("Exported model to:", export_dir)


if __name__ == "__main__":
    main()
