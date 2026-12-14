"""Lab 17 — Keras Tuner worker entry point for distributed hyperparameter search.

Set KERASTUNER_TUNER_ID, KERASTUNER_ORACLE_IP, and
KERASTUNER_ORACLE_PORT on each participating machine before launching.
"""
import os

from common import load_mnist, require_tensorflow, seed_everything


def main():
    missing = [key for key in ("KERASTUNER_TUNER_ID", "KERASTUNER_ORACLE_IP", "KERASTUNER_ORACLE_PORT")
               if not os.environ.get(key)]
    if missing:
        raise SystemExit("Missing distributed Keras Tuner environment variables: " + ", ".join(missing))
    try:
        import keras_tuner as kt
    except ImportError as exc:
        raise SystemExit("Install optional tuning dependency: pip install -r requirements-tuning.txt") from exc
    tf = require_tensorflow()
    seed_everything(42)
    (x_train, y_train), (x_test, y_test) = load_mnist(sample_size=12000)

    def build_model(hp):
        model = tf.keras.Sequential([
            tf.keras.Input(shape=(28, 28, 1)),
            tf.keras.layers.Rescaling(1.0 / 255.0),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(hp.Int("hidden_units", 64, 256, step=64), activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ])
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=hp.Float("learning_rate", 1e-4, 1e-2, sampling="log"))
        model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    tuner = kt.RandomSearch(build_model, objective="val_accuracy", max_trials=8,
                            directory="outputs/keras_tuner", project_name="mnist_distributed")
    tuner.search(x_train, y_train, validation_data=(x_test, y_test), epochs=3, batch_size=128)
    print("Best hyperparameters:", tuner.get_best_hyperparameters(1)[0].values)


if __name__ == "__main__":
    main()
