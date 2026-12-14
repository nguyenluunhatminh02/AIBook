"""17.3 Denoising and sparse autoencoders."""
from __future__ import annotations
import argparse
import numpy as np
from common import OUTPUTS, get_tf, load_fashion_mnist, plot_image_grid, save_history, set_seed


def build_denoising_autoencoder(noise_type="dropout", coding_dim=30):
    tf = get_tf()
    inp = tf.keras.layers.Input(shape=(28, 28), name="clean_image")
    if noise_type == "dropout":
        x = tf.keras.layers.Flatten()(inp)
        x = tf.keras.layers.Dropout(0.5)(x)
    elif noise_type == "gaussian":
        x = tf.keras.layers.GaussianNoise(0.25)(inp)
        x = tf.keras.layers.Flatten()(x)
    else:
        raise ValueError("noise_type must be dropout or gaussian")
    x = tf.keras.layers.Dense(100, activation="relu")(x)
    code = tf.keras.layers.Dense(coding_dim, activation="relu", name="codings")(x)
    x = tf.keras.layers.Dense(100, activation="relu")(code)
    x = tf.keras.layers.Dense(784, activation="sigmoid")(x)
    out = tf.keras.layers.Reshape((28, 28))(x)
    return tf.keras.Model(inp, out, name=f"denoising_ae_{noise_type}")


def build_sparse_l1_autoencoder(coding_dim=300, l1_weight=1e-4):
    tf = get_tf()
    encoder = tf.keras.Sequential([
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dense(coding_dim, activation="sigmoid", name="sparse_codings"),
        tf.keras.layers.ActivityRegularization(l1=l1_weight),
    ], name="sparse_encoder")
    decoder = tf.keras.Sequential([
        tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dense(784, activation="sigmoid"),
        tf.keras.layers.Reshape((28, 28)),
    ], name="sparse_decoder")
    inputs = tf.keras.layers.Input(shape=(28, 28))
    return tf.keras.Model(inputs, decoder(encoder(inputs)), name="sparse_l1_autoencoder"), encoder


def build_sparse_kl_autoencoder(coding_dim=300, target_sparsity=0.1, sparsity_weight=5e-3):
    tf = get_tf()
    @tf.keras.utils.register_keras_serializable(package="Chapter17")
    class KLDivergenceRegularizer(tf.keras.regularizers.Regularizer):
        def __init__(self, weight, target):
            self.weight, self.target = float(weight), float(target)
        def __call__(self, activations):
            eps = tf.keras.backend.epsilon()
            q = tf.clip_by_value(tf.reduce_mean(activations, axis=0), eps, 1 - eps)
            p = tf.cast(self.target, q.dtype)
            kl = p * tf.math.log(p / q) + (1 - p) * tf.math.log((1 - p) / (1 - q))
            return self.weight * tf.reduce_sum(kl)
        def get_config(self):
            return {"weight": self.weight, "target": self.target}
    reg = KLDivergenceRegularizer(sparsity_weight, target_sparsity)
    encoder = tf.keras.Sequential([
        tf.keras.layers.Flatten(), tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dense(coding_dim, activation="sigmoid", activity_regularizer=reg, name="kl_sparse_codings")
    ])
    decoder = tf.keras.Sequential([
        tf.keras.layers.Dense(100, activation="relu"), tf.keras.layers.Dense(784, activation="sigmoid"),
        tf.keras.layers.Reshape((28, 28))
    ])
    inputs = tf.keras.layers.Input(shape=(28, 28))
    return tf.keras.Model(inputs, decoder(encoder(inputs))), encoder


def run(train_limit=12000, epochs=5, batch_size=128, noise_type="dropout", seed=42):
    tf = get_tf(); set_seed(seed)
    (x_train, _), (x_test, _) = load_fashion_mnist(train_limit, 1000)
    model = build_denoising_autoencoder(noise_type)
    model.compile(optimizer="nadam", loss="mse")
    history = model.fit(x_train, x_train, epochs=epochs, batch_size=batch_size,
                        validation_split=0.1, verbose=2)
    # Explicit corrupted inputs for visualization. Dropout is active only during training,
    # so use Gaussian corruption for a stable visible test pair here.
    rng = np.random.default_rng(seed)
    if noise_type == "dropout":
        noisy = x_test[:12] * (rng.random(x_test[:12].shape) >= 0.5).astype("float32")
    else:
        noisy = np.clip(x_test[:12] + rng.normal(0, 0.25, x_test[:12].shape), 0, 1)
    recon = model.predict(noisy, verbose=0)
    plot_image_grid(noisy, OUTPUTS / "17_3_noisy_inputs.png", "Noisy inputs")
    plot_image_grid(recon, OUTPUTS / "17_3_denoised_outputs.png", "Denoising autoencoder outputs")
    save_history(history, OUTPUTS / "17_3_denoising_history.json")
    sparse, encoder = build_sparse_kl_autoencoder()
    sparse.compile(optimizer="nadam", loss="mse")
    hs = sparse.fit(x_train, x_train, epochs=epochs, batch_size=batch_size, validation_split=0.1, verbose=2)
    activations = encoder.predict(x_test[:1000], verbose=0)
    sparsity = float(np.mean(activations < 0.05))
    save_history(hs, OUTPUTS / "17_3_sparse_history.json")
    print({"denoising_final_val_loss": float(history.history["val_loss"][-1]), "sparse_val_loss": float(hs.history["val_loss"][-1]), "coding_fraction_below_0.05": sparsity})
    return model, sparse


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--train-limit", type=int, default=12000); p.add_argument("--epochs", type=int, default=5); p.add_argument("--noise-type", choices=["dropout", "gaussian"], default="dropout")
    a = p.parse_args(); run(a.train_limit, a.epochs, noise_type=a.noise_type)
