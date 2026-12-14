"""17.1 Efficient representations, undercomplete/stacked autoencoders,
weight tying, and unsupervised pretraining.

Run from chapter17_complete/: python lessons/lesson_17_1_autoencoders.py
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from common import OUTPUTS, get_tf, load_fashion_mnist, plot_image_grid, save_history, set_seed


def build_stacked_autoencoder(coding_dim=30):
    tf = get_tf()
    inputs = tf.keras.layers.Input(shape=(28, 28), name="image")
    x = tf.keras.layers.Flatten()(inputs)
    x = tf.keras.layers.Dense(100, activation="relu", name="enc_dense_1")(x)
    codings = tf.keras.layers.Dense(coding_dim, activation="relu", name="codings")(x)
    x = tf.keras.layers.Dense(100, activation="relu", name="dec_dense_1")(codings)
    x = tf.keras.layers.Dense(784, activation="sigmoid")(x)
    outputs = tf.keras.layers.Reshape((28, 28))(x)
    autoencoder = tf.keras.Model(inputs, outputs, name="stacked_autoencoder")
    encoder = tf.keras.Model(inputs, codings, name="encoder")
    return autoencoder, encoder


def build_linear_autoencoder(input_dim=64, coding_dim=10):
    """Linear undercomplete AE; for centered data its subspace is PCA-like."""
    tf = get_tf()
    inputs = tf.keras.layers.Input(shape=(input_dim,))
    code = tf.keras.layers.Dense(coding_dim, use_bias=False, name="linear_code")(inputs)
    reconstruction = tf.keras.layers.Dense(input_dim, use_bias=False, name="linear_reconstruction")(code)
    return tf.keras.Model(inputs, reconstruction), tf.keras.Model(inputs, code)


def build_tied_autoencoder(coding_dim=30):
    """Symmetric dense AE whose decoder kernels reuse transposed encoder kernels."""
    tf = get_tf()

    @tf.keras.utils.register_keras_serializable(package="Chapter17")
    class DenseTranspose(tf.keras.layers.Layer):
        def __init__(self, tied_to, activation=None, **kwargs):
            super().__init__(**kwargs)
            self.tied_to = tied_to
            self.activation = tf.keras.activations.get(activation)

        def build(self, input_shape):
            if not self.tied_to.built:
                raise ValueError("The encoder Dense layer must be built before its tied decoder layer.")
            input_dim = int(self.tied_to.kernel.shape[0])
            self.bias = self.add_weight(name="bias", shape=(input_dim,), initializer="zeros")
            super().build(input_shape)

        def call(self, inputs):
            z = tf.matmul(inputs, self.tied_to.kernel, transpose_b=True) + self.bias
            return self.activation(z) if self.activation is not None else z

        def get_config(self):
            config = super().get_config()
            config.update({"activation": tf.keras.activations.serialize(self.activation)})
            return config

    inputs = tf.keras.layers.Input(shape=(28, 28))
    flat = tf.keras.layers.Flatten()(inputs)
    dense1 = tf.keras.layers.Dense(100, activation="relu", name="tied_enc_1")
    dense2 = tf.keras.layers.Dense(coding_dim, activation="relu", name="tied_enc_2")
    z = dense2(dense1(flat))  # build both encoder layers first
    x = DenseTranspose(dense2, activation="relu")(z)
    x = DenseTranspose(dense1)(x)
    outputs = tf.keras.layers.Reshape((28, 28))(x)
    return tf.keras.Model(inputs, outputs, name="tied_autoencoder")




def run_linear_autoencoder_demo(coding_dim=10, epochs=20, seed=42):
    """Compare a linear undercomplete AE with PCA on centered tabular image features."""
    tf = get_tf(); set_seed(seed)
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.metrics import mean_squared_error
    digits = load_digits()
    X = digits.data.astype("float32")
    X_train, X_test = train_test_split(X, test_size=0.2, random_state=seed)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype("float32")
    X_test = scaler.transform(X_test).astype("float32")
    ae, encoder = build_linear_autoencoder(input_dim=X_train.shape[1], coding_dim=coding_dim)
    ae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-2), loss="mse")
    hist = ae.fit(X_train, X_train, epochs=epochs, batch_size=128, validation_split=0.1, verbose=2)
    ae_recon = ae.predict(X_test, verbose=0)
    pca = PCA(n_components=coding_dim, random_state=seed)
    pca.fit(X_train)
    pca_recon = pca.inverse_transform(pca.transform(X_test))
    result = {
        "coding_dim": int(coding_dim),
        "linear_ae_test_mse": float(mean_squared_error(X_test, ae_recon)),
        "pca_test_mse": float(mean_squared_error(X_test, pca_recon)),
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        "final_val_loss": float(hist.history["val_loss"][-1]),
    }
    from common import save_json
    save_json(result, OUTPUTS / "17_1_linear_ae_vs_pca.json")
    print(result)
    return ae, encoder, pca, result


def train_layerwise_autoencoders(x_train, x_valid, first_coding_dim=100, second_coding_dim=30, epochs=3, batch_size=128):
    """Greedy layerwise training: pretrain 784->100 and then 100->30 AEs.

    Returns the two shallow AEs and a combined encoder. This mirrors the
    layerwise pretraining procedure described in the chapter.
    """
    tf = get_tf()
    x_train_flat = x_train.reshape(len(x_train), -1).astype("float32")
    x_valid_flat = x_valid.reshape(len(x_valid), -1).astype("float32")
    inp1 = tf.keras.layers.Input(shape=(x_train_flat.shape[1],))
    code1_layer = tf.keras.layers.Dense(first_coding_dim, activation="relu", name="layerwise_code_1")
    recon1 = tf.keras.layers.Dense(x_train_flat.shape[1], activation="sigmoid")(code1_layer(inp1))
    ae1 = tf.keras.Model(inp1, recon1, name="first_shallow_autoencoder")
    ae1.compile(optimizer="nadam", loss="mse")
    ae1.fit(x_train_flat, x_train_flat, epochs=epochs, batch_size=batch_size,
            validation_data=(x_valid_flat, x_valid_flat), verbose=2)
    z_train = tf.keras.Model(inp1, code1_layer.output).predict(x_train_flat, batch_size=batch_size, verbose=0)
    z_valid = tf.keras.Model(inp1, code1_layer.output).predict(x_valid_flat, batch_size=batch_size, verbose=0)

    inp2 = tf.keras.layers.Input(shape=(first_coding_dim,))
    code2_layer = tf.keras.layers.Dense(second_coding_dim, activation="relu", name="layerwise_code_2")
    recon2 = tf.keras.layers.Dense(first_coding_dim, activation="sigmoid")(code2_layer(inp2))
    ae2 = tf.keras.Model(inp2, recon2, name="second_shallow_autoencoder")
    ae2.compile(optimizer="nadam", loss="mse")
    ae2.fit(z_train, z_train, epochs=epochs, batch_size=batch_size,
            validation_data=(z_valid, z_valid), verbose=2)
    code1 = tf.keras.Model(inp1, code1_layer.output)
    code2 = tf.keras.Model(inp2, code2_layer.output)
    full_input = tf.keras.layers.Input(shape=(x_train_flat.shape[1],))
    stacked_code = code2(code1(full_input))
    stacked_encoder = tf.keras.Model(full_input, stacked_code, name="greedy_pretrained_encoder")
    return ae1, ae2, stacked_encoder


def run(train_limit=12000, epochs=5, batch_size=128, seed=42):
    tf = get_tf(); set_seed(seed)
    (x_train, _), (x_test, _) = load_fashion_mnist(train_limit, 2000)
    ae, encoder = build_stacked_autoencoder(30)
    ae.compile(optimizer="nadam", loss="mse")
    history = ae.fit(x_train, x_train, epochs=epochs, batch_size=batch_size,
                     validation_split=0.1, verbose=2)
    reconstructed = ae.predict(x_test[:20], verbose=0)
    codings = encoder.predict(x_test[:1000], verbose=0)
    plot_image_grid(x_test[:10], OUTPUTS / "17_1_original.png", "Original Fashion-MNIST")
    plot_image_grid(reconstructed[:10], OUTPUTS / "17_1_reconstructions.png", "Stacked AE reconstructions")
    save_history(history, OUTPUTS / "17_1_history.json")
    tied = build_tied_autoencoder(30)
    tied.compile(optimizer="nadam", loss="mse")
    summary = {
        "train_samples": int(len(x_train)), "test_samples": int(len(x_test)),
        "coding_shape": list(codings.shape), "plain_params": int(ae.count_params()),
        "tied_params": int(tied.count_params()),
        "final_train_loss": float(history.history["loss"][-1]),
        "final_val_loss": float(history.history["val_loss"][-1]),
    }
    save_history(history, OUTPUTS / "17_1_history.json")
    from common import save_json
    save_json(summary, OUTPUTS / "17_1_metrics.json")
    print(summary)
    return ae, encoder


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train-limit", type=int, default=12000)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    args = p.parse_args()
    run(args.train_limit, args.epochs, args.batch_size)
