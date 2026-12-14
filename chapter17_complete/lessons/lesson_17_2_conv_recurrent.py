"""17.2 Convolutional and recurrent autoencoders."""
from __future__ import annotations
import argparse
import numpy as np
from common import OUTPUTS, get_tf, load_fashion_mnist, plot_image_grid, save_history, set_seed


def build_conv_autoencoder():
    tf = get_tf()
    inputs = tf.keras.layers.Input(shape=(28, 28, 1))
    x = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.MaxPool2D(2, padding="same")(x)       # 14 x 14
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    codings = tf.keras.layers.MaxPool2D(2, padding="same", name="conv_codings")(x)  # 7 x 7 x 32
    x = tf.keras.layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(codings)
    x = tf.keras.layers.Conv2DTranspose(16, 3, strides=2, padding="same", activation="relu")(x)
    outputs = tf.keras.layers.Conv2D(1, 3, padding="same", activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs, name="convolutional_autoencoder")


def make_sine_sequences(n=3000, timesteps=50, features=2, seed=42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, timesteps, dtype=np.float32)
    seqs = []
    for _ in range(n):
        phases = rng.uniform(-np.pi, np.pi, size=features)
        freqs = rng.uniform(0.7, 1.8, size=features)
        amps = rng.uniform(0.5, 1.0, size=features)
        seq = np.stack([amps[j] * np.sin(freqs[j] * t + phases[j]) for j in range(features)], axis=-1)
        seq += rng.normal(0, 0.03, seq.shape)
        seqs.append(seq)
    return np.asarray(seqs, dtype=np.float32)


def build_recurrent_autoencoder(timesteps=50, features=2, latent_dim=16):
    tf = get_tf()
    inputs = tf.keras.layers.Input(shape=(timesteps, features))
    code = tf.keras.layers.LSTM(latent_dim, name="sequence_codings")(inputs)
    x = tf.keras.layers.RepeatVector(timesteps)(code)
    x = tf.keras.layers.LSTM(latent_dim, return_sequences=True)(x)
    outputs = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(features))(x)
    return tf.keras.Model(inputs, outputs, name="recurrent_autoencoder")


def run(train_limit=10000, epochs=4, batch_size=128, seed=42):
    tf = get_tf(); set_seed(seed)
    (x_train, _), (x_test, _) = load_fashion_mnist(train_limit, 1000, add_channel=True)
    conv = build_conv_autoencoder(); conv.compile(optimizer="nadam", loss="mse")
    h = conv.fit(x_train, x_train, epochs=epochs, batch_size=batch_size, validation_split=0.1, verbose=2)
    recon = conv.predict(x_test[:20], verbose=0)
    plot_image_grid(x_test[:10], OUTPUTS / "17_2_conv_original.png", "Original images")
    plot_image_grid(recon[:10], OUTPUTS / "17_2_conv_reconstruction.png", "Convolutional AE reconstruction")
    save_history(h, OUTPUTS / "17_2_conv_history.json")

    sequences = make_sine_sequences(n=2500)
    split = 2200
    rnn = build_recurrent_autoencoder()
    rnn.compile(optimizer="nadam", loss="mse")
    hr = rnn.fit(sequences[:split], sequences[:split], epochs=epochs, batch_size=128,
                 validation_data=(sequences[split:], sequences[split:]), verbose=2)
    rnn_recon = rnn.predict(sequences[split:split+8], verbose=0)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(sequences[split, :, 0], label="original"); axes[0].plot(rnn_recon[0, :, 0], label="reconstruction")
    axes[0].legend(); axes[0].set_title("Recurrent AE: sequence feature 1")
    axes[1].plot(sequences[split, :, 1], label="original"); axes[1].plot(rnn_recon[0, :, 1], label="reconstruction")
    axes[1].legend(); axes[1].set_title("Recurrent AE: sequence feature 2")
    fig.tight_layout(); fig.savefig(OUTPUTS / "17_2_recurrent_reconstruction.png", dpi=150); plt.close(fig)
    save_history(hr, OUTPUTS / "17_2_recurrent_history.json")
    print("Conv AE params:", conv.count_params(), "RNN AE params:", rnn.count_params())
    return conv, rnn


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--train-limit", type=int, default=10000); p.add_argument("--epochs", type=int, default=4)
    a = p.parse_args(); run(a.train_limit, a.epochs)
