"""17.4 Variational autoencoders: reparameterization, KL loss, generation and interpolation."""
from __future__ import annotations
import argparse
import numpy as np
from common import OUTPUTS, get_tf, load_fashion_mnist, plot_image_grid, save_history, set_seed


def build_vae(codings_size=10):
    tf = get_tf()
    @tf.keras.utils.register_keras_serializable(package="Chapter17")
    class Sampling(tf.keras.layers.Layer):
        def call(self, inputs):
            mean, log_var = inputs
            # KL(q(z|x) || N(0, I)); add the regularization loss inside a Layer call
            # so this remains compatible with modern Keras symbolic tensors.
            latent_loss = -0.5 * tf.reduce_sum(
                1 + log_var - tf.exp(log_var) - tf.square(mean), axis=1
            )
            self.add_loss(tf.reduce_mean(latent_loss) / 784.0)
            epsilon = tf.random.normal(tf.shape(log_var))
            return mean + tf.exp(0.5 * log_var) * epsilon

    encoder_inputs = tf.keras.layers.Input(shape=(28, 28), name="image")
    x = tf.keras.layers.Flatten()(encoder_inputs)
    x = tf.keras.layers.Dense(150, activation="relu")(x)
    x = tf.keras.layers.Dense(100, activation="relu")(x)
    mean = tf.keras.layers.Dense(codings_size, name="z_mean")(x)
    log_var = tf.keras.layers.Dense(codings_size, name="z_log_var")(x)
    z = Sampling(name="sampling")([mean, log_var])
    encoder = tf.keras.Model(encoder_inputs, [mean, log_var, z], name="vae_encoder")

    decoder_inputs = tf.keras.layers.Input(shape=(codings_size,), name="latent_code")
    x = tf.keras.layers.Dense(100, activation="relu")(decoder_inputs)
    x = tf.keras.layers.Dense(150, activation="relu")(x)
    x = tf.keras.layers.Dense(784, activation="sigmoid")(x)
    decoder_outputs = tf.keras.layers.Reshape((28, 28))(x)
    decoder = tf.keras.Model(decoder_inputs, decoder_outputs, name="vae_decoder")

    mean_out, log_var_out, z_out = encoder(encoder_inputs)
    reconstructions = decoder(z_out)
    vae = tf.keras.Model(encoder_inputs, reconstructions, name="variational_autoencoder")
    # Sampling adds the KL latent loss; reconstruction loss is the usual MSE.
    return vae, encoder, decoder


def run(train_limit=15000, epochs=8, batch_size=128, coding_dim=10, seed=42):
    tf = get_tf(); set_seed(seed)
    (x_train, _), (x_test, _) = load_fashion_mnist(train_limit, 2000)
    vae, encoder, decoder = build_vae(coding_dim)
    vae.compile(optimizer="nadam", loss="mse")
    history = vae.fit(x_train, x_train, epochs=epochs, batch_size=batch_size,
                      validation_split=0.1, verbose=2)
    recon = vae.predict(x_test[:20], verbose=0)
    z = tf.random.normal([20, coding_dim])
    generated = decoder.predict(z, verbose=0)
    plot_image_grid(x_test[:10], OUTPUTS / "17_4_vae_original.png", "Original Fashion-MNIST")
    plot_image_grid(recon[:10], OUTPUTS / "17_4_vae_reconstruction.png", "VAE reconstructions")
    plot_image_grid(generated[:10], OUTPUTS / "17_4_vae_generated.png", "VAE generated samples")
    # Semantic interpolation along one latent direction (book's latent-space idea).
    line = np.zeros((9, coding_dim), dtype=np.float32)
    if coding_dim > 0:
        line[:, 0] = np.linspace(-2, 2, 9)
    interpolated = decoder.predict(line, verbose=0)
    plot_image_grid(interpolated, OUTPUTS / "17_4_vae_interpolation.png", "Latent-space interpolation", n=9)
    save_history(history, OUTPUTS / "17_4_vae_history.json")
    print({"final_train_loss": float(history.history["loss"][-1]), "final_val_loss": float(history.history["val_loss"][-1]), "generated_shape": list(generated.shape)})
    return vae, encoder, decoder


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--train-limit", type=int, default=15000); p.add_argument("--epochs", type=int, default=8); p.add_argument("--coding-dim", type=int, default=10)
    a = p.parse_args(); run(a.train_limit, a.epochs, coding_dim=a.coding_dim)
