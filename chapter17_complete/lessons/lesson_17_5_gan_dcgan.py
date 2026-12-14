"""17.5 GANs and DCGANs, including an experience-replay option.

GAN training is unstable and results vary by seed/hyperparameters. Start with small
Fashion-MNIST subsets and monitor generated grids rather than expecting a guaranteed score.
"""
from __future__ import annotations
import argparse
from collections import deque
import numpy as np
from common import OUTPUTS, get_tf, load_fashion_mnist, plot_image_grid, set_seed


def build_dense_gan(codings_size=30):
    tf = get_tf(); Dense = tf.keras.layers.Dense
    generator = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(codings_size,)),
        Dense(100, activation="relu", kernel_initializer="he_normal"),
        Dense(150, activation="relu", kernel_initializer="he_normal"),
        Dense(28 * 28, activation="sigmoid"),
        tf.keras.layers.Reshape((28, 28)),
    ], name="generator")
    discriminator = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(), Dense(150, activation="relu", kernel_initializer="he_normal"),
        Dense(100, activation="relu", kernel_initializer="he_normal"), Dense(1, activation="sigmoid")
    ], name="discriminator")
    return generator, discriminator


def build_dcgan(codings_size=100):
    tf = get_tf(); L = tf.keras.layers
    generator = tf.keras.Sequential([
        L.Input(shape=(codings_size,)), L.Dense(7 * 7 * 128), L.Reshape((7, 7, 128)),
        L.BatchNormalization(),
        L.Conv2DTranspose(64, kernel_size=5, strides=2, padding="same", activation="relu"),
        L.BatchNormalization(),
        L.Conv2DTranspose(1, kernel_size=5, strides=2, padding="same", activation="tanh"),
    ], name="dcgan_generator")
    discriminator = tf.keras.Sequential([
        L.Input(shape=(28, 28, 1)),
        L.Conv2D(64, 5, strides=2, padding="same"), L.LeakyReLU(negative_slope=0.2), L.Dropout(0.4),
        L.Conv2D(128, 5, strides=2, padding="same"), L.LeakyReLU(negative_slope=0.2), L.Dropout(0.4),
        L.Flatten(), L.Dense(1, activation="sigmoid"),
    ], name="dcgan_discriminator")
    return generator, discriminator


def train_gan(generator, discriminator, images, codings_size, epochs=5, batch_size=32,
              replay_capacity=0, seed=42):
    tf = get_tf(); rng = np.random.default_rng(seed)
    images = np.asarray(images, dtype=np.float32)
    dataset = tf.data.Dataset.from_tensor_slices(images).shuffle(min(len(images), 10000), seed=seed).batch(batch_size, drop_remainder=True).prefetch(1)
    discriminator.compile(loss="binary_crossentropy", optimizer=tf.keras.optimizers.RMSprop(learning_rate=2e-4))
    discriminator.trainable = False
    noise_input = tf.keras.layers.Input(shape=(codings_size,))
    gan = tf.keras.Model(noise_input, discriminator(generator(noise_input)))
    gan.compile(loss="binary_crossentropy", optimizer=tf.keras.optimizers.RMSprop(learning_rate=2e-4))
    replay = deque(maxlen=replay_capacity) if replay_capacity > 0 else None
    history = []
    for epoch in range(epochs):
        d_losses, g_losses = [], []
        for real_batch in dataset:
            n = int(real_batch.shape[0])
            noise = tf.random.normal([n, codings_size])
            fake_batch = generator(noise, training=False)
            fake_np = fake_batch.numpy()
            if replay is not None:
                for sample in fake_np:
                    replay.append(sample)
                if len(replay) >= n:
                    idx = rng.choice(len(replay), size=n, replace=False)
                    fake_for_d = np.stack([replay[i] for i in idx])
                else:
                    fake_for_d = fake_np
                fake_for_d = tf.convert_to_tensor(fake_for_d, dtype=tf.float32)
            else:
                fake_for_d = fake_batch
            # The discriminator was compiled while trainable=True; its own
            # train function keeps updating D even though it is frozen inside GAN.
            x_fake_real = tf.concat([fake_for_d, real_batch], axis=0)
            labels = tf.concat([tf.zeros((n, 1)), tf.ones((n, 1))], axis=0)
            d_loss = discriminator.train_on_batch(x_fake_real, labels)
            noise = tf.random.normal([n, codings_size])
            misleading_labels = tf.ones((n, 1))
            g_loss = gan.train_on_batch(noise, misleading_labels)
            d_losses.append(float(np.asarray(d_loss).mean())); g_losses.append(float(np.asarray(g_loss).mean()))
        history.append({"epoch": epoch + 1, "d_loss": float(np.mean(d_losses)), "g_loss": float(np.mean(g_losses))})
        print(f"epoch {epoch+1}/{epochs} - d_loss={history[-1]['d_loss']:.4f} g_loss={history[-1]['g_loss']:.4f}")
    return gan, history


def build_conditional_dcgan(n_classes=10, latent_dim=100):
    """A compact conditional DCGAN extension for Exercise 12."""
    tf = get_tf(); L = tf.keras.layers
    noise = L.Input(shape=(latent_dim,), name="noise")
    label = L.Input(shape=(), dtype="int32", name="label")
    emb = L.Embedding(n_classes, latent_dim)(label)
    emb = L.Flatten()(emb)
    x = L.Multiply()([noise, emb])
    x = L.Dense(7 * 7 * 128)(x); x = L.Reshape((7, 7, 128))(x)
    x = L.BatchNormalization()(x)
    x = L.Conv2DTranspose(64, 5, strides=2, padding="same", activation="relu")(x)
    x = L.BatchNormalization()(x)
    image = L.Conv2DTranspose(1, 5, strides=2, padding="same", activation="tanh")(x)
    generator = tf.keras.Model([noise, label], image, name="conditional_generator")

    image_in = L.Input(shape=(28, 28, 1), name="image")
    label_in = L.Input(shape=(), dtype="int32", name="class_label")
    label_map = L.Embedding(n_classes, 28 * 28)(label_in)
    label_map = L.Reshape((28, 28, 1))(label_map)
    x = L.Concatenate()([image_in, label_map])
    x = L.Conv2D(64, 5, strides=2, padding="same")(x); x = L.LeakyReLU(negative_slope=0.2)(x); x = L.Dropout(0.4)(x)
    x = L.Conv2D(128, 5, strides=2, padding="same")(x); x = L.LeakyReLU(negative_slope=0.2)(x); x = L.Dropout(0.4)(x)
    x = L.Flatten()(x); score = L.Dense(1, activation="sigmoid")(x)
    discriminator = tf.keras.Model([image_in, label_in], score, name="conditional_discriminator")
    return generator, discriminator



def train_conditional_gan(generator, discriminator, images, labels, latent_dim=100,
                          n_classes=10, epochs=5, batch_size=32, seed=42):
    """Train the conditional DCGAN extension (Exercise 12)."""
    tf = get_tf()
    images = tf.convert_to_tensor(images, dtype=tf.float32)
    labels = tf.convert_to_tensor(labels, dtype=tf.int32)
    ds = tf.data.Dataset.from_tensor_slices((images, labels)).shuffle(10000, seed=seed).batch(batch_size, drop_remainder=True).prefetch(1)
    discriminator.compile(loss="binary_crossentropy", optimizer=tf.keras.optimizers.RMSprop(learning_rate=2e-4))
    discriminator.trainable = False
    noise_in = tf.keras.layers.Input(shape=(latent_dim,))
    label_in = tf.keras.layers.Input(shape=(), dtype="int32")
    fake = generator([noise_in, label_in])
    gan_out = discriminator([fake, label_in])
    combined = tf.keras.Model([noise_in, label_in], gan_out)
    combined.compile(loss="binary_crossentropy", optimizer=tf.keras.optimizers.RMSprop(learning_rate=2e-4))
    logs = []
    for epoch in range(epochs):
        d_losses, g_losses = [], []
        for real_images, real_labels in ds:
            n = int(real_images.shape[0])
            z = tf.random.normal([n, latent_dim])
            fake_labels = tf.random.uniform([n], minval=0, maxval=n_classes, dtype=tf.int32)
            fake_images = generator([z, fake_labels], training=False)
            x_disc = tf.concat([fake_images, real_images], axis=0)
            labels_disc = tf.concat([fake_labels, real_labels], axis=0)
            targets = tf.concat([tf.zeros((n, 1)), tf.ones((n, 1))], axis=0)
            d_loss = discriminator.train_on_batch([x_disc, labels_disc], targets)
            z = tf.random.normal([n, latent_dim])
            target_labels = tf.random.uniform([n], minval=0, maxval=n_classes, dtype=tf.int32)
            g_loss = combined.train_on_batch([z, target_labels], tf.ones((n, 1)))
            d_losses.append(float(np.asarray(d_loss).mean())); g_losses.append(float(np.asarray(g_loss).mean()))
        row = {"epoch": epoch + 1, "d_loss": float(np.mean(d_losses)), "g_loss": float(np.mean(g_losses))}
        logs.append(row); print(row)
    return combined, logs


def run(mode="dcgan", train_limit=12000, epochs=5, batch_size=32, seed=42, replay_capacity=0):
    tf = get_tf(); set_seed(seed)
    (x_train, _), _ = load_fashion_mnist(train_limit, 0, add_channel=(mode == "dcgan"), scale="tanh" if mode == "dcgan" else "unit")
    if mode == "dcgan":
        gen, disc = build_dcgan(100); latent_dim = 100
    else:
        gen, disc = build_dense_gan(30); latent_dim = 30
    gan, history = train_gan(gen, disc, x_train, latent_dim, epochs, batch_size, replay_capacity, seed)
    noise = tf.random.normal([25, latent_dim])
    samples = gen.predict(noise, verbose=0)
    plot_image_grid(samples, OUTPUTS / f"17_5_{mode}_samples.png", f"{mode.upper()} generated samples", n=25, value_range="tanh" if mode == "dcgan" else None)
    from common import save_json
    save_json(history, OUTPUTS / f"17_5_{mode}_history.json")
    gen.save(OUTPUTS / f"17_5_{mode}_generator.keras")
    return gen, disc, history


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--mode", choices=["dense", "dcgan"], default="dcgan")
    p.add_argument("--train-limit", type=int, default=12000); p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32); p.add_argument("--replay-capacity", type=int, default=0)
    a = p.parse_args(); run(a.mode, a.train_limit, a.epochs, a.batch_size, replay_capacity=a.replay_capacity)
