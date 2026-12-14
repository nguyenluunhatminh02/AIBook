"""17.6 Denoising Diffusion Probabilistic Model (DDPM) from scratch.

Implements the cosine variance schedule, q(x_t | x_0), a time-conditioned U-Net-like
noise predictor, and the iterative reverse process. Default settings are deliberately
small for a CPU-friendly educational run; use --book-scale for T=1000 and longer training.
"""
from __future__ import annotations
import argparse
import numpy as np
from common import OUTPUTS, get_tf, load_fashion_mnist, plot_image_grid, save_history, set_seed


def cosine_variance_schedule(T=200, s=0.008, max_beta=0.999):
    """Return alpha, alpha_bar, beta arrays indexed from 0..T (book Eq. 17-7)."""
    t = np.arange(T + 1, dtype=np.float64)
    f = np.cos(((t / T + s) / (1 + s)) * np.pi / 2) ** 2
    ratios = f[1:] / f[:-1]
    alpha = np.ones(T + 1, dtype=np.float32)
    alpha[1:] = np.clip(ratios, 1 - max_beta, 1).astype(np.float32)
    beta = (1 - alpha).astype(np.float32)
    alpha_bar = np.cumprod(alpha).astype(np.float32)
    return alpha, alpha_bar, beta


def q_sample(x0, t, noise, alpha_bar):
    """Sample x_t directly from x_0 using the DDPM forward-process shortcut (Eq. 17-6)."""
    tf = get_tf()
    ab = tf.gather(tf.convert_to_tensor(alpha_bar, dtype=tf.float32), t)
    ab = tf.reshape(ab, [-1, 1, 1, 1])
    return tf.sqrt(ab) * x0 + tf.sqrt(1.0 - ab) * noise


def sinusoidal_time_embedding(timesteps, dim=64):
    tf = get_tf()
    half = dim // 2
    frequencies = tf.exp(-np.log(10000.0) * tf.range(half, dtype=tf.float32) / max(half - 1, 1))
    angles = tf.cast(tf.expand_dims(timesteps, -1), tf.float32) * frequencies[tf.newaxis, :]
    emb = tf.concat([tf.sin(angles), tf.cos(angles)], axis=-1)
    if dim % 2:
        emb = tf.pad(emb, [[0, 0], [0, 1]])
    return emb


def build_noise_predictor(T=200, base_channels=32, time_dim=64):
    tf = get_tf(); L = tf.keras.layers
    image_in = L.Input(shape=(28, 28, 1), name="X_noisy")
    time_in = L.Input(shape=(), dtype="int32", name="time")
    time_emb = L.Lambda(lambda t: sinusoidal_time_embedding(t, time_dim), output_shape=(time_dim,))(time_in)
    time_emb = L.Dense(time_dim, activation="swish")(time_emb)
    time_emb = L.Dense(time_dim, activation="swish")(time_emb)

    h1 = L.Conv2D(base_channels, 3, padding="same")(image_in)
    h1 = L.Activation("swish")(h1)
    t1 = L.Dense(base_channels)(time_emb); t1 = L.Reshape((1, 1, base_channels))(t1)
    h1 = L.Add()([h1, t1])
    d1 = L.Conv2D(base_channels * 2, 3, strides=2, padding="same", activation="swish")(h1)  # 14x14
    t2 = L.Dense(base_channels * 2)(time_emb); t2 = L.Reshape((1, 1, base_channels * 2))(t2)
    d1 = L.Add()([d1, t2])
    d2 = L.Conv2D(base_channels * 4, 3, strides=2, padding="same", activation="swish")(d1)  # 7x7
    t3 = L.Dense(base_channels * 4)(time_emb); t3 = L.Reshape((1, 1, base_channels * 4))(t3)
    mid = L.Add()([d2, t3])
    mid = L.Conv2D(base_channels * 4, 3, padding="same", activation="swish")(mid)

    u1 = L.Conv2DTranspose(base_channels * 2, 4, strides=2, padding="same", activation="swish")(mid)
    u1 = L.Concatenate()([u1, d1])
    u1 = L.Conv2D(base_channels * 2, 3, padding="same", activation="swish")(u1)
    u0 = L.Conv2DTranspose(base_channels, 4, strides=2, padding="same", activation="swish")(u1)
    u0 = L.Concatenate()([u0, h1])
    u0 = L.Conv2D(base_channels, 3, padding="same", activation="swish")(u0)
    noise_out = L.Conv2D(1, 3, padding="same", name="predicted_noise")(u0)
    return tf.keras.Model({"X_noisy": image_in, "time": time_in}, noise_out, name="ddpm_noise_predictor")


def prepare_dataset(images, alpha_bar, T, batch_size=32, shuffle=False):
    tf = get_tf()
    ds = tf.data.Dataset.from_tensor_slices(images)
    if shuffle:
        ds = ds.shuffle(min(len(images), 10000), reshuffle_each_iteration=True)
    def prepare_batch(x0):
        x0 = tf.cast(x0, tf.float32) * 2.0 - 1.0
        x0 = x0[..., tf.newaxis]
        t = tf.random.uniform([tf.shape(x0)[0]], minval=1, maxval=T + 1, dtype=tf.int32)
        noise = tf.random.normal(tf.shape(x0))
        ab = tf.gather(tf.convert_to_tensor(alpha_bar, dtype=tf.float32), t)
        ab = tf.reshape(ab, [-1, 1, 1, 1])
        x_t = tf.sqrt(ab) * x0 + tf.sqrt(1 - ab) * noise
        return {"X_noisy": x_t, "time": t}, noise
    return ds.batch(batch_size, drop_remainder=True).map(prepare_batch, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def generate(model, T, alpha, alpha_bar, beta, batch_size=16, seed=42):
    tf = get_tf(); tf.random.set_seed(seed)
    x = tf.random.normal([batch_size, 28, 28, 1])
    for t in range(T, 0, -1):
        t_batch = tf.fill([batch_size], t)
        predicted_noise = model({"X_noisy": x, "time": t_batch}, training=False)
        a = tf.cast(alpha[t], tf.float32); b = tf.cast(beta[t], tf.float32); ab = tf.cast(alpha_bar[t], tf.float32)
        z = tf.random.normal(tf.shape(x)) if t > 1 else tf.zeros_like(x)
        x = (1.0 / tf.sqrt(a)) * (x - (b / tf.sqrt(1.0 - ab)) * predicted_noise) + tf.sqrt(b) * z
    return tf.clip_by_value((x + 1.0) / 2.0, 0.0, 1.0)


def run(train_limit=12000, epochs=5, batch_size=32, T=200, seed=42):
    tf = get_tf(); set_seed(seed)
    (x_train, _), (x_test, _) = load_fashion_mnist(train_limit, 1000)
    alpha, alpha_bar, beta = cosine_variance_schedule(T)
    train_ds = prepare_dataset(x_train, alpha_bar, T, batch_size, shuffle=True)
    valid_ds = prepare_dataset(x_test, alpha_bar, T, batch_size, shuffle=False)
    model = build_noise_predictor(T)
    model.compile(optimizer=tf.keras.optimizers.Nadam(learning_rate=1e-3), loss=tf.keras.losses.Huber())
    history = model.fit(train_ds, validation_data=valid_ds, epochs=epochs, verbose=2)
    save_history(history, OUTPUTS / "17_6_ddpm_history.json")
    # Visualize forward diffusion at a few timesteps.
    x0 = tf.convert_to_tensor(x_test[:8, ..., np.newaxis] * 2 - 1, dtype=tf.float32)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 8, figsize=(12, 6))
    for row, t in enumerate([1, max(2, T // 10), max(3, T // 2), T]):
        noise = tf.random.normal(tf.shape(x0), seed=seed + row)
        xt = q_sample(x0, tf.fill([8], t), noise, alpha_bar)
        arr = ((xt.numpy() + 1) / 2).clip(0, 1)
        for col in range(8):
            axes[row, col].imshow(arr[col, ..., 0], cmap="gray", vmin=0, vmax=1); axes[row, col].axis("off")
        axes[row, 0].set_ylabel(f"t={t}")
    fig.suptitle("DDPM forward process: progressively adding noise"); fig.tight_layout()
    fig.savefig(OUTPUTS / "17_6_forward_diffusion.png", dpi=150); plt.close(fig)
    generated = generate(model, T, alpha, alpha_bar, beta, batch_size=16, seed=seed)
    plot_image_grid(generated.numpy(), OUTPUTS / "17_6_generated_samples.png", f"DDPM generated samples (T={T})", n=16)
    model.save(OUTPUTS / "17_6_ddpm_noise_predictor.keras")
    print({"T": T, "train_samples": len(x_train), "final_train_loss": float(history.history["loss"][-1]), "final_val_loss": float(history.history["val_loss"][-1])})
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--train-limit", type=int, default=12000); p.add_argument("--epochs", type=int, default=5); p.add_argument("--batch-size", type=int, default=32); p.add_argument("--timesteps", type=int, default=200); p.add_argument("--book-scale", action="store_true", help="Use T=4000 from the book's improved cosine schedule (slow).")
    a = p.parse_args(); run(a.train_limit, a.epochs, a.batch_size, 4000 if a.book_scale else a.timesteps)
