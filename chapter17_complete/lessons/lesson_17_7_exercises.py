"""Chapter 17 exercises (code-oriented parts 10–12).

Exercise 10: denoising AE pretraining vs training the classifier from scratch using
only 500 labels. Exercise 11: VAE generation is implemented in lesson_17_4_vae.py.
Exercise 12: DCGAN with replay and a conditional DCGAN. These experiments are
computationally intensive; start with the small defaults.
"""
from __future__ import annotations
import argparse
import numpy as np
from common import OUTPUTS, get_tf, load_fashion_mnist, save_json, set_seed
from lessons.lesson_17_3_denoising_sparse import build_denoising_autoencoder
from lessons.lesson_17_5_gan_dcgan import build_conditional_dcgan, train_conditional_gan, run as run_gan


def exercise_10_pretraining(train_limit=20000, labeled_samples=500, ae_epochs=5, clf_epochs=10, seed=42):
    tf = get_tf(); set_seed(seed)
    (x_train, y_train), (x_test, y_test) = load_fashion_mnist(train_limit, 5000)
    # Keep the official test set separate; use only a small labeled subset for the classifier.
    ae = build_denoising_autoencoder("dropout", coding_dim=30)
    ae.compile(optimizer="nadam", loss="mse")
    ae.fit(x_train, x_train, epochs=ae_epochs, batch_size=128, validation_split=0.1, verbose=2)
    # Visualize images that most strongly activate selected coding neurons (Exercise 10).
    code_model = tf.keras.Model(ae.input, ae.get_layer("codings").output)
    activations = code_model.predict(x_train, batch_size=256, verbose=0)
    top_neurons = min(8, activations.shape[1])
    top_k = 5
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(top_neurons, top_k, figsize=(top_k * 1.5, top_neurons * 1.5))
    for neuron in range(top_neurons):
        indices = np.argsort(activations[:, neuron])[-top_k:][::-1]
        for col, idx in enumerate(indices):
            axes[neuron, col].imshow(x_train[idx], cmap="gray", vmin=0, vmax=1)
            axes[neuron, col].axis("off")
            if col == 0:
                axes[neuron, col].set_ylabel(f"Neuron {neuron}")
    fig.suptitle("Training images with strongest activation per coding neuron")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "17_7_ex10_top_activations.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    # Rebuild a classifier and transfer the encoder layers from the trained AE.
    pretrained = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dense(30, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax")
    ], name="pretrained_classifier")
    ae_encoder = [layer for layer in ae.layers if isinstance(layer, tf.keras.layers.Dense)]
    clf_dense = [layer for layer in pretrained.layers if isinstance(layer, tf.keras.layers.Dense)]
    # ae includes Dense(100), Dense(30), Dense(784); the classifier has Dense(100), Dense(30), Dense(10).
    clf_dense[0].set_weights(ae_encoder[0].get_weights())
    clf_dense[1].set_weights(ae_encoder[1].get_weights())
    scratch = tf.keras.models.clone_model(pretrained)
    # Build clone before copying the pretrained classifier weights into it.
    scratch(tf.zeros((1, 28, 28)))
    pretrained.compile(optimizer="nadam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    scratch.compile(optimizer="nadam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    x_small, y_small = x_train[:labeled_samples], y_train[:labeled_samples]
    pretrained.fit(x_small, y_small, epochs=clf_epochs, batch_size=64, verbose=2)
    scratch.fit(x_small, y_small, epochs=clf_epochs, batch_size=64, verbose=2)
    pre_eval = pretrained.evaluate(x_test, y_test, verbose=0)
    scratch_eval = scratch.evaluate(x_test, y_test, verbose=0)
    result = {"labeled_samples": int(labeled_samples), "pretrained_test_loss": float(pre_eval[0]),
              "pretrained_test_accuracy": float(pre_eval[1]), "scratch_test_loss": float(scratch_eval[0]),
              "scratch_test_accuracy": float(scratch_eval[1])}
    save_json(result, OUTPUTS / "17_7_ex10_pretraining.json")
    print(result)
    return pretrained, scratch, result


def exercise_12_conditional_dcgan(train_limit=12000, epochs=5, batch_size=32, replay_capacity=500, seed=42):
    tf = get_tf(); set_seed(seed)
    (x_train, y_train), _ = load_fashion_mnist(train_limit, 0, add_channel=True, scale="tanh")
    generator, discriminator = build_conditional_dcgan()
    combined, logs = train_conditional_gan(generator, discriminator, x_train, y_train,
                                             epochs=epochs, batch_size=batch_size, seed=seed)
    noise = tf.random.normal([20, 100])
    labels = tf.constant(np.tile(np.arange(10), 2), dtype=tf.int32)
    generated = generator.predict([noise, labels], verbose=0)
    from common import plot_image_grid
    plot_image_grid(generated, OUTPUTS / "17_7_ex12_conditional_dcgan.png", "Conditional DCGAN: labels 0–9", n=20, labels=labels.numpy(), value_range="tanh")
    save_json(logs, OUTPUTS / "17_7_ex12_conditional_history.json")
    return generator, combined


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exercise", choices=["10", "12", "all"], default="10")
    p.add_argument("--train-limit", type=int, default=12000)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--labeled-samples", type=int, default=500)
    a = p.parse_args()
    if a.exercise in ("10", "all"):
        exercise_10_pretraining(a.train_limit, a.labeled_samples, a.epochs, max(5, a.epochs))
    if a.exercise in ("12", "all"):
        exercise_12_conditional_dcgan(a.train_limit, a.epochs)


if __name__ == "__main__":
    main()
