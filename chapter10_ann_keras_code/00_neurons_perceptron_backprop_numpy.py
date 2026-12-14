#!/usr/bin/env python3
"""Chapter 10 lab: artificial neurons, Perceptron, and a tiny MLP trained by backprop.

This is an original educational implementation aligned with Chapter 10 concepts.
It uses NumPy only, so it can run without TensorFlow.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

SEED = 42
OUTPUT_DIR = Path("outputs/chapter10")


def step(z: np.ndarray) -> np.ndarray:
    """Heaviside step function with output 0 for z < 0 and 1 otherwise."""
    return (z >= 0).astype(int)


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40, 40)  # avoid overflow in exp
    return 1.0 / (1.0 + np.exp(-z))


def demo_logic_neurons() -> None:
    """Show simple threshold neurons implementing AND and OR."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    # z = X @ w + b
    and_output = step(X @ np.array([1.0, 1.0]) - 1.5)
    or_output = step(X @ np.array([1.0, 1.0]) - 0.5)
    print("=== Threshold-neuron logic ===")
    print("inputs [A, B]:\n", X.astype(int))
    print("AND:", and_output.tolist())
    print("OR :", or_output.tolist())
    print("XOR :", [0, 1, 1, 0], "(not linearly separable by one Perceptron)")


class SimplePerceptron:
    """A small batch Perceptron using the classic mistake-driven update."""

    def __init__(self, learning_rate: float = 0.1, epochs: int = 20) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimplePerceptron":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int).reshape(-1)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2D and have the same number of rows as y")
        self.weights = np.zeros(X.shape[1], dtype=float)
        self.bias = 0.0
        for _ in range(self.epochs):
            errors = 0
            for xi, target in zip(X, y):
                prediction = int(step(np.array([xi @ self.weights + self.bias]))[0])
                update = self.learning_rate * (target - prediction)
                self.weights += update * xi
                self.bias += update
                errors += int(update != 0)
            if errors == 0:
                break
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Call fit() before predict().")
        X = np.asarray(X, dtype=float)
        return step(X @ self.weights + self.bias)


def demo_perceptron() -> None:
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y_and = np.array([0, 0, 0, 1])
    model = SimplePerceptron(learning_rate=0.1, epochs=30).fit(X, y_and)
    print("\n=== Train Perceptron for AND ===")
    print("weights:", model.weights)
    print("bias:", round(model.bias, 4))
    print("predictions:", model.predict(X).tolist())
    print("targets:    ", y_and.tolist())


def train_xor_mlp(epochs: int = 12000, learning_rate: float = 0.15) -> tuple[np.ndarray, list[float]]:
    """Train a 2-4-1 tanh/sigmoid MLP with explicit backpropagation and BCE loss."""
    rng = np.random.default_rng(SEED)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)
    m = len(X)

    W1 = rng.normal(0, 0.6, size=(2, 4))
    b1 = np.zeros((1, 4))
    W2 = rng.normal(0, 0.6, size=(4, 1))
    b2 = np.zeros((1, 1))
    losses: list[float] = []

    for epoch in range(epochs):
        # Forward pass
        z1 = X @ W1 + b1
        a1 = np.tanh(z1)
        z2 = a1 @ W2 + b2
        a2 = sigmoid(z2)

        # Binary cross-entropy (clipped for numerical stability)
        eps = 1e-8
        loss = -np.mean(y * np.log(a2 + eps) + (1 - y) * np.log(1 - a2 + eps))
        losses.append(float(loss))

        # Backward pass: BCE + sigmoid simplifies output delta to (prediction - target)
        dz2 = (a2 - y) / m
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ W2.T
        dz1 = da1 * (1.0 - np.square(a1))  # derivative of tanh
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient-descent update
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

    predictions = sigmoid(np.tanh(X @ W1 + b1) @ W2 + b2)
    return predictions, losses


def plot_activations_and_loss(losses: list[float]) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.linspace(-5, 5, 400)
    relu = np.maximum(0, z)
    tanh = np.tanh(z)
    sig = sigmoid(z)
    heaviside = step(z)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(z, heaviside, label="Heaviside step")
    axes[0].plot(z, sig, label="Sigmoid")
    axes[0].plot(z, tanh, label="tanh")
    axes[0].plot(z, relu, label="ReLU")
    axes[0].set_title("Activation functions")
    axes[0].set_xlabel("z")
    axes[0].set_ylabel("activation")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(losses)
    axes[1].set_title("XOR MLP training loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Binary cross-entropy")
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    path = OUTPUT_DIR / "00_neurons_activations_backprop.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    demo_logic_neurons()
    demo_perceptron()
    predictions, losses = train_xor_mlp()
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    labels = (predictions >= 0.5).astype(int).ravel()
    print("\n=== XOR: MLP trained from scratch with backpropagation ===")
    for row, probability, label in zip(X, predictions.ravel(), labels):
        print(f"input={row.tolist()} probability={probability:.4f} prediction={label}")
    print("target: [0, 1, 1, 0]")
    print("final BCE:", f"{losses[-1]:.6f}")
    print("plot:", plot_activations_and_loss(losses))
    print("\nExpected XOR predictions: [0, 1, 1, 0]. Small numeric differences are normal.")


if __name__ == "__main__":
    main()
