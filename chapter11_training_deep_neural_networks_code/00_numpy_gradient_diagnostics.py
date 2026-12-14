#!/usr/bin/env python3
"""Chapter 11 lab 00: gradient flow and weight initialization with NumPy.

This lab avoids TensorFlow so the core ideas can be explored on any Python setup.
It demonstrates products of derivatives across depth and compares activation
statistics under several weight initializers.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def run_gradient_product_demo(output_dir: Path, layers: int = 30) -> None:
    depth = np.arange(1, layers + 1)
    derivative_cases = {
        "small derivative (0.5)": 0.5 ** depth,
        "near-one derivative (0.9)": 0.9 ** depth,
        "large derivative (1.1)": 1.1 ** depth,
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, values in derivative_cases.items():
        axes[0].plot(depth, values, marker="o", label=label)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Number of layers traversed")
    axes[0].set_ylabel("Gradient multiplier (log scale)")
    axes[0].set_title("Repeated chain-rule multiplication")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    x = np.linspace(-8, 8, 500)
    axes[1].plot(x, sigmoid(x), label="sigmoid")
    axes[1].plot(x, np.tanh(x), label="tanh")
    axes[1].plot(x, np.maximum(0, x), label="ReLU")
    axes[1].set_xlabel("Pre-activation z")
    axes[1].set_ylabel("Activation")
    axes[1].set_title("Activation functions")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "gradient_products_and_activations.png", dpi=160)
    plt.close(fig)


def forward_activation_std(
    X: np.ndarray,
    widths: list[int],
    initializer: str,
    activation: str,
    rng: np.random.Generator,
) -> list[float]:
    activations = X.copy()
    stds = [float(activations.std())]
    fan_in = activations.shape[1]

    for fan_out in widths:
        if initializer == "he":
            scale = np.sqrt(2.0 / fan_in)
        elif initializer == "glorot":
            scale = np.sqrt(2.0 / (fan_in + fan_out))
        elif initializer == "lecun":
            scale = np.sqrt(1.0 / fan_in)
        elif initializer == "too_small":
            scale = 0.01
        elif initializer == "too_large":
            scale = 1.0
        else:
            raise ValueError(f"Unknown initializer: {initializer}")

        weights = rng.normal(0.0, scale, size=(fan_in, fan_out))
        z = activations @ weights
        if activation == "relu":
            activations = np.maximum(0.0, z)
        elif activation == "tanh":
            activations = np.tanh(z)
        elif activation == "sigmoid":
            activations = sigmoid(z)
        else:
            raise ValueError(f"Unknown activation: {activation}")
        stds.append(float(activations.std()))
        fan_in = fan_out
    return stds


def run_initialization_demo(output_dir: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(512, 100))
    widths = [100] * 20
    initializers = ["too_small", "lecun", "glorot", "he", "too_large"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for initializer in initializers:
        stds = forward_activation_std(
            X, widths, initializer, activation="relu", rng=np.random.default_rng(seed)
        )
        axes[0].plot(range(len(stds)), stds, marker=".", label=initializer)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Activation standard deviation (log scale)")
    axes[0].set_title("ReLU network: initialization matters")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for activation in ["sigmoid", "tanh", "relu"]:
        stds = forward_activation_std(
            X,
            widths,
            initializer="glorot" if activation != "relu" else "he",
            activation=activation,
            rng=np.random.default_rng(seed),
        )
        axes[1].plot(range(len(stds)), stds, marker=".", label=activation)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Activation standard deviation (log scale)")
    axes[1].set_title("Activation statistics through depth")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "initialization_activation_statistics.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_gradient_product_demo(args.output_dir)
    run_initialization_demo(args.output_dir)
    print("Created:")
    print(f" - {args.output_dir / 'gradient_products_and_activations.png'}")
    print(f" - {args.output_dir / 'initialization_activation_statistics.png'}")
    print("Note: this is a teaching simulation, not a full neural-network training run.")


if __name__ == "__main__":
    main()
