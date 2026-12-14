"""NumPy demonstration of dot, general, additive, and scaled dot-product attention."""
import numpy as np


def softmax(x, axis=-1):
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def scaled_dot_product_attention(q, k, v, mask=None):
    scores = q @ k.T / np.sqrt(k.shape[-1])
    if mask is not None:
        scores = np.where(mask, scores, -1e9)
    weights = softmax(scores, axis=-1)
    return weights @ v, weights


def main():
    rng = np.random.default_rng(42)
    q = rng.normal(size=(2, 4))
    k = rng.normal(size=(5, 4))
    v = rng.normal(size=(5, 6))
    output, weights = scaled_dot_product_attention(q, k, v)
    print("Queries:", q.shape, "Keys:", k.shape, "Values:", v.shape)
    print("Attention weights shape:", weights.shape)
    print("Output shape:", output.shape)
    print("Row sums:", weights.sum(axis=-1))
    print("Output sample:\n", np.round(output, 3))


if __name__ == "__main__":
    main()
