"""Chapter 12 - Reverse-mode autodiff, GradientTape, and custom gradients."""
from __future__ import annotations

import tensorflow as tf


def f(w1: tf.Tensor, w2: tf.Tensor) -> tf.Tensor:
    return 3 * w1**2 + 2 * w1 * w2


@tf.custom_gradient
def stable_softplus(z: tf.Tensor):
    """Numerically stable softplus with an explicitly supplied derivative."""
    result = tf.math.log1p(tf.exp(-tf.abs(z))) + tf.maximum(z, 0.0)

    def grad(upstream: tf.Tensor) -> tf.Tensor:
        return upstream * tf.math.sigmoid(z)

    return result, grad


def main() -> None:
    w1, w2 = tf.Variable(5.0), tf.Variable(3.0)
    with tf.GradientTape() as tape:
        z = f(w1, w2)
    gradients = tape.gradient(z, [w1, w2])
    print("f(5, 3):", z.numpy())
    print("df/dw1, df/dw2:", [g.numpy() for g in gradients])

    # A tape can watch constants explicitly.
    c1, c2 = tf.constant(5.0), tf.constant(3.0)
    with tf.GradientTape() as tape:
        tape.watch([c1, c2])
        z_const = f(c1, c2)
    print("Gradients w.r.t. watched constants:", [g.numpy() for g in tape.gradient(z_const, [c1, c2])])

    # Persistent tapes allow more than one gradient() call; delete when finished.
    with tf.GradientTape(persistent=True) as tape:
        z = f(w1, w2)
    print("Persistent tape:", tape.gradient(z, w1).numpy(), tape.gradient(z, w2).numpy())
    del tape

    # Nested tapes compute a second derivative.
    x = tf.Variable(3.0)
    with tf.GradientTape() as outer_tape:
        with tf.GradientTape() as inner_tape:
            y = x**3
        dy_dx = inner_tape.gradient(y, x)
    d2y_dx2 = outer_tape.gradient(dy_dx, x)
    print("First and second derivative of x^3 at 3:", dy_dx.numpy(), d2y_dx2.numpy())

    # stop_gradient blocks a selected path during backpropagation.
    with tf.GradientTape() as tape:
        value = 3 * w1**2 + tf.stop_gradient(2 * w1 * w2)
    print("Gradient after stop_gradient:", [g.numpy() if g is not None else None for g in tape.gradient(value, [w1, w2])])

    large_z = tf.constant([-100.0, -2.0, 0.0, 2.0, 100.0])
    with tf.GradientTape() as tape:
        tape.watch(large_z)
        output = stable_softplus(large_z)
    grad = tape.gradient(output, large_z)
    print("\nStable softplus:", output.numpy())
    print("Custom gradient:", grad.numpy())


if __name__ == "__main__":
    main()
