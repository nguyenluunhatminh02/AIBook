"""A tiny recurrent layer implemented with NumPy; prints each hidden state."""
import numpy as np

rng = np.random.default_rng(42)
sequence = np.array([[0.2, 0.7], [0.4, 0.1], [0.8, 0.3], [0.1, 0.9]], dtype=np.float32)
n_inputs, n_neurons = sequence.shape[1], 3
Wx = rng.normal(size=(n_inputs, n_neurons)).astype(np.float32) * 0.5
Wh = rng.normal(size=(n_neurons, n_neurons)).astype(np.float32) * 0.5
b = np.zeros((1, n_neurons), dtype=np.float32)
h = np.zeros((1, n_neurons), dtype=np.float32)

print("Input shape:", sequence.shape, "[time_steps, features]")
for t, x_t in enumerate(sequence):
    x_t = x_t.reshape(1, -1)
    h = np.tanh(x_t @ Wx + h @ Wh + b)
    print(f"t={t}: input={x_t.ravel().round(3)} hidden={h.ravel().round(3)}")
print("Final hidden state:", h)
