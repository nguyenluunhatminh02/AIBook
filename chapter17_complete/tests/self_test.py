"""Fast checks that do not require TensorFlow or dataset downloads.

The checks are exposed as ``test_*`` functions so pytest can discover them,
while ``main()`` keeps the original CLI entry point working.
"""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lessons.lesson_17_6_ddpm import cosine_variance_schedule
from lessons.lesson_17_2_conv_recurrent import make_sine_sequences


def test_cosine_variance_schedule_shapes():
    T = 200
    alpha, alpha_bar, beta = cosine_variance_schedule(T)
    assert alpha.shape == beta.shape == alpha_bar.shape == (T + 1,)


def test_cosine_variance_schedule_initial_values():
    T = 200
    alpha, alpha_bar, beta = cosine_variance_schedule(T)
    assert np.isclose(alpha[0], 1.0)
    assert np.isclose(alpha_bar[0], 1.0)


def test_cosine_variance_schedule_beta_bounds():
    T = 200
    alpha, alpha_bar, beta = cosine_variance_schedule(T)
    assert np.all(beta[1:] > 0) and np.all(beta[1:] < 1)


def test_cosine_variance_schedule_alpha_bar_monotone():
    T = 200
    alpha, alpha_bar, beta = cosine_variance_schedule(T)
    assert np.all(np.diff(alpha_bar) <= 1e-7)


def test_cosine_variance_schedule_terminal_alpha_bar():
    T = 200
    alpha, alpha_bar, beta = cosine_variance_schedule(T)
    assert alpha_bar[-1] < 1e-5


def test_make_sine_sequences_shape():
    sequences = make_sine_sequences(n=12, timesteps=50, features=2, seed=7)
    assert sequences.shape == (12, 50, 2)


def test_make_sine_sequences_finite():
    sequences = make_sine_sequences(n=12, timesteps=50, features=2, seed=7)
    assert np.isfinite(sequences).all()


def main():
    T = 200
    alpha, alpha_bar, beta = cosine_variance_schedule(T)
    assert alpha.shape == beta.shape == alpha_bar.shape == (T + 1,)
    assert np.isclose(alpha[0], 1.0)
    assert np.isclose(alpha_bar[0], 1.0)
    assert np.all(beta[1:] > 0) and np.all(beta[1:] < 1)
    assert np.all(np.diff(alpha_bar) <= 1e-7)
    assert alpha_bar[-1] < 1e-5
    sequences = make_sine_sequences(n=12, timesteps=50, features=2, seed=7)
    assert sequences.shape == (12, 50, 2)
    assert np.isfinite(sequences).all()
    print("Chapter 17 lightweight self-test: PASS")
    print({"T": T, "last_alpha_bar": float(alpha_bar[-1]), "sequence_shape": list(sequences.shape)})


if __name__ == "__main__":
    main()
