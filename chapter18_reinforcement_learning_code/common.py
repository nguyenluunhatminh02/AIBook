"""Shared helpers for Chapter 18 Reinforcement Learning labs."""
from __future__ import annotations

import random
from collections import deque
from typing import Any

import numpy as np


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def make_env(env_id: str = "CartPole-v1", render_mode: str | None = None):
    """Create a Gymnasium environment with a clear missing-dependency error."""
    try:
        import gymnasium as gym
    except ImportError as exc:
        raise SystemExit(
            "Gymnasium is required for this lab. Install it with: "
            "pip install 'gymnasium[classic-control]'"
        ) from exc
    try:
        return gym.make(env_id, render_mode=render_mode)
    except Exception as exc:
        raise SystemExit(
            f"Could not create environment {env_id!r}. Check the optional environment "
            f"dependencies. Original error: {exc}"
        ) from exc


def reset_env(env, seed: int | None = None):
    result = env.reset(seed=seed)
    if isinstance(result, tuple) and len(result) == 2:
        observation, info = result
    else:  # Compatibility with older Gym versions
        observation, info = result, {}
    return np.asarray(observation, dtype=np.float32), info


def step_env(env, action: Any):
    result = env.step(action)
    if len(result) == 5:
        observation, reward, terminated, truncated, info = result
        episode_done = bool(terminated or truncated)
        # A time-limit truncation is not a true terminal state for bootstrapping.
        bootstrap_terminal = bool(terminated)
    elif len(result) == 4:  # Compatibility with older Gym versions
        observation, reward, done, info = result
        episode_done = bool(done)
        bootstrap_terminal = bool(done)
    else:
        raise RuntimeError(f"Unexpected environment.step() result length: {len(result)}")
    return (np.asarray(observation, dtype=np.float32), float(reward),
            episode_done, bootstrap_terminal, info)


def require_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit(
            "TensorFlow is required for this lab. Install the dependencies from "
            "requirements.txt (or run: pip install 'tensorflow>=2.15')."
        ) from exc
    return tf


class ReplayBuffer:
    """Simple uniform replay buffer storing (s, a, r, s', terminal)."""
    def __init__(self, capacity: int = 50_000):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.data = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, terminal):
        self.data.append((np.asarray(state, np.float32), int(action), float(reward),
                          np.asarray(next_state, np.float32), bool(terminal)))

    def sample(self, batch_size: int):
        if not 0 < batch_size <= len(self.data):
            raise ValueError("batch_size must be between 1 and replay buffer size")
        indices = np.random.choice(len(self.data), size=batch_size, replace=False)
        batch = [self.data[i] for i in indices]
        states, actions, rewards, next_states, terminals = zip(*batch)
        return (np.asarray(states, np.float32), np.asarray(actions, np.int32),
                np.asarray(rewards, np.float32), np.asarray(next_states, np.float32),
                np.asarray(terminals, np.float32))

    def __len__(self):
        return len(self.data)
