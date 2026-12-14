"""Compare epsilon-greedy exploration with a simple count-based bonus."""
import numpy as np


def epsilon_greedy(q_values, epsilon, rng=None):
    rng = rng or np.random.default_rng()
    if rng.random() < epsilon:
        return int(rng.integers(len(q_values)))
    return int(np.argmax(q_values))


def count_bonus_action(q_values, counts, curiosity=1.0):
    bonus = curiosity / (1.0 + counts)
    return int(np.argmax(q_values + bonus))


def run_demo(seed=42, steps=30):
    rng = np.random.default_rng(seed)
    q = np.array([0.2, 0.4, 0.35, 0.1])
    counts = np.zeros(4, dtype=int)
    eps_actions = []
    bonus_actions = []
    for t in range(steps):
        eps_actions.append(epsilon_greedy(q, epsilon=max(0.05, 1 - t / steps), rng=rng))
        action = count_bonus_action(q, counts)
        bonus_actions.append(action)
        counts[action] += 1
    print('Epsilon-greedy sample actions:', eps_actions)
    print('Count-bonus sample actions:', bonus_actions)
    print('Counts after count-bonus exploration:', counts)


if __name__ == '__main__':
    run_demo()
