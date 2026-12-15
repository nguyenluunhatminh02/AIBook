"""Temporal-difference learning and tabular Q-learning on the chapter MDP."""
import numpy as np
from common import set_seed

P = [
    [[0.7, 0.3, 0.0], [1.0, 0.0, 0.0], [0.8, 0.2, 0.0]],
    [[0.0, 1.0, 0.0], None, [0.0, 0.0, 1.0]],
    [None, [0.8, 0.1, 0.1], None],
]
R = [
    [[10, 0, 0], [0, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [0, 0, 0], [0, 0, -50]],
    [None, [40, 0, 0], None],
]
ACTIONS = [[0, 1, 2], [0, 2], [1]]


def sample_transition(state, action, rng):
    next_state = int(rng.choice(3, p=P[state][action]))
    reward = float(R[state][action][next_state])
    return next_state, reward


def q_learning(n_steps=20_000, gamma=0.90, alpha0=0.05, decay=0.0005, epsilon=0.15, seed=42):
    rng = np.random.default_rng(seed)
    q = np.full((3, 3), -np.inf, dtype=float)
    for state, actions in enumerate(ACTIONS):
        q[state, actions] = 0.0
    state = 0
    for t in range(n_steps):
        if rng.random() < epsilon:
            action = int(rng.choice(ACTIONS[state]))
        else:
            action = int(ACTIONS[state][np.argmax(q[state, ACTIONS[state]])])
        next_state, reward = sample_transition(state, action, rng)
        next_value = np.max(q[next_state, ACTIONS[next_state]])
        alpha = alpha0 / (1 + t * decay)
        q[state, action] += alpha * (reward + gamma * next_value - q[state, action])
        state = next_state
    policy = [int(actions[np.argmax(q[s, actions])]) for s, actions in enumerate(ACTIONS)]
    return q, np.asarray(policy)


def td_state_value(n_steps=20_000, gamma=0.90, alpha=0.05, seed=42):
    """A simple on-policy TD(0) estimate under a fixed, valid policy.

    Policy [0, 2, 1] keeps the chain moving (0 -> 1 -> 2 -> 0). Policy
    [0, 0, 1] would be a trap: action 0 at state 1 stays in state 1 forever
    with reward 0, so TD visits collapse onto that absorbing state.
    """
    rng = np.random.default_rng(seed)
    policy = [0, 2, 1]
    values = np.zeros(3, dtype=float)
    state = 0
    for _ in range(n_steps):
        action = policy[state]
        next_state, reward = sample_transition(state, action, rng)
        values[state] += alpha * (reward + gamma * values[next_state] - values[state])
        state = next_state
    return values


def main():
    q, policy = q_learning()
    print('Learned Q-values:\n', np.round(q, 3))
    print('Learned greedy policy:', policy)
    print('TD(0) value estimates for fixed policy [0, 2, 1]:', np.round(td_state_value(), 3))


if __name__ == '__main__':
    main()
