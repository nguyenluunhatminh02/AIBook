"""Bellman value iteration and Q-value iteration for the chapter's MDP."""
import numpy as np
from common import set_seed
from importlib.util import spec_from_file_location, module_from_spec

# Keep the MDP definition explicit here so this script can run on its own.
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


def value_iteration(gamma=0.90, n_iterations=50):
    values = np.zeros(3, dtype=float)
    history = [values.copy()]
    for _ in range(n_iterations):
        previous = values.copy()
        for state, actions in enumerate(ACTIONS):
            candidates = []
            for action in actions:
                p = np.asarray(P[state][action], dtype=float)
                r = np.asarray(R[state][action], dtype=float)
                candidates.append(np.sum(p * (r + gamma * previous)))
            values[state] = max(candidates)
        history.append(values.copy())
    return values, np.asarray(history)


def q_value_iteration(gamma=0.90, n_iterations=50):
    q_values = np.full((3, 3), -np.inf, dtype=float)
    for state, actions in enumerate(ACTIONS):
        q_values[state, actions] = 0.0
    history = [q_values.copy()]
    for _ in range(n_iterations):
        previous = q_values.copy()
        for state, actions in enumerate(ACTIONS):
            for action in actions:
                p = np.asarray(P[state][action], dtype=float)
                r = np.asarray(R[state][action], dtype=float)
                q_values[state, action] = np.sum(p * (r + gamma * np.max(previous, axis=1)))
        history.append(q_values.copy())
    policy = np.argmax(q_values, axis=1)
    return q_values, policy, history


def main():
    set_seed(42)
    values, _ = value_iteration()
    q_values, policy, _ = q_value_iteration()
    print('Optimal state values:', np.round(values, 6))
    print('Q-values (impossible actions = -inf):\n', np.round(q_values, 6))
    print('Optimal action by state:', policy)
    print('Expected chapter Q-values approximately:\n[[18.9189, 17.0270, 13.6216], [0, -inf, -4.8797], [-inf, 50.1337, -inf]]')


if __name__ == '__main__':
    main()
