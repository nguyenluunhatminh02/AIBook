"""Simulate a Markov chain and the three-state MDP used in Chapter 18."""
import numpy as np

# Markov chain: each row contains P(next_state | current_state).
TRANSITION = np.array([
    [0.7, 0.3, 0.0, 0.0],
    [0.0, 0.0, 0.9, 0.1],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
], dtype=float)

# Three-state, three-action MDP from the chapter. None means impossible action.
TRANSITION_PROBABILITIES = [
    [[0.7, 0.3, 0.0], [1.0, 0.0, 0.0], [0.8, 0.2, 0.0]],
    [[0.0, 1.0, 0.0], None, [0.0, 0.0, 1.0]],
    [None, [0.8, 0.1, 0.1], None],
]
REWARDS = [
    [[10, 0, 0], [0, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [0, 0, 0], [0, 0, -50]],
    [None, [40, 0, 0], None],
]
POSSIBLE_ACTIONS = [[0, 1, 2], [0, 2], [1]]


def simulate_chain(start_state=0, n_steps=30, seed=42):
    rng = np.random.default_rng(seed)
    states = [start_state]
    for _ in range(n_steps):
        current = states[-1]
        states.append(int(rng.choice(len(TRANSITION), p=TRANSITION[current])))
    return states


def simulate_mdp(start_state=0, n_steps=15, seed=42):
    rng = np.random.default_rng(seed)
    state, trajectory = start_state, []
    for _ in range(n_steps):
        actions = POSSIBLE_ACTIONS[state]
        action = int(rng.choice(actions))
        next_state = int(rng.choice(3, p=TRANSITION_PROBABILITIES[state][action]))
        reward = float(REWARDS[state][action][next_state])
        trajectory.append((state, action, next_state, reward))
        state = next_state
    return trajectory


def main():
    print('Markov chain sample path:')
    print(simulate_chain())
    print('\nRandom MDP trajectory (state, action, next_state, reward):')
    for transition in simulate_mdp():
        print(transition)


if __name__ == '__main__':
    main()
