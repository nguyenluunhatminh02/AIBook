"""Compact reference: other RL methods briefly surveyed at the end of Chapter 18."""
ALGORITHMS = {
    'AlphaGo / AlphaZero / MuZero': 'Monte Carlo Tree Search combined with learned policy/value or model components.',
    'Actor-Critic': 'Policy network (actor) uses estimates from a value/Q network (critic).',
    'A3C': 'Multiple agents explore in parallel and asynchronously update shared parameters.',
    'A2C': 'Synchronous Advantage Actor-Critic; batches updates across agents/trajectories.',
    'SAC': 'Actor-Critic that optimizes reward and policy entropy to encourage exploration.',
    'PPO': 'Policy optimization with a clipped objective to limit excessively large updates.',
    'Curiosity-based exploration': 'Adds an intrinsic reward for novel or surprising state transitions.',
    'Open-Ended Learning / POET': 'Progressively generates and solves increasingly challenging environments.',
}


def main():
    for name, description in ALGORITHMS.items():
        print(f'{name}: {description}')


if __name__ == '__main__':
    main()
