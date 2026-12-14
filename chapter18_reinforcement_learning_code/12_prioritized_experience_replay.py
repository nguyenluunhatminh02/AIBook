"""A compact proportional Prioritized Experience Replay (PER) buffer."""
import numpy as np


class PrioritizedReplayBuffer:
    def __init__(self, capacity=10_000, alpha=0.6, epsilon=1e-6):
        if capacity <= 0 or alpha < 0:
            raise ValueError('capacity must be positive and alpha must be non-negative')
        self.capacity, self.alpha, self.epsilon = capacity, alpha, epsilon
        self.data, self.priorities = [], np.zeros(capacity, dtype=np.float64)
        self.next_idx = 0

    def add(self, experience):
        max_priority = self.priorities.max() if self.data else 1.0
        if len(self.data) < self.capacity:
            self.data.append(experience)
        else:
            self.data[self.next_idx] = experience
        self.priorities[self.next_idx] = max_priority
        self.next_idx = (self.next_idx + 1) % self.capacity

    def sample(self, batch_size, beta=0.4, rng=None):
        if not 0 < batch_size <= len(self.data):
            raise ValueError('invalid batch_size')
        rng = rng or np.random.default_rng()
        active = self.priorities[:len(self.data)]
        scaled = np.power(active + self.epsilon, self.alpha)
        probabilities = scaled / scaled.sum()
        indices = rng.choice(len(self.data), size=batch_size, replace=True, p=probabilities)
        weights = np.power(len(self.data) * probabilities[indices], -beta)
        weights /= weights.max()
        return [self.data[i] for i in indices], indices, weights.astype(np.float32), probabilities

    def update_priorities(self, indices, td_errors):
        for idx, error in zip(indices, td_errors):
            self.priorities[int(idx)] = abs(float(error)) + self.epsilon

    def __len__(self):
        return len(self.data)


def main():
    rng = np.random.default_rng(42)
    replay = PrioritizedReplayBuffer(capacity=8)
    for i in range(8): replay.add({'id': i})
    replay.update_priorities([0, 1, 2, 3, 4, 5, 6, 7], [0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 2.0, 5.0])
    experiences, indices, weights, probabilities = replay.sample(5, beta=0.4, rng=rng)
    print('Sampled IDs:', [e['id'] for e in experiences])
    print('Indices:', indices)
    print('Importance weights:', np.round(weights, 4))
    print('Sampling probabilities:', np.round(probabilities, 4))


if __name__ == '__main__':
    main()
