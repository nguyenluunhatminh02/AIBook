"""Discounted returns and normalized action advantages (REINFORCE preparation)."""
import argparse
import numpy as np


def discount_rewards(rewards, discount_factor):
    rewards = np.asarray(rewards, dtype=np.float64)
    discounted = rewards.copy()
    for step in range(len(rewards) - 2, -1, -1):
        discounted[step] += discount_factor * discounted[step + 1]
    return discounted


def discount_and_normalize_rewards(all_rewards, discount_factor, eps=1e-8):
    discounted = [discount_rewards(rewards, discount_factor) for rewards in all_rewards]
    if not discounted:
        return []
    flat = np.concatenate(discounted)
    mean, std = flat.mean(), flat.std()
    return [(episode - mean) / (std + eps) for episode in discounted]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gamma', type=float, default=0.8)
    args = parser.parse_args()
    print('discount_rewards([10, 0, -50]):')
    print(discount_rewards([10, 0, -50], args.gamma))
    print('\nNormalized returns for two example episodes:')
    for values in discount_and_normalize_rewards([[10, 0, -50], [10, 20]], args.gamma):
        print(np.round(values, 6))


if __name__ == '__main__':
    main()
