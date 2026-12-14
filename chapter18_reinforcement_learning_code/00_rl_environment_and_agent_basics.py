"""Inspect the agent-environment loop with Gymnasium's CartPole."""
import argparse
from common import make_env, reset_env, step_env, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    set_seed(args.seed)
    env = make_env('CartPole-v1', render_mode='human' if args.render else None)
    try:
        print('Observation space:', env.observation_space)
        print('Action space:', env.action_space)
        for episode in range(args.episodes):
            obs, _ = reset_env(env, seed=args.seed + episode)
            total = 0.0
            for step in range(200):
                action = env.action_space.sample()  # random baseline, not a trained agent
                next_obs, reward, done, _, _ = step_env(env, action)
                total += reward
                if step < 3:
                    print(f'episode={episode} step={step} obs={obs.round(3)} action={action} reward={reward}')
                obs = next_obs
                if done:
                    break
            print(f'episode={episode} random_policy_return={total:.1f}, steps={step + 1}')
    finally:
        env.close()


if __name__ == '__main__':
    main()
