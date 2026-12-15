"""Chapter exercise: REINFORCE on LunarLander-v3 (requires Box2D)."""
import argparse
import numpy as np
from common import make_env, reset_env, step_env, require_tensorflow, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--env-id', default='LunarLander-v3')
    parser.add_argument('--save', default='outputs/lunarlander_reinforce.keras')
    args = parser.parse_args()
    tf = require_tensorflow(); set_seed(args.seed)
    try:
        env = make_env(args.env_id)
    except SystemExit as exc:
        raise SystemExit(str(exc) + "\nFor LunarLander install: pip install 'gymnasium[box2d]'")
    rng = np.random.default_rng(args.seed)
    inputs = tf.keras.layers.Input(shape=env.observation_space.shape)
    x = tf.keras.layers.Dense(128, activation='relu')(inputs)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    outputs = tf.keras.layers.Dense(env.action_space.n, activation='softmax')(x)
    policy = tf.keras.Model(inputs, outputs)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    recent = []
    try:
        for episode in range(args.episodes):
            state, _ = reset_env(env, seed=args.seed + episode)
            states, actions, rewards = [], [], []
            for _ in range(1000):
                probs = policy(state[None], training=False).numpy()[0]
                probs = np.clip(probs, 1e-8, 1); probs /= probs.sum()
                action = int(rng.choice(env.action_space.n, p=probs))
                next_state, reward, done, _, _ = step_env(env, action)
                states.append(state); actions.append(action); rewards.append(reward)
                state = next_state
                if done: break
            discounted = np.zeros(len(rewards), np.float32); running = 0.0
            for i in range(len(rewards)-1, -1, -1):
                running = rewards[i] + 0.99 * running; discounted[i] = running
            discounted = (discounted - discounted.mean()) / (discounted.std() + 1e-8)
            with tf.GradientTape() as tape:
                probs = policy(np.asarray(states, np.float32), training=True)
                mask = tf.one_hot(actions, env.action_space.n)
                logp = tf.math.log(tf.reduce_sum(probs * mask, axis=1) + 1e-8)
                loss = -tf.reduce_mean(logp * discounted)
            grads = tape.gradient(loss, policy.trainable_variables)
            optimizer.apply_gradients(zip(grads, policy.trainable_variables))
            total = float(sum(rewards)); recent.append(total)
            if (episode + 1) % 10 == 0:
                print(f'episode={episode+1:4d} mean_return_10={np.mean(recent[-10:]):.1f}')
    finally:
        env.close()
    policy.save(args.save)
    print(f'Saved {args.save}')


if __name__ == '__main__':
    main()
