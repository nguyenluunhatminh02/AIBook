"""REINFORCE / policy gradients for CartPole-v1 using modern Gymnasium API."""
import argparse
import numpy as np
from common import make_env, reset_env, step_env, require_tensorflow, set_seed
from importlib import util


def build_policy(tf, obs_dim, n_actions):
    inputs = tf.keras.layers.Input(shape=(obs_dim,))
    x = tf.keras.layers.Dense(16, activation='relu')(inputs)
    outputs = tf.keras.layers.Dense(n_actions, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs)


def run_episode(env, model, gamma, max_steps, rng):
    tf = require_tensorflow()
    obs, _ = reset_env(env)
    states, actions, rewards = [], [], []
    for _ in range(max_steps):
        probs = model(obs[None, :], training=False)[0].numpy()
        probs = np.clip(probs, 1e-8, 1.0)
        probs = probs / probs.sum()
        action = int(rng.choice(len(probs), p=probs))
        states.append(obs.copy())
        actions.append(action)
        obs, reward, done, _, _ = step_env(env, action)
        rewards.append(reward)
        if done:
            break
    returns = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        running = rewards[i] + gamma * running
        returns[i] = running
    if len(returns) > 1:
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
    return np.asarray(states, np.float32), np.asarray(actions, np.int32), returns, float(sum(rewards))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=250)
    parser.add_argument('--gamma', type=float, default=0.95)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-steps', type=int, default=500)
    parser.add_argument('--save', default='outputs/reinforce_cartpole.keras')
    args = parser.parse_args()
    tf = require_tensorflow()
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env = make_env('CartPole-v1')
    model = build_policy(tf, env.observation_space.shape[0], env.action_space.n)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-2)
    history = []
    try:
        for episode in range(args.episodes):
            states, actions, returns, total_reward = run_episode(env, model, args.gamma, args.max_steps, rng)
            # Re-evaluate actions under GradientTape so gradients reach the policy parameters.
            with tf.GradientTape() as tape:
                probabilities = model(states, training=True)
                action_mask = tf.one_hot(actions, env.action_space.n)
                selected_probabilities = tf.reduce_sum(probabilities * action_mask, axis=1)
                log_probs = tf.math.log(selected_probabilities + 1e-8)
                returns_t = tf.convert_to_tensor(returns)
                loss = -tf.reduce_mean(log_probs * returns_t)
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            history.append(total_reward)
            if (episode + 1) % 10 == 0:
                print(f'episode={episode + 1:4d} mean_return_10={np.mean(history[-10:]):.1f} loss={float(loss):.4f}')
    finally:
        env.close()
    model.save(args.save)
    print(f'Saved policy to {args.save}')


if __name__ == '__main__':
    main()
