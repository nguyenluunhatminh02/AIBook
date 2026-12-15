"""Combine Double DQN targets, a Dueling network, and proportional PER on CartPole."""
import argparse
import numpy as np
from common import make_env, reset_env, step_env, require_tensorflow, set_seed
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path

# Import the PER implementation by sibling module path.
per_path = Path(__file__).with_name('12_prioritized_experience_replay.py')
per_spec = spec_from_file_location('per_module', per_path)
PER = module_from_spec(per_spec)
per_spec.loader.exec_module(PER)
PrioritizedReplayBuffer = PER.PrioritizedReplayBuffer


def build_model(tf, obs_dim, n_actions):
    class Combine(tf.keras.layers.Layer):
        def call(self, inputs):
            v, a = inputs
            return v + a - tf.reduce_mean(a, axis=1, keepdims=True)
    inputs = tf.keras.layers.Input(shape=(obs_dim,))
    x = tf.keras.layers.Dense(64, activation='elu')(inputs)
    x = tf.keras.layers.Dense(64, activation='elu')(x)
    value = tf.keras.layers.Dense(1)(x)
    advantage = tf.keras.layers.Dense(n_actions)(x)
    return tf.keras.Model(inputs, Combine()([value, advantage]))


def train_batch(tf, online, target, optimizer, replay, batch_size, gamma, beta):
    experiences, indices, weights, _ = replay.sample(batch_size, beta=beta)
    states = np.asarray([e[0] for e in experiences], np.float32)
    actions = np.asarray([e[1] for e in experiences], np.int32)
    rewards = np.asarray([e[2] for e in experiences], np.float32)
    next_states = np.asarray([e[3] for e in experiences], np.float32)
    terminals = np.asarray([e[4] for e in experiences], np.float32)
    online_next = online(next_states, training=False)
    best_actions = tf.argmax(online_next, axis=1, output_type=tf.int32)
    target_next = target(next_states, training=False)
    next_mask = tf.one_hot(best_actions, online.output_shape[-1])
    next_q = tf.reduce_sum(target_next * next_mask, axis=1)
    y = rewards + (1 - terminals) * gamma * next_q
    action_mask = tf.one_hot(actions, online.output_shape[-1])
    with tf.GradientTape() as tape:
        q = tf.reduce_sum(online(states, training=True) * action_mask, axis=1)
        td = y - q
        td_error = y - q
        abs_error = tf.abs(td_error)
        # Per-sample Huber loss (delta=1) so PER importance weights apply individually.
        per_sample_loss = tf.where(abs_error <= 1.0, 0.5 * tf.square(td_error), abs_error - 0.5)
        loss = tf.reduce_mean(tf.convert_to_tensor(weights) * per_sample_loss)
    grads = tape.gradient(loss, online.trainable_variables)
    optimizer.apply_gradients(zip(grads, online.trainable_variables))
    replay.update_priorities(indices, td.numpy())
    return float(loss.numpy())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save', default='outputs/double_dueling_per_cartpole.keras')
    args = parser.parse_args()
    tf = require_tensorflow(); set_seed(args.seed)
    env = make_env('CartPole-v1')
    online = build_model(tf, env.observation_space.shape[0], env.action_space.n)
    target = build_model(tf, env.observation_space.shape[0], env.action_space.n)
    target.set_weights(online.get_weights())
    optimizer = tf.keras.optimizers.Adam(learning_rate=5e-4)
    replay = PrioritizedReplayBuffer(20_000)
    steps, returns = 0, []
    try:
        for episode in range(args.episodes):
            state, _ = reset_env(env, seed=args.seed + episode); total = 0.0
            for _ in range(500):
                epsilon = max(0.03, 1 - steps / 12_000)
                action = env.action_space.sample() if np.random.random() < epsilon else int(np.argmax(online(state[None], training=False).numpy()[0]))
                next_state, reward, done, terminal, _ = step_env(env, action)
                replay.add((state, action, reward, next_state, terminal))
                state, total = next_state, total + reward; steps += 1
                if len(replay) >= 512:
                    beta = min(1.0, 0.4 + 0.6 * steps / 20_000)
                    loss = train_batch(tf, online, target, optimizer, replay, 32, 0.95, beta)
                if done: break
            if (episode + 1) % 20 == 0: target.set_weights(online.get_weights())
            returns.append(total)
            if (episode + 1) % 10 == 0:
                print(f'episode={episode+1:4d} mean_return_10={np.mean(returns[-10:]):.1f} epsilon={epsilon:.3f}')
    finally:
        env.close()
    online.save(args.save)
    print(f'Saved Double Dueling DQN + PER to {args.save}')


if __name__ == '__main__':
    main()
