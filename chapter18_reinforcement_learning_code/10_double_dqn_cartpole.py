"""Double DQN: online network selects next action, target network evaluates it."""
import argparse
import numpy as np
from common import make_env, reset_env, step_env, ReplayBuffer, require_tensorflow, set_seed


def build_model(tf, obs_dim, n_actions):
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(obs_dim,)),
        tf.keras.layers.Dense(32, activation='elu'),
        tf.keras.layers.Dense(32, activation='elu'),
        tf.keras.layers.Dense(n_actions),
    ])


def double_dqn_targets(tf, online, target, next_states, rewards, terminals, gamma):
    online_next = online(next_states, training=False)
    best_actions = tf.argmax(online_next, axis=1, output_type=tf.int32)
    target_next = target(next_states, training=False)
    best_mask = tf.one_hot(best_actions, target.output_shape[-1])
    best_q = tf.reduce_sum(target_next * best_mask, axis=1)
    return rewards + (1.0 - terminals) * gamma * best_q


def train_batch(tf, online, target, optimizer, batch, gamma):
    states, actions, rewards, next_states, terminals = batch
    y = double_dqn_targets(tf, online, target, next_states, rewards, terminals, gamma)
    mask = tf.one_hot(actions, online.output_shape[-1])
    with tf.GradientTape() as tape:
        q = tf.reduce_sum(online(states, training=True) * mask, axis=1)
        loss = tf.reduce_mean(tf.keras.losses.huber(y, q))
    grads = tape.gradient(loss, online.trainable_variables)
    optimizer.apply_gradients(zip(grads, online.trainable_variables))
    return float(loss.numpy())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=350)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save', default='outputs/double_dqn_cartpole.keras')
    args = parser.parse_args()
    tf = require_tensorflow(); set_seed(args.seed)
    env = make_env('CartPole-v1')
    online = build_model(tf, env.observation_space.shape[0], env.action_space.n)
    target = build_model(tf, env.observation_space.shape[0], env.action_space.n)
    target.set_weights(online.get_weights())
    optimizer = tf.keras.optimizers.Nadam(learning_rate=1e-3)
    replay = ReplayBuffer(20_000); steps = 0; returns = []
    try:
        for episode in range(args.episodes):
            state, _ = reset_env(env, seed=args.seed + episode); total = 0.0
            for _ in range(500):
                epsilon = max(0.02, 1 - steps / 10_000)
                action = env.action_space.sample() if np.random.random() < epsilon else int(np.argmax(online(state[None], training=False).numpy()[0]))
                next_state, reward, done, terminal, _ = step_env(env, action)
                replay.add(state, action, reward, next_state, terminal)
                state, total = next_state, total + reward; steps += 1
                if len(replay) >= 512:
                    batch = replay.sample(32)
                    loss = train_batch(tf, online, target, optimizer, batch, 0.95)
                if done: break
            if (episode + 1) % 20 == 0: target.set_weights(online.get_weights())
            returns.append(total)
            if (episode + 1) % 10 == 0:
                print(f'episode={episode+1:4d} mean_return_10={np.mean(returns[-10:]):.1f} epsilon={epsilon:.3f}')
    finally:
        env.close()
    online.save(args.save)
    print(f'Saved Double DQN to {args.save}')


if __name__ == '__main__':
    main()
