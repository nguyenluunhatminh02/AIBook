"""Basic Deep Q-Learning for CartPole: online network + uniform replay buffer."""
import argparse
import numpy as np
from common import make_env, reset_env, step_env, ReplayBuffer, require_tensorflow, set_seed


def build_q_network(tf, obs_dim, n_actions):
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(obs_dim,)),
        tf.keras.layers.Dense(32, activation='elu'),
        tf.keras.layers.Dense(32, activation='elu'),
        tf.keras.layers.Dense(n_actions),
    ])


def train_step(tf, model, optimizer, replay, batch_size, gamma):
    states, actions, rewards, next_states, terminals = replay.sample(batch_size)
    next_q = model(next_states, training=False).numpy().max(axis=1)
    targets = rewards + (1.0 - terminals) * gamma * next_q
    action_mask = tf.one_hot(actions, model.output_shape[-1])
    with tf.GradientTape() as tape:
        all_q = model(states, training=True)
        chosen_q = tf.reduce_sum(all_q * action_mask, axis=1)
        loss = tf.reduce_mean(tf.keras.losses.huber(targets, chosen_q))
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return float(loss.numpy())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--warmup', type=int, default=500)
    parser.add_argument('--save', default='outputs/dqn_cartpole.keras')
    args = parser.parse_args()
    tf = require_tensorflow()
    set_seed(args.seed)
    env = make_env('CartPole-v1')
    model = build_q_network(tf, env.observation_space.shape[0], env.action_space.n)
    optimizer = tf.keras.optimizers.Nadam(learning_rate=1e-3)
    replay = ReplayBuffer(20_000)
    global_step, returns = 0, []
    try:
        for episode in range(args.episodes):
            state, _ = reset_env(env, seed=args.seed + episode)
            total, last_loss = 0.0, float('nan')
            for _ in range(500):
                epsilon = max(0.02, 1.0 - global_step / 10_000)
                if np.random.random() < epsilon:
                    action = env.action_space.sample()
                else:
                    action = int(np.argmax(model(state[None], training=False).numpy()[0]))
                next_state, reward, done, terminal, _ = step_env(env, action)
                replay.add(state, action, reward, next_state, terminal)
                state, total = next_state, total + reward
                global_step += 1
                if len(replay) >= max(args.batch_size, args.warmup):
                    last_loss = train_step(tf, model, optimizer, replay, args.batch_size, 0.95)
                if done:
                    break
            returns.append(total)
            if (episode + 1) % 10 == 0:
                print(f'episode={episode+1:4d} mean_return_10={np.mean(returns[-10:]):.1f} epsilon={epsilon:.3f} loss={last_loss:.4f}')
    finally:
        env.close()
    model.save(args.save)
    print(f'Saved DQN to {args.save}')


if __name__ == '__main__':
    main()
