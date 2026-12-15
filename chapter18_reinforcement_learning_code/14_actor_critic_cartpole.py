"""A compact Actor-Critic example for CartPole (policy + state-value baseline)."""
import argparse
import numpy as np
from common import make_env, reset_env, step_env, require_tensorflow, set_seed


def build_actor_critic(tf, obs_dim, n_actions):
    inputs = tf.keras.layers.Input(shape=(obs_dim,))
    x = tf.keras.layers.Dense(64, activation='relu')(inputs)
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    policy = tf.keras.layers.Dense(n_actions, activation='softmax', name='policy')(x)
    value = tf.keras.layers.Dense(1, name='value')(x)
    return tf.keras.Model(inputs, [policy, value])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=250)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save', default='outputs/actor_critic_cartpole.keras')
    args = parser.parse_args()
    tf = require_tensorflow(); set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env = make_env('CartPole-v1')
    model = build_actor_critic(tf, env.observation_space.shape[0], env.action_space.n)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    returns = []
    try:
        for episode in range(args.episodes):
            state, _ = reset_env(env, seed=args.seed + episode)
            states, actions, rewards, values = [], [], [], []
            for _ in range(500):
                probs, value = model(state[None], training=False)
                p = np.clip(probs.numpy()[0], 1e-8, 1.0); p /= p.sum()
                action = int(rng.choice(env.action_space.n, p=p))
                next_state, reward, done, _, _ = step_env(env, action)
                states.append(state); actions.append(action); rewards.append(reward)
                values.append(float(value.numpy()[0, 0]))
                state = next_state
                if done: break
            # Monte-Carlo returns as a simple value target; advantage = return - critic estimate.
            returns_to_go = np.zeros(len(rewards), np.float32); running = 0.0
            for i in range(len(rewards) - 1, -1, -1):
                running = rewards[i] + 0.99 * running; returns_to_go[i] = running
            states_t = tf.convert_to_tensor(np.asarray(states, np.float32))
            actions_t = tf.convert_to_tensor(actions, tf.int32)
            returns_t = tf.convert_to_tensor(returns_to_go)
            with tf.GradientTape() as tape:
                probs, predicted_values = model(states_t, training=True)
                predicted_values = tf.squeeze(predicted_values, axis=1)
                action_mask = tf.one_hot(actions_t, env.action_space.n)
                selected_log_probs = tf.math.log(tf.reduce_sum(probs * action_mask, axis=1) + 1e-8)
                advantages = returns_t - tf.stop_gradient(predicted_values)
                actor_loss = -tf.reduce_mean(selected_log_probs * advantages)
                critic_loss = tf.reduce_mean(tf.square(returns_t - predicted_values))
                entropy = -tf.reduce_mean(tf.reduce_sum(probs * tf.math.log(probs + 1e-8), axis=1))
                loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            returns.append(float(sum(rewards)))
            if (episode + 1) % 10 == 0:
                print(f'episode={episode+1:4d} mean_return_10={np.mean(returns[-10:]):.1f} actor={float(actor_loss):.4f} critic={float(critic_loss):.4f}')
    finally:
        env.close()
    model.save(args.save)
    print(f'Saved Actor-Critic to {args.save}')


if __name__ == '__main__':
    main()
