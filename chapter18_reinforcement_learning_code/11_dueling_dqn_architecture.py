"""Build a Dueling DQN model and inspect its value/advantage streams."""
from common import require_tensorflow


def build_dueling_dqn(obs_dim=4, n_actions=2):
    tf = require_tensorflow()

    class CombineValueAdvantage(tf.keras.layers.Layer):
        def call(self, inputs):
            state_value, raw_advantages = inputs
            # Identifiability: center action advantages around their maximum.
            advantages = raw_advantages - tf.reduce_max(raw_advantages, axis=1, keepdims=True)
            return state_value + advantages

    inputs = tf.keras.layers.Input(shape=(obs_dim,))
    x = tf.keras.layers.Dense(32, activation='elu')(inputs)
    x = tf.keras.layers.Dense(32, activation='elu')(x)
    value = tf.keras.layers.Dense(1, name='state_value')(x)
    advantage = tf.keras.layers.Dense(n_actions, name='raw_advantage')(x)
    q_values = CombineValueAdvantage(name='combine_value_advantage')([value, advantage])
    return tf.keras.Model(inputs, q_values, name='dueling_dqn')


def main():
    model = build_dueling_dqn()
    model.summary()
    print('Q-values for one sample:', model([[0.02, 0.01, -0.03, 0.02]], training=False).numpy())


if __name__ == '__main__':
    main()
