"""Build and inspect the small neural-network policy used by REINFORCE."""
from common import require_tensorflow


def build_policy(obs_dim=4, n_actions=2):
    tf = require_tensorflow()
    inputs = tf.keras.layers.Input(shape=(obs_dim,))
    x = tf.keras.layers.Dense(5, activation='relu')(inputs)
    if n_actions == 2:
        outputs = tf.keras.layers.Dense(1, activation='sigmoid')(x)
    else:
        outputs = tf.keras.layers.Dense(n_actions, activation='softmax')(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name='policy_network')


def main():
    model = build_policy()
    model.summary()
    sample = [[0.02, -0.01, 0.03, 0.01]]
    print('P(action=left | sample state):', float(model(sample, training=False)[0, 0]))


if __name__ == '__main__':
    main()
