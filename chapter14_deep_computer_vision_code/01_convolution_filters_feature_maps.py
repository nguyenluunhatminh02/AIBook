"""Chapter 14 / Lab 01: apply simple edge filters and inspect feature maps."""
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf


def make_test_image(size=64):
    image = np.zeros((size, size, 1), dtype=np.float32)
    image[:, size // 3:size // 3 + 3, 0] = 1.0
    image[size // 2:size // 2 + 3, :, 0] = 1.0
    return image[None, ...]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', default='outputs/01_feature_maps.png')
    args = parser.parse_args()
    import matplotlib.pyplot as plt

    image = make_test_image()
    # Sobel-like vertical and horizontal edge kernels.
    kernels = np.array([
        [[[-1.]], [[0.]], [[1.]]],
        [[[-1.]], [[0.]], [[1.]]],
        [[[-1.]], [[0.]], [[1.]]],
    ], dtype=np.float32)
    vertical = np.transpose(kernels, (0, 1, 2, 3))
    horizontal = np.transpose(kernels, (1, 0, 2, 3))
    filters = np.concatenate([vertical, horizontal], axis=-1)
    conv = tf.keras.layers.Conv2D(2, 3, padding='same', use_bias=False)
    conv.build(image.shape)
    conv.set_weights([filters])
    feature_maps = conv(image).numpy()[0]

    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    axes[0].imshow(image[0, :, :, 0], cmap='gray'); axes[0].set_title('Input')
    axes[1].imshow(feature_maps[:, :, 0], cmap='gray'); axes[1].set_title('Vertical-edge response')
    axes[2].imshow(feature_maps[:, :, 1], cmap='gray'); axes[2].set_title('Horizontal-edge response')
    for ax in axes: ax.axis('off')
    fig.tight_layout()
    output = Path(args.save); output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140); print(f'Saved {output}')


if __name__ == '__main__':
    main()
