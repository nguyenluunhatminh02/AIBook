"""Chapter 14 exercise extension: basic neural style transfer with VGG19.

Usage: python 14_neural_style_transfer_optional.py --content content.jpg --style style.jpg
Requires internet on first run to download VGG19 ImageNet weights.
"""
import argparse
from pathlib import Path
import tensorflow as tf

STYLE_LAYERS = ['block1_conv1', 'block2_conv1', 'block3_conv1', 'block4_conv1', 'block5_conv1']
CONTENT_LAYER = 'block5_conv2'


def load_image(path, max_dim=512):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.convert_image_dtype(image, tf.float32)
    shape = tf.cast(tf.shape(image)[:2], tf.float32)
    scale = max_dim / tf.reduce_max(shape)
    new_shape = tf.cast(shape * scale, tf.int32)
    return tf.image.resize(image, new_shape)[tf.newaxis, ...]


def gram_matrix(features):
    channels = tf.shape(features)[-1]
    x = tf.reshape(features, [-1, channels])
    gram = tf.matmul(x, x, transpose_a=True)
    n = tf.cast(tf.shape(x)[0] * tf.shape(x)[1], tf.float32)
    return gram / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--content', required=True)
    parser.add_argument('--style', required=True)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--style-weight', type=float, default=1e-2)
    parser.add_argument('--content-weight', type=float, default=1e4)
    args = parser.parse_args()

    content = load_image(args.content)
    style = load_image(args.style)
    vgg = tf.keras.applications.VGG19(include_top=False, weights='imagenet')
    outputs = [vgg.get_layer(name).output for name in STYLE_LAYERS + [CONTENT_LAYER]]
    extractor = tf.keras.Model(vgg.input, outputs)
    style_proc = tf.keras.applications.vgg19.preprocess_input(style * 255.0)
    content_proc = tf.keras.applications.vgg19.preprocess_input(content * 255.0)
    style_features = extractor(style_proc)
    content_features = extractor(content_proc)[-1]
    style_targets = [gram_matrix(feature) for feature in style_features[:-1]]

    generated = tf.Variable(content)
    optimizer = tf.keras.optimizers.Adam(learning_rate=4.0)
    for step in range(args.steps):
        with tf.GradientTape() as tape:
            generated_proc = tf.keras.applications.vgg19.preprocess_input(generated * 255.0)
            generated_features = extractor(generated_proc)
            style_loss = tf.add_n([
                tf.reduce_mean(tf.square(gram_matrix(generated_features[i]) - style_targets[i]))
                for i in range(len(STYLE_LAYERS))
            ]) / len(STYLE_LAYERS)
            content_loss = tf.reduce_mean(tf.square(generated_features[-1] - content_features))
            total_loss = args.style_weight * style_loss + args.content_weight * content_loss
        gradients = tape.gradient(total_loss, generated)
        optimizer.apply_gradients([(gradients, generated)])
        generated.assign(tf.clip_by_value(generated, 0.0, 1.0))
        if (step + 1) % 50 == 0:
            print(f'Step {step + 1}/{args.steps} | total={float(total_loss):.4f} style={float(style_loss):.4f} content={float(content_loss):.4f}')

    output = Path('outputs/style_transfer.png'); output.parent.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.save_img(str(output), generated[0])
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
