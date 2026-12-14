"""17.5 extensions described in the chapter: progressive growing and StyleGAN ideas.

This file provides reusable educational components (fade-in stage, minibatch stddev,
equalized dense, pixelwise normalization, noise injection, AdaIN, mapping network,
and a small 32x32 StyleGAN-inspired generator). It is not a full high-resolution
StyleGAN training implementation.
"""
from __future__ import annotations
from common import get_tf


def build_stylegan_components(latent_dim=128, style_dim=128, channels=128, image_size=32):
    tf = get_tf(); L = tf.keras.layers

    @tf.keras.utils.register_keras_serializable(package="Chapter17")
    class PixelwiseNorm(L.Layer):
        def call(self, inputs):
            return inputs / tf.sqrt(tf.reduce_mean(tf.square(inputs), axis=-1, keepdims=True) + 1e-8)

    @tf.keras.utils.register_keras_serializable(package="Chapter17")
    class NoiseInjection(L.Layer):
        def build(self, input_shape):
            self.scale = self.add_weight(name="noise_scale", shape=(int(input_shape[-1]),), initializer="zeros", trainable=True)
            super().build(input_shape)
        def call(self, inputs, training=None):
            features, noise = inputs
            noise = tf.cast(noise, features.dtype)
            return features + noise * self.scale[None, None, None, :]

    @tf.keras.utils.register_keras_serializable(package="Chapter17")
    class AdaIN(L.Layer):
        def call(self, inputs):
            features, style = inputs
            mean, variance = tf.nn.moments(features, axes=[1, 2], keepdims=True)
            normalized = (features - mean) / tf.sqrt(variance + 1e-8)
            scale, bias = tf.split(style, 2, axis=-1)
            return normalized * (1.0 + scale[:, None, None, :]) + bias[:, None, None, :]

    @tf.keras.utils.register_keras_serializable(package="Chapter17")
    class EqualizedDense(L.Layer):
        def __init__(self, units, gain=2.0, **kwargs):
            super().__init__(**kwargs); self.units = int(units); self.gain = float(gain)
        def build(self, input_shape):
            fan_in = int(input_shape[-1])
            self.kernel = self.add_weight(name="kernel", shape=(fan_in, self.units), initializer="random_normal", trainable=True)
            self.bias = self.add_weight(name="bias", shape=(self.units,), initializer="zeros", trainable=True)
            self.scale = self.gain ** 0.5 / max(fan_in, 1) ** 0.5
            super().build(input_shape)
        def call(self, inputs):
            return tf.matmul(inputs, self.kernel * self.scale) + self.bias
        def get_config(self):
            c = super().get_config(); c.update({"units": self.units, "gain": self.gain}); return c

    @tf.keras.utils.register_keras_serializable(package="Chapter17")
    class LearnedConstant(L.Layer):
        def __init__(self, height=4, width=4, channels=128, **kwargs):
            super().__init__(**kwargs); self.height=int(height); self.width=int(width); self.channels=int(channels)
        def build(self, input_shape):
            self.constant = self.add_weight(name="constant", shape=(1,self.height,self.width,self.channels), initializer="random_normal", trainable=True)
            super().build(input_shape)
        def call(self, inputs):
            return tf.tile(self.constant, [tf.shape(inputs)[0], 1, 1, 1])
        def get_config(self):
            c=super().get_config(); c.update({"height":self.height,"width":self.width,"channels":self.channels}); return c

    # Mapping network: z -> w, matching the eight-layer MLP idea described for StyleGAN.
    z = L.Input(shape=(latent_dim,), name="z")
    w = PixelwiseNorm()(z)
    for i in range(8):
        w = EqualizedDense(style_dim, name=f"mapping_dense_{i+1}")(w)
        w = L.LeakyReLU(negative_slope=0.2)(w)
    mapping = tf.keras.Model(z, w, name="style_mapping_network")

    # Minimal synthesis network at 4x4 -> 8x8 -> 16x16 -> 32x32.
    # A shared 32x32 noise map is resized at each scale for this compact demo.
    w_in = L.Input(shape=(style_dim,), name="w")
    noise_in = L.Input(shape=(image_size, image_size, 1), name="style_noise")
    x = LearnedConstant(4, 4, channels, name="learned_constant")(w_in)
    resolution = 4
    for block, ch in enumerate([channels, channels // 2, channels // 4], start=1):
        style = EqualizedDense(2 * ch, gain=1.0, name=f"style_affine_{block}")(w_in)
        x = L.UpSampling2D(interpolation="nearest")(x)
        x = L.Conv2D(ch, 3, padding="same")(x)
        noise_scale = L.Resizing(resolution * 2, resolution * 2, interpolation="bilinear")(noise_in)
        # One Gaussian noise channel is broadcast over channels and scaled per feature map.
        x = NoiseInjection(name=f"noise_injection_{block}")([x, noise_scale])
        x = AdaIN(name=f"adain_{block}")([x, style])
        x = L.LeakyReLU(negative_slope=0.2)(x)
        resolution *= 2
    rgb = L.Conv2D(1, 1, activation="tanh", name="to_rgb")(x)
    synthesis = tf.keras.Model([w_in, noise_in], rgb, name="style_synthesis_demo")

    z2 = L.Input(shape=(latent_dim,), name="latent_z")
    noise2 = L.Input(shape=(image_size, image_size, 1), name="synthesis_noise")
    image = synthesis([mapping(z2), noise2])
    style_generator = tf.keras.Model([z2, noise2], image, name="stylegan_inspired_generator")
    return mapping, synthesis, style_generator


def minibatch_stddev_layer():
    tf = get_tf()
    class MinibatchStdDev(tf.keras.layers.Layer):
        """Adds a feature map containing a batch-level diversity statistic."""
        def call(self, inputs):
            std = tf.math.reduce_std(inputs, axis=0, keepdims=True)
            value = tf.reduce_mean(std)
            shape = tf.shape(inputs)
            extra = tf.ones([shape[0], shape[1], shape[2], 1], dtype=inputs.dtype) * value
            return tf.concat([inputs, extra], axis=-1)
    return MinibatchStdDev()


def progressive_fade_in(old_rgb, new_rgb, alpha):
    """Blend the upsampled previous RGB output with a new-resolution RGB output."""
    tf = get_tf()
    old_rgb = tf.image.resize(old_rgb, tf.shape(new_rgb)[1:3], method="nearest")
    return (1.0 - alpha) * old_rgb + alpha * new_rgb


def mix_style_vectors(styles_a, styles_b, cutoff):
    """Apply style-mixing regularization: use styles_a before cutoff and styles_b after it.

    styles_a/styles_b are [batch, num_style_levels, style_dim].
    """
    tf = get_tf()
    return tf.concat([styles_a[:, :cutoff, :], styles_b[:, cutoff:, :]], axis=1)
