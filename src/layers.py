"""
Neural-network layers written from scratch on top of raw TensorFlow ops.

No `tf.keras.layers` are used anywhere in this project. Every layer:
  * owns its parameters as plain `tf.Variable`s,
  * initialises them itself (He / Glorot initialisation implemented by hand),
  * implements its forward pass with low-level `tf.nn` / `tf.math` ops.

Everything subclasses `tf.Module`, so variables are tracked automatically and
can be saved with `tf.train.Checkpoint` / `tf.saved_model`.
"""

import math

import tensorflow as tf


# --------------------------------------------------------------------------- #
# Initialisers
# --------------------------------------------------------------------------- #
def he_normal(shape, fan_in, seed=None):
    """Kaiming/He normal init (truncated) - correct for ReLU/SiLU networks."""
    std = math.sqrt(2.0 / fan_in)
    # A truncated normal with stddev s has an actual std of ~0.8796*s.
    return tf.random.truncated_normal(shape, stddev=std / 0.87962566, seed=seed)


def glorot_uniform(shape, fan_in, fan_out, seed=None):
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return tf.random.uniform(shape, -limit, limit, seed=seed)


# --------------------------------------------------------------------------- #
# Activations
# --------------------------------------------------------------------------- #
def silu(x):
    """SiLU / Swish: x * sigmoid(x)."""
    return x * tf.math.sigmoid(x)


def relu(x):
    return tf.math.maximum(x, 0.0)


def hard_sigmoid(x):
    return tf.clip_by_value(x / 6.0 + 0.5, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Core layers
# --------------------------------------------------------------------------- #
class Conv2D(tf.Module):
    """2-D convolution: y = x * W (+ b). Supports stride, groups via depthwise."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding="SAME",
                 use_bias=False, name=None):
        super().__init__(name=name)
        self.stride = stride
        self.padding = padding
        k = kernel_size
        fan_in = k * k * in_ch
        with self.name_scope:
            self.kernel = tf.Variable(
                he_normal([k, k, in_ch, out_ch], fan_in), name="kernel")
            self.bias = (tf.Variable(tf.zeros([out_ch]), name="bias")
                         if use_bias else None)

    def __call__(self, x):
        y = tf.nn.conv2d(x, self.kernel,
                         strides=[1, self.stride, self.stride, 1],
                         padding=self.padding)
        if self.bias is not None:
            y = y + self.bias
        return y


class DepthwiseConv2D(tf.Module):
    """Depthwise convolution: one k x k filter per input channel."""

    def __init__(self, channels, kernel_size=3, stride=1, name=None):
        super().__init__(name=name)
        self.stride = stride
        k = kernel_size
        with self.name_scope:
            self.kernel = tf.Variable(
                he_normal([k, k, channels, 1], k * k), name="kernel")

    def __call__(self, x):
        return tf.nn.depthwise_conv2d(
            x, self.kernel, strides=[1, self.stride, self.stride, 1],
            padding="SAME")


class Dense(tf.Module):
    """Fully connected layer: y = xW + b."""

    def __init__(self, in_features, out_features, use_bias=True, init="glorot",
                 name=None):
        super().__init__(name=name)
        with self.name_scope:
            if init == "he":
                w = he_normal([in_features, out_features], in_features)
            else:
                w = glorot_uniform([in_features, out_features],
                                   in_features, out_features)
            self.kernel = tf.Variable(w, name="kernel")
            self.bias = (tf.Variable(tf.zeros([out_features]), name="bias")
                         if use_bias else None)

    def __call__(self, x):
        y = tf.linalg.matmul(x, self.kernel)
        if self.bias is not None:
            y = y + self.bias
        return y


class BatchNorm(tf.Module):
    """
    Batch normalisation (Ioffe & Szegedy, 2015) implemented by hand.

    training=True : normalise with batch statistics, update running averages.
    training=False: normalise with the running (population) statistics.
    """

    def __init__(self, channels, momentum=0.99, eps=1e-3, gamma_init=1.0,
                 name=None):
        super().__init__(name=name)
        self.momentum = momentum
        self.eps = eps
        with self.name_scope:
            self.gamma = tf.Variable(tf.fill([channels], gamma_init), name="gamma")
            self.beta = tf.Variable(tf.zeros([channels]), name="beta")
            self.moving_mean = tf.Variable(tf.zeros([channels]),
                                           trainable=False, name="moving_mean")
            self.moving_var = tf.Variable(tf.ones([channels]),
                                          trainable=False, name="moving_var")

    def __call__(self, x, training=False):
        if training:
            axes = list(range(len(x.shape) - 1))  # all axes except channels
            mean = tf.math.reduce_mean(x, axis=axes)
            var = tf.math.reduce_mean(tf.math.square(x - mean), axis=axes)
            m = self.momentum
            self.moving_mean.assign(m * self.moving_mean + (1.0 - m) * mean)
            self.moving_var.assign(m * self.moving_var + (1.0 - m) * var)
        else:
            mean, var = self.moving_mean, self.moving_var
        inv = tf.math.rsqrt(var + self.eps) * self.gamma
        return x * inv + (self.beta - mean * inv)


class Dropout(tf.Module):
    """Inverted dropout."""

    def __init__(self, rate, name=None):
        super().__init__(name=name)
        self.rate = rate

    def __call__(self, x, training=False):
        if not training or self.rate <= 0.0:
            return x
        keep = 1.0 - self.rate
        mask = tf.cast(tf.random.uniform(tf.shape(x)) < keep, x.dtype)
        return x * mask / keep


def drop_path(x, rate, training):
    """Stochastic depth: randomly drop the whole residual branch per sample."""
    if not training or rate <= 0.0:
        return x
    keep = 1.0 - rate
    shape = [tf.shape(x)[0], 1, 1, 1]
    mask = tf.math.floor(keep + tf.random.uniform(shape, dtype=x.dtype))
    return x / keep * mask


def max_pool(x, size=3, stride=2):
    return tf.nn.max_pool2d(x, ksize=size, strides=stride, padding="SAME")


def avg_pool(x, size=2, stride=2):
    return tf.nn.avg_pool2d(x, ksize=size, strides=stride, padding="SAME")


def global_avg_pool(x):
    return tf.math.reduce_mean(x, axis=[1, 2])


def global_max_pool(x):
    return tf.math.reduce_max(x, axis=[1, 2])


# --------------------------------------------------------------------------- #
# Composite blocks
# --------------------------------------------------------------------------- #
class ConvBNAct(tf.Module):
    """Conv -> BatchNorm -> SiLU."""

    def __init__(self, in_ch, out_ch, k=3, stride=1, act=True, name=None):
        super().__init__(name=name)
        self.act = act
        with self.name_scope:
            self.conv = Conv2D(in_ch, out_ch, k, stride, name="conv")
            self.bn = BatchNorm(out_ch, name="bn")

    def __call__(self, x, training=False):
        x = self.bn(self.conv(x), training)
        return silu(x) if self.act else x


class SqueezeExcite(tf.Module):
    """
    Squeeze-and-Excitation channel attention (Hu et al., 2018).
    Learns a per-channel gate from global context.
    """

    def __init__(self, channels, reduction=4, name=None):
        super().__init__(name=name)
        hidden = max(8, channels // reduction)
        with self.name_scope:
            self.fc1 = Conv2D(channels, hidden, 1, use_bias=True, name="fc1")
            self.fc2 = Conv2D(hidden, channels, 1, use_bias=True, name="fc2")

    def __call__(self, x):
        s = tf.math.reduce_mean(x, axis=[1, 2], keepdims=True)
        s = silu(self.fc1(s))
        s = tf.math.sigmoid(self.fc2(s))
        return x * s


class SpatialAttention(tf.Module):
    """
    CBAM-style spatial attention (Woo et al., 2018): where in the image to look.
    Particularly useful for localising a tumour inside an MRI slice.
    """

    def __init__(self, kernel_size=7, name=None):
        super().__init__(name=name)
        with self.name_scope:
            self.conv = Conv2D(2, 1, kernel_size, use_bias=True, name="conv")

    def __call__(self, x):
        avg = tf.math.reduce_mean(x, axis=-1, keepdims=True)
        mx = tf.math.reduce_max(x, axis=-1, keepdims=True)
        gate = tf.math.sigmoid(self.conv(tf.concat([avg, mx], axis=-1)))
        return x * gate


class ResidualSEBlock(tf.Module):
    """
    Pre-activation-free bottleneck-less residual block:

        x ──► Conv3x3-BN-SiLU ──► Conv3x3-BN ──► SE ──► SA ──► (+) ──► SiLU
        └───────────────── shortcut (identity / AvgPool+1x1 conv) ──┘

    The last BN gamma is zero-initialised so every block starts as identity,
    which makes very deep from-scratch training stable.
    """

    def __init__(self, in_ch, out_ch, stride=1, drop_path_rate=0.0,
                 use_spatial=True, name=None):
        super().__init__(name=name)
        self.stride = stride
        self.drop_path_rate = drop_path_rate
        with self.name_scope:
            self.conv1 = ConvBNAct(in_ch, out_ch, 3, stride, name="conv1")
            self.conv2 = Conv2D(out_ch, out_ch, 3, 1, name="conv2")
            self.bn2 = BatchNorm(out_ch, gamma_init=0.0, name="bn2")
            self.se = SqueezeExcite(out_ch, name="se")
            self.sa = SpatialAttention(name="sa") if use_spatial else None
            self.needs_proj = stride != 1 or in_ch != out_ch
            if self.needs_proj:
                self.proj = Conv2D(in_ch, out_ch, 1, 1, name="proj")
                self.proj_bn = BatchNorm(out_ch, name="proj_bn")

    def __call__(self, x, training=False):
        shortcut = x
        if self.needs_proj:
            if self.stride > 1:
                # ResNet-D style: average-pool then 1x1 conv (no info thrown away)
                shortcut = avg_pool(shortcut, self.stride, self.stride)
            shortcut = self.proj_bn(self.proj(shortcut), training)

        y = self.conv1(x, training)
        y = self.bn2(self.conv2(y), training)
        y = self.se(y)
        if self.sa is not None:
            y = self.sa(y)
        y = drop_path(y, self.drop_path_rate, training)
        return silu(y + shortcut)
