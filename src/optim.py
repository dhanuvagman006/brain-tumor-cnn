"""
Optimiser, learning-rate schedule and loss - written from scratch.
"""

import math

import tensorflow as tf


class WarmupCosine:
    """Linear warm-up followed by cosine decay to `min_lr`."""

    def __init__(self, base_lr, total_steps, warmup_steps, min_lr=1e-6):
        self.base_lr = base_lr
        self.total = total_steps
        self.warmup = max(1, warmup_steps)
        self.min_lr = min_lr

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warm = self.base_lr * step / self.warmup
        progress = (step - self.warmup) / max(1, self.total - self.warmup)
        progress = tf.clip_by_value(progress, 0.0, 1.0)
        cos = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
            1.0 + tf.math.cos(math.pi * progress))
        return tf.where(step < self.warmup, warm, cos)


class AdamW(tf.Module):
    """
    Adam with decoupled weight decay (Loshchilov & Hutter, 2019).

        m_t = b1*m + (1-b1)*g
        v_t = b2*v + (1-b2)*g^2
        w  -= lr * ( m_hat / (sqrt(v_hat)+eps) + wd*w )

    Weight decay is applied only to conv / dense kernels (rank >= 2), not to
    biases or BatchNorm parameters.
    """

    def __init__(self, variables, schedule, weight_decay=0.05,
                 beta1=0.9, beta2=0.999, eps=1e-8, clip_norm=5.0, name="adamw"):
        super().__init__(name=name)
        self.vars = list(variables)
        self.schedule = schedule
        self.wd = weight_decay
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.clip_norm = clip_norm
        self.step = tf.Variable(0, dtype=tf.int64, trainable=False, name="step")
        with self.name_scope:
            self.m = [tf.Variable(tf.zeros_like(v), trainable=False) for v in self.vars]
            self.v = [tf.Variable(tf.zeros_like(v), trainable=False) for v in self.vars]
        self.decay_mask = [len(v.shape) >= 2 for v in self.vars]

    @property
    def lr(self):
        return self.schedule(self.step)

    def apply(self, grads):
        if self.clip_norm:
            grads, _ = tf.clip_by_global_norm(grads, self.clip_norm)
        self.step.assign_add(1)
        t = tf.cast(self.step, tf.float32)
        lr = self.schedule(self.step)
        bc1 = 1.0 - tf.math.pow(self.b1, t)
        bc2 = 1.0 - tf.math.pow(self.b2, t)
        for g, var, m, v, decay in zip(grads, self.vars, self.m, self.v,
                                       self.decay_mask):
            if g is None:
                continue
            m.assign(self.b1 * m + (1.0 - self.b1) * g)
            v.assign(self.b2 * v + (1.0 - self.b2) * tf.math.square(g))
            update = (m / bc1) / (tf.math.sqrt(v / bc2) + self.eps)
            if decay:
                update = update + self.wd * var
            var.assign_sub(lr * update)
        return lr


class EMA(tf.Module):
    """Exponential moving average of weights - usually a free accuracy boost."""

    def __init__(self, variables, decay=0.999, name="ema"):
        super().__init__(name=name)
        self.src = list(variables)
        self.decay = decay
        with self.name_scope:
            self.shadow = [tf.Variable(v, trainable=False) for v in self.src]
        self._backup = None

    def update(self, decay=None):
        d = self.decay if decay is None else decay
        for s, v in zip(self.shadow, self.src):
            s.assign(d * s + (1.0 - d) * v)

    def swap_in(self):
        """Temporarily load EMA weights into the model."""
        self._backup = [tf.identity(v) for v in self.src]
        for s, v in zip(self.shadow, self.src):
            v.assign(s)

    def swap_out(self):
        for b, v in zip(self._backup, self.src):
            v.assign(b)
        self._backup = None


def cross_entropy(labels_onehot, logits, label_smoothing=0.0, class_weights=None):
    """Softmax cross-entropy with label smoothing, from log-sum-exp."""
    n = tf.cast(tf.shape(logits)[-1], logits.dtype)
    if label_smoothing > 0:
        labels_onehot = labels_onehot * (1.0 - label_smoothing) + label_smoothing / n
    log_probs = logits - tf.math.reduce_logsumexp(logits, axis=-1, keepdims=True)
    loss = -tf.math.reduce_sum(labels_onehot * log_probs, axis=-1)
    if class_weights is not None:
        loss = loss * tf.math.reduce_sum(labels_onehot * class_weights, axis=-1)
    return tf.math.reduce_mean(loss)
