"""
NeuroResNet: a residual CNN with Squeeze-Excitation + spatial attention,
built entirely from the hand-written layers in `layers.py`.

    Input  (224 x 224 x 1 grayscale MRI)
    Stem   3 x Conv3x3 (32, 32, 64)  stride 2        -> 112 x 112
           MaxPool 3x3 stride 2                       ->  56 x  56
    Stage1 2 x ResidualSEBlock(64)                    ->  56 x  56
    Stage2 2 x ResidualSEBlock(128), first stride 2   ->  28 x  28
    Stage3 3 x ResidualSEBlock(256), first stride 2   ->  14 x  14
    Stage4 2 x ResidualSEBlock(384), first stride 2   ->   7 x   7
    Head   Conv1x1(768)-BN-SiLU -> [GAP || GMP] -> Dropout -> Dense(num_classes)
"""

import tensorflow as tf

from layers import (BatchNorm, ConvBNAct, Conv2D, Dense, Dropout,
                    ResidualSEBlock, global_avg_pool, global_max_pool,
                    max_pool, silu)

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


class NeuroResNet(tf.Module):

    def __init__(self, num_classes=4, in_channels=1,
                 widths=(64, 128, 256, 384), depths=(2, 2, 3, 2),
                 head_width=768, dropout=0.35, drop_path=0.1, name="neuroresnet"):
        super().__init__(name=name)
        self.num_classes = num_classes
        self.in_channels = in_channels

        with self.name_scope:
            # ---- stem ----
            self.stem = [
                ConvBNAct(in_channels, 32, 3, 2, name="stem1"),
                ConvBNAct(32, 32, 3, 1, name="stem2"),
                ConvBNAct(32, widths[0], 3, 1, name="stem3"),
            ]

            # ---- residual stages (stochastic depth grows linearly) ----
            total = sum(depths)
            self.blocks = []
            idx, in_ch = 0, widths[0]
            for s, (w, d) in enumerate(zip(widths, depths)):
                for b in range(d):
                    stride = 2 if (b == 0 and s > 0) else 1
                    rate = drop_path * idx / max(1, total - 1)
                    self.blocks.append(ResidualSEBlock(
                        in_ch, w, stride, rate,
                        use_spatial=(s >= 1),  # spatial attn from stage 2 on
                        name=f"s{s + 1}b{b + 1}"))
                    in_ch = w
                    idx += 1

            # ---- head ----
            self.head_conv = ConvBNAct(in_ch, head_width, 1, 1, name="head_conv")
            self.dropout = Dropout(dropout, name="dropout")
            self.classifier = Dense(head_width * 2, num_classes, name="classifier")

    def features(self, x, training=False):
        """Return the final spatial feature map (used by Grad-CAM)."""
        for layer in self.stem:
            x = layer(x, training)
        x = max_pool(x, 3, 2)
        for blk in self.blocks:
            x = blk(x, training)
        return self.head_conv(x, training)

    def classify(self, fmap, training=False):
        pooled = tf.concat([global_avg_pool(fmap), global_max_pool(fmap)], -1)
        return self.classifier(self.dropout(pooled, training))

    def __call__(self, x, training=False):
        return self.classify(self.features(x, training), training)

    # A traced, input-signature-fixed entry point for SavedModel export.
    @tf.function(input_signature=[tf.TensorSpec([None, None, None, 1], tf.float32)])
    def serve(self, images):
        logits = self(images, training=False)
        return {"logits": logits, "probabilities": tf.nn.softmax(logits)}


def count_params(model):
    return int(sum(tf.size(v).numpy() for v in model.trainable_variables))


if __name__ == "__main__":
    m = NeuroResNet()
    out = m(tf.zeros([2, 224, 224, 1]), training=True)
    print("output:", out.shape, "| trainable params:", f"{count_params(m):,}")
