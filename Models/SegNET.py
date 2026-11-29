# Models/SegNET.py
import tensorflow as tf
from tensorflow.keras import layers, Model


class MaxPoolingWithArgmax2D(layers.Layer):
    """
    MaxPool 2D that also returns argmax indices (mask) for unpooling.
    """
    def __init__(self, pool_size=(2, 2), strides=(2, 2), padding="SAME", **kwargs):
        super().__init__(**kwargs)
        self.pool_size = pool_size
        self.strides = strides
        self.padding = padding

    def call(self, inputs):
        # tf.nn.max_pool_with_argmax expects ksize/strides length 4
        ksize = [1, self.pool_size[0], self.pool_size[1], 1]
        strides = [1, self.strides[0], self.strides[1], 1]

        # include_batch_in_index=False so indices are per-sample
        pooled, argmax = tf.nn.max_pool_with_argmax(
            inputs,
            ksize=ksize,
            strides=strides,
            padding=self.padding,
            include_batch_in_index=False,
        )
        # argmax dtype often int64; keep it
        return pooled, argmax

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {
                "pool_size": self.pool_size,
                "strides": self.strides,
                "padding": self.padding,
            }
        )
        return cfg


class MaxUnpooling2D(layers.Layer):
    """
    Unpool using argmax indices from tf.nn.max_pool_with_argmax.
    No need to pass output_shape; it is inferred from mask and pool_size.
    """
    def __init__(self, pool_size=(2, 2), **kwargs):
        super().__init__(**kwargs)
        self.pool_size = pool_size

    def call(self, inputs):
        updates, mask = inputs  # updates: (B, H, W, C), mask: same shape
        updates_shape = tf.shape(updates)

        batch_size = updates_shape[0]
        in_h = updates_shape[1]
        in_w = updates_shape[2]
        channels = updates_shape[3]

        out_h = in_h * self.pool_size[0]
        out_w = in_w * self.pool_size[1]

        # Flatten updates and mask
        flat_updates = tf.reshape(updates, [-1])

        # mask is indices into flattened output per-batch (without batch offset)
        # We must add batch offsets.
        mask = tf.cast(mask, tf.int64)

        # Compute total output elements per sample
        out_elems_per_sample = tf.cast(out_h * out_w * channels, tf.int64)

        # Create batch offsets: [0, 1, 2, ...] repeated for each position
        # positions per sample = in_h*in_w*channels
        positions_per_sample = tf.cast(in_h * in_w * channels, tf.int64)

        batch_range = tf.reshape(tf.range(batch_size, dtype=tf.int64), [batch_size, 1])
        batch_offsets = batch_range * out_elems_per_sample  # (B,1)

        batch_offsets = tf.tile(batch_offsets, [1, positions_per_sample])  # (B, P)
        batch_offsets = tf.reshape(batch_offsets, [-1])  # (B*P,)

        flat_mask = tf.reshape(mask, [-1]) + batch_offsets  # (B*P,)

        # Scatter into flattened output
        out_flat_size = tf.cast(batch_size, tf.int64) * out_elems_per_sample
        out_flat = tf.scatter_nd(
            indices=tf.reshape(flat_mask, [-1, 1]),
            updates=flat_updates,
            shape=[out_flat_size],
        )

        out = tf.reshape(out_flat, [batch_size, out_h, out_w, channels])
        return out

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"pool_size": self.pool_size})
        return cfg


def conv_block(x, filters, n_convs, name):
    for i in range(n_convs):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv{i+1}")(x)
        x = layers.BatchNormalization(name=f"{name}_bn{i+1}")(x)
        x = layers.Activation("relu", name=f"{name}_relu{i+1}")(x)
    return x


def build_segnet(
    input_shape=(128, 128, 1),
    num_classes=1,
    base_filters=16,
    encoder_convs=(2, 2, 3, 3),
    decoder_convs=(3, 3, 2, 2),
    output_activation="sigmoid",
):
    assert len(encoder_convs) == len(decoder_convs), "encoder_convs and decoder_convs must have same length"

    inputs = layers.Input(shape=input_shape, name="input")
    x = inputs

    pool_masks = []
    filters_list = [base_filters * (2 ** i) for i in range(len(encoder_convs))]

    # Encoder
    for stage, (filters, n_convs) in enumerate(zip(filters_list, encoder_convs), start=1):
        x = conv_block(x, filters, n_convs, name=f"enc{stage}")
        x, mask = MaxPoolingWithArgmax2D(name=f"pool{stage}")(x)
        pool_masks.append(mask)

    # Decoder
    for stage, (filters, n_convs) in enumerate(zip(reversed(filters_list), decoder_convs), start=1):
        mask = pool_masks.pop()

        # IMPORTANT: match channels between x and mask before unpool
        mask_c = mask.shape[-1]
        x_c = x.shape[-1]

        # mask_c biasanya integer yang sudah fixed
        if (mask_c is not None) and (x_c is not None) and (x_c != mask_c):
            x = layers.Conv2D(int(mask_c), 1, padding="same", use_bias=False, name=f"proj_unpool{stage}")(x)
            x = layers.BatchNormalization(name=f"proj_unpool{stage}_bn")(x)
            x = layers.Activation("relu", name=f"proj_unpool{stage}_relu")(x)

        x = MaxUnpooling2D(name=f"unpool{stage}")([x, mask])
        x = conv_block(x, filters, n_convs, name=f"dec{stage}")

    outputs = layers.Conv2D(
        num_classes,
        kernel_size=1,
        padding="same",
        activation=output_activation,
        name="logits",
    )(x)

    return Model(inputs, outputs, name="SegNet2D")
