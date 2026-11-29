import tensorflow as tf
import numpy as np

from tensorflow.keras.layers import (
    Layer, Input, Conv2D, Dense, Reshape,
    GlobalAveragePooling2D, MaxPooling2D,
    UpSampling2D, Dropout, concatenate, Resizing
)
from tensorflow.keras.models import Model


# ====================== PATCH-BASED SHAPE AWARE ATTENTION ======================
class ShapeAwareAttention(Layer):
    """
    Patch-based attention (TF2 safe)
    FIX:
    - sizes/strides untuk tf.image.extract_patches harus Python int, bukan tensor
    - output shape stabil untuk Keras tracing
    """

    def __init__(self, channels, patch_size=16, max_gain=0.5, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.patch_size = int(patch_size)
        self.max_gain = float(max_gain)

        self.reduced_dim = max(8, channels // 16)

        self.query_conv = Conv2D(self.reduced_dim, 1, padding="same", use_bias=False)
        self.key_conv   = Conv2D(self.reduced_dim, 1, padding="same", use_bias=False)
        self.value_conv = Conv2D(self.reduced_dim, 1, padding="same", use_bias=False)

        self.output_conv = Conv2D(channels, 1, padding="same")

        self.gamma = self.add_weight(
            name="gamma", shape=(1,), initializer="zeros", trainable=True
        )

    def call(self, inputs):
        if isinstance(inputs, (list, tuple)):
            image_features, shape_features = inputs
        else:
            total_channels = tf.shape(inputs)[-1]
            split_idx = total_channels // 2
            image_features = inputs[..., :split_idx]
            shape_features = inputs[..., split_idx:]

        # dynamic dims ok (tensor)
        batch = tf.shape(image_features)[0]
        H = tf.shape(image_features)[1]
        W = tf.shape(image_features)[2]
        C = tf.shape(image_features)[3]

        # IMPORTANT: python ints for extract_patches
        ph = self.patch_size
        pw = self.patch_size

        # valid patch condition (tensor bool)
        nH = H // ph
        nW = W // pw
        has_patches = tf.logical_and(nH > 0, nW > 0)

        def patch_attention():
            img_p = tf.image.extract_patches(
                images=image_features,
                sizes=[1, ph, pw, 1],
                strides=[1, ph, pw, 1],
                rates=[1, 1, 1, 1],
                padding="VALID"
            )
            shp_p = tf.image.extract_patches(
                images=shape_features,
                sizes=[1, ph, pw, 1],
                strides=[1, ph, pw, 1],
                rates=[1, 1, 1, 1],
                padding="VALID"
            )

            nH2 = tf.shape(img_p)[1]
            nW2 = tf.shape(img_p)[2]

            img5 = tf.reshape(img_p, [batch, nH2, nW2, ph * pw, C])
            shp5 = tf.reshape(shp_p, [batch, nH2, nW2, ph * pw, C])

            img_pool = tf.reduce_mean(img5, axis=3)
            shp_pool = tf.reduce_mean(shp5, axis=3)

            q = self.query_conv(img_pool)
            k = self.key_conv(shp_pool)
            v = self.value_conv(shp_pool)

            qf = tf.reshape(q, [batch, -1, self.reduced_dim])
            kf = tf.reshape(k, [batch, -1, self.reduced_dim])
            vf = tf.reshape(v, [batch, -1, self.reduced_dim])

            energy = tf.matmul(qf, kf, transpose_b=True) / tf.sqrt(tf.cast(self.reduced_dim, tf.float32))
            attn = tf.nn.softmax(energy, axis=-1)

            out = tf.matmul(attn, vf)
            out = tf.reshape(out, [batch, nH2, nW2, self.reduced_dim])

            out = self.output_conv(out)
            out = tf.image.resize(out, [H, W], method="bilinear")

            g = self.max_gain * tf.sigmoid(self.gamma)
            return image_features + g * out

        def fallback_attention():
            attn_map = tf.sigmoid(shape_features)
            out = image_features * attn_map
            g = self.max_gain * tf.sigmoid(self.gamma)
            return image_features + g * out

        return tf.cond(has_patches, patch_attention, fallback_attention)

    def compute_output_shape(self, input_shape):
        # output sama dengan image_features shape
        if isinstance(input_shape, (list, tuple)):
            return input_shape[0]
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "channels": self.channels,
            "patch_size": self.patch_size,
            "max_gain": self.max_gain
        })
        return cfg


# ====================== CHANNEL-WISE ATTENTION ======================
class ChannelWiseAttention(Layer):
    def __init__(self, channels, reduction=8, max_gain=0.5, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.reduction = reduction
        self.max_gain = float(max_gain)

        self.mlp1 = Dense(max(1, channels // reduction), activation="relu", use_bias=False)
        self.mlp2 = Dense(channels, use_bias=False)

        self.gamma = self.add_weight(
            name="gamma", shape=(1,), initializer="zeros", trainable=True
        )

    def call(self, inputs):
        if isinstance(inputs, (list, tuple)):
            image_features, shape_features = inputs
        else:
            total_channels = tf.shape(inputs)[-1]
            split_idx = total_channels // 2
            image_features = inputs[..., :split_idx]
            shape_features = inputs[..., split_idx:]

        b = tf.shape(image_features)[0]
        pooled = tf.reduce_mean(shape_features, axis=[1, 2])
        w = self.mlp1(pooled)
        w = self.mlp2(w)
        w = tf.sigmoid(w)
        w = tf.reshape(w, [b, 1, 1, self.channels])

        out = image_features * w
        g = self.max_gain * tf.sigmoid(self.gamma)
        return image_features + g * out

    def compute_output_shape(self, input_shape):
        if isinstance(input_shape, (list, tuple)):
            return input_shape[0]
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "channels": self.channels,
            "reduction": self.reduction,
            "max_gain": self.max_gain
        })
        return cfg


# ====================== SHAPE EMBEDDING NETWORK ======================
class ShapeEmbeddingNetwork(Layer):
    def __init__(self, embedding_dim=64, **kwargs):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim

    def build(self, input_shape):
        self.conv1 = Conv2D(16, 3, padding="same", activation="relu")
        self.pool1 = MaxPooling2D(2)

        self.conv2 = Conv2D(32, 3, padding="same", activation="relu")
        self.pool2 = MaxPooling2D(2)

        self.conv3 = Conv2D(64, 3, padding="same", activation="relu")
        self.pool3 = MaxPooling2D(2)

        self.gap = GlobalAveragePooling2D()
        self.fc = Dense(self.embedding_dim, activation="tanh")
        super().build(input_shape)

    def call(self, x):
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        x = self.gap(x)
        x = self.fc(x)
        return x

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.embedding_dim)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"embedding_dim": self.embedding_dim})
        return cfg


# ====================== MAIN MODEL ======================
def ShapeAwareUNet(
    input_shape=(128, 128, 1),
    ker_init="he_normal",
    dropout=0.25,
    use_shape_prior=True
):
    H, W, _ = input_shape

    inp = Input(shape=input_shape, name="input_image")

    if use_shape_prior:
        emb = ShapeEmbeddingNetwork(name="shape_embedding")(inp)

        base_h = max(1, H // 8)
        base_w = max(1, W // 8)

        dense = Dense(base_h * base_w * 32, activation="relu")(emb)
        base = Reshape((base_h, base_w, 32))(dense)

        shp_bott = Conv2D(256, 1, padding="same", name="shape_bottleneck")(base)

        shp_for_conv1 = Conv2D(32,  1, padding="same", name="shape_for_conv1")(Resizing(H, W)(shp_bott))
        shp_for_conv2 = Conv2D(64,  1, padding="same", name="shape_for_conv2")(Resizing(H // 2, W // 2)(shp_bott))
        shp_for_conv3 = Conv2D(128, 1, padding="same", name="shape_for_conv3")(Resizing(H // 4, W // 4)(shp_bott))
        shp_for_conv4 = Conv2D(256, 1, padding="same", name="shape_for_conv4")(Resizing(H // 8, W // 8)(shp_bott))

    conv1 = Conv2D(32, 3, activation="relu", padding="same", kernel_initializer=ker_init)(inp)
    conv1 = Conv2D(32, 3, activation="relu", padding="same", kernel_initializer=ker_init)(conv1)
    if use_shape_prior:
        conv1 = ChannelWiseAttention(32, reduction=8, max_gain=0.5, name="att1_cw")([conv1, shp_for_conv1])
    pool1 = MaxPooling2D((2, 2))(conv1)

    conv2 = Conv2D(64, 3, activation="relu", padding="same", kernel_initializer=ker_init)(pool1)
    conv2 = Conv2D(64, 3, activation="relu", padding="same", kernel_initializer=ker_init)(conv2)
    if use_shape_prior:
        conv2 = ShapeAwareAttention(64, patch_size=16, max_gain=0.5, name="att2_patch")([conv2, shp_for_conv2])
    pool2 = MaxPooling2D((2, 2))(conv2)

    conv3 = Conv2D(128, 3, activation="relu", padding="same", kernel_initializer=ker_init)(pool2)
    conv3 = Conv2D(128, 3, activation="relu", padding="same", kernel_initializer=ker_init)(conv3)
    if use_shape_prior:
        conv3 = ShapeAwareAttention(128, patch_size=16, max_gain=0.5, name="att3_patch")([conv3, shp_for_conv3])
    pool3 = MaxPooling2D((2, 2))(conv3)

    conv4 = Conv2D(256, 3, activation="relu", padding="same", kernel_initializer=ker_init)(pool3)
    conv4 = Conv2D(256, 3, activation="relu", padding="same", kernel_initializer=ker_init)(conv4)
    if use_shape_prior:
        conv4 = ShapeAwareAttention(256, patch_size=8, max_gain=0.5, name="att4_patch")([conv4, shp_for_conv4])
    conv4 = Dropout(dropout)(conv4)

    up5 = Conv2D(128, 2, activation="relu", padding="same", kernel_initializer=ker_init)(UpSampling2D((2, 2))(conv4))
    merge5 = concatenate([conv3, up5], axis=3)
    conv5 = Conv2D(128, 3, activation="relu", padding="same", kernel_initializer=ker_init)(merge5)
    conv5 = Conv2D(128, 3, activation="relu", padding="same", kernel_initializer=ker_init)(conv5)

    up6 = Conv2D(64, 2, activation="relu", padding="same", kernel_initializer=ker_init)(UpSampling2D((2, 2))(conv5))
    merge6 = concatenate([conv2, up6], axis=3)
    conv6 = Conv2D(64, 3, activation="relu", padding="same", kernel_initializer=ker_init)(merge6)
    conv6 = Conv2D(64, 3, activation="relu", padding="same", kernel_initializer=ker_init)(conv6)

    up7 = Conv2D(32, 2, activation="relu", padding="same", kernel_initializer=ker_init)(UpSampling2D((2, 2))(conv6))
    merge7 = concatenate([conv1, up7], axis=3)
    conv7 = Conv2D(32, 3, activation="relu", padding="same", kernel_initializer=ker_init)(merge7)
    conv7 = Conv2D(32, 3, activation="relu", padding="same", kernel_initializer=ker_init)(conv7)

    prior_logit = np.log(0.001 / (1 - 0.001))
    out = Conv2D(
        1, 1,
        activation="sigmoid",
        bias_initializer=tf.keras.initializers.Constant(prior_logit),
        name="segmentation_output"
    )(conv7)

    return Model(inputs=inp, outputs=out, name="ShapeAwareUNet_ShapePriorFixed")
