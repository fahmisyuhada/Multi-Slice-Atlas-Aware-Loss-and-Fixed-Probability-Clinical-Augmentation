import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    BatchNormalization,
    Activation,
    Dropout,
    MaxPooling2D,
    UpSampling2D,
    GlobalAveragePooling2D,
    AveragePooling2D,
    Reshape,
    Concatenate,
)
from tensorflow.keras.models import Model


def conv_bn_relu(x, filters, k=3, s=1, ker_init="he_normal", use_bn=True):
    x = Conv2D(filters, k, strides=s, padding="same", kernel_initializer=ker_init, use_bias=not use_bn)(x)
    if use_bn:
        x = BatchNormalization()(x)
    x = Activation("relu")(x)
    return x


def residual_block(x, filters, s=1, ker_init="he_normal"):
    """
    Simple ResNet-like basic block (2x3x3 conv).
    """
    shortcut = x

    x = conv_bn_relu(x, filters, k=3, s=s, ker_init=ker_init, use_bn=True)
    x = Conv2D(filters, 3, strides=1, padding="same", kernel_initializer=ker_init, use_bias=False)(x)
    x = BatchNormalization()(x)

    # match channels / spatial if needed
    if shortcut.shape[-1] != filters or s != 1:
        shortcut = Conv2D(filters, 1, strides=s, padding="same", kernel_initializer=ker_init, use_bias=False)(shortcut)
        shortcut = BatchNormalization()(shortcut)

    x = tf.keras.layers.Add()([x, shortcut])
    x = Activation("relu")(x)
    return x


def make_backbone(x, ker_init="he_normal", dropout=0.0):
    """
    Lightweight ResNet-ish encoder.
    Output stride roughly 16 (downsample 4 times).
    """
    x = conv_bn_relu(x, 64, k=3, s=1, ker_init=ker_init, use_bn=True)
    x = conv_bn_relu(x, 64, k=3, s=1, ker_init=ker_init, use_bn=True)
    x = MaxPooling2D(pool_size=(2, 2))(x)  # /2

    # stage 1
    x = residual_block(x, 64, s=1, ker_init=ker_init)
    x = residual_block(x, 64, s=1, ker_init=ker_init)

    # stage 2
    x = residual_block(x, 128, s=2, ker_init=ker_init)  # /4
    x = residual_block(x, 128, s=1, ker_init=ker_init)

    # stage 3
    x = residual_block(x, 256, s=2, ker_init=ker_init)  # /8
    x = residual_block(x, 256, s=1, ker_init=ker_init)

    # stage 4
    x = residual_block(x, 512, s=2, ker_init=ker_init)  # /16
    x = residual_block(x, 512, s=1, ker_init=ker_init)

    if dropout and dropout > 0:
        x = Dropout(dropout)(x)

    return x


def pyramid_pooling_module(x, out_channels=512, bin_sizes=(1, 2, 3, 6), ker_init="he_normal"):
    """
    PSPNet Pyramid Pooling Module (PPM).
    Using AveragePooling2D + UpSampling2D (size inferred by ratios).
    """
    h = x.shape[1]
    w = x.shape[2]
    if h is None or w is None:
        raise ValueError("Input spatial dims must be known (set fixed input_shape like (H,W,C)).")

    concat_features = [x]
    for b in bin_sizes:
        # pool to (b,b)
        pool_h = max(1, h // b)
        pool_w = max(1, w // b)

        p = AveragePooling2D(pool_size=(pool_h, pool_w), strides=(pool_h, pool_w), padding="same")(x)
        p = conv_bn_relu(p, out_channels // len(bin_sizes), k=1, s=1, ker_init=ker_init, use_bn=True)

        # upsample back to (h,w)
        up_h = int(np.ceil(h / p.shape[1]))
        up_w = int(np.ceil(w / p.shape[2]))
        p = UpSampling2D(size=(up_h, up_w))(p)

        # crop if overshoot (rare, but can happen due to ceil)
        p = tf.keras.layers.Cropping2D(
            cropping=((0, max(0, p.shape[1] - h)), (0, max(0, p.shape[2] - w)))
        )(p)

        concat_features.append(p)

    x = Concatenate(axis=-1)(concat_features)
    x = conv_bn_relu(x, out_channels, k=3, s=1, ker_init=ker_init, use_bn=True)
    return x


def PSPNet_2D(
    input_shape=(256, 256, 1),
    ker_init="he_normal",
    dropout=0.2,
    ppm_bins=(1, 2, 3, 6),
    ppm_channels=512,
    decoder_channels=256,
    pos_prior=0.001,
):
    """
    PSPNet-style segmentation network for binary mask output.
    Fixed input_shape recommended so PPM pooling sizes are well-defined.
    """
    inputs = Input(shape=input_shape)

    # Encoder / backbone
    feat = make_backbone(inputs, ker_init=ker_init, dropout=dropout)

    # PPM
    ppm = pyramid_pooling_module(feat, out_channels=ppm_channels, bin_sizes=ppm_bins, ker_init=ker_init)

    # Simple decoder head: upsample back to input resolution (x16)
    x = conv_bn_relu(ppm, decoder_channels, k=3, s=1, ker_init=ker_init, use_bn=True)
    x = Dropout(dropout)(x)

    x = UpSampling2D(size=(2, 2))(x)  # /8
    x = conv_bn_relu(x, decoder_channels // 2, k=3, s=1, ker_init=ker_init, use_bn=True)

    x = UpSampling2D(size=(2, 2))(x)  # /4
    x = conv_bn_relu(x, decoder_channels // 4, k=3, s=1, ker_init=ker_init, use_bn=True)

    x = UpSampling2D(size=(2, 2))(x)  # /2
    x = conv_bn_relu(x, decoder_channels // 8, k=3, s=1, ker_init=ker_init, use_bn=True)

    x = UpSampling2D(size=(2, 2))(x)  # /1
    x = conv_bn_relu(x, max(16, decoder_channels // 16), k=3, s=1, ker_init=ker_init, use_bn=True)

    # Bias prior for class imbalance
    pos_prior = float(pos_prior)
    pos_prior = min(max(pos_prior, 1e-7), 1.0 - 1e-7)
    prior_logit = np.log(pos_prior / (1.0 - pos_prior))

    outputs = Conv2D(
        1,
        1,
        activation="sigmoid",
        bias_initializer=tf.keras.initializers.Constant(prior_logit),
        kernel_initializer=ker_init,
        padding="same",
        name="mask",
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="PSPNet_2D")
    return model


# if __name__ == "__main__":
#     model = PSPNet_2D(input_shape=(256, 256, 1), dropout=0.2, pos_prior=0.001)
#     model.summary()
