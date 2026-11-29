import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, UpSampling2D, MaxPooling2D,
    Concatenate, Add, Dropout, Activation, LayerNormalization
)
from tensorflow.keras.models import Model

# Optional GroupNorm
try:
    from tensorflow_addons.layers import GroupNormalization as GN
    _HAS_GN = True
except Exception:
    GN = None
    _HAS_GN = False


def _safe_gn_groups(filters, gn_groups):
    g = min(filters, gn_groups)
    if filters % g != 0:
        return 1
    return g


def norm_relu(x, use_gn=True, gn_groups=8):
    if use_gn and _HAS_GN:
        g = _safe_gn_groups(int(x.shape[-1]), gn_groups)
        x = GN(groups=g, axis=-1)(x)
    else:
        # LayerNorm jauh lebih stabil dari BN untuk batch kecil
        x = LayerNormalization(axis=-1)(x)
    return Activation("relu")(x)


def conv_norm_relu(x, filters, ker_init="he_normal", use_gn=True, gn_groups=8):
    x = Conv2D(filters, 3, padding="same", kernel_initializer=ker_init)(x)
    x = norm_relu(x, use_gn, gn_groups)
    return x


def residual_block(x, filters, ker_init="he_normal", use_gn=True, gn_groups=8):
    shortcut = x

    x = conv_norm_relu(x, filters, ker_init, use_gn, gn_groups)

    x = Conv2D(filters, 3, padding="same", kernel_initializer=ker_init)(x)
    if use_gn and _HAS_GN:
        g = _safe_gn_groups(filters, gn_groups)
        x = GN(groups=g, axis=-1)(x)
    else:
        x = LayerNormalization(axis=-1)(x)

    if int(shortcut.shape[-1]) != filters:
        shortcut = Conv2D(filters, 1, padding="same", kernel_initializer=ker_init)(shortcut)
        shortcut = LayerNormalization(axis=-1)(shortcut)

    x = Add()([shortcut, x])
    x = Activation("relu")(x)
    return x


def down_block(x, filters, **kw):
    c = residual_block(x, filters, **kw)
    p = MaxPooling2D((2,2))(c)
    return c, p


def up_block(x, skip, filters, **kw):
    x = UpSampling2D((2,2))(x)
    x = Concatenate()([x, skip])
    x = residual_block(x, filters, **kw)
    return x


def ResUNet_Stable_2D(
    input_shape=(128,128,1),
    base_filters=16,
    dropout_bottleneck=0.3,
    use_gn=True,
    gn_groups=8,
    prior_p=None
):

    inputs = Input(shape=input_shape)

    f1, f2, f3, f4, f5 = [base_filters * (2**i) for i in range(5)]

    s1, p1 = down_block(inputs, f1, use_gn=use_gn, gn_groups=gn_groups)
    s2, p2 = down_block(p1,     f2, use_gn=use_gn, gn_groups=gn_groups)
    s3, p3 = down_block(p2,     f3, use_gn=use_gn, gn_groups=gn_groups)
    s4, p4 = down_block(p3,     f4, use_gn=use_gn, gn_groups=gn_groups)

    b = residual_block(p4, f5, use_gn=use_gn, gn_groups=gn_groups)
    if dropout_bottleneck:
        b = Dropout(dropout_bottleneck)(b)

    d1 = up_block(b,  s4, f4, use_gn=use_gn, gn_groups=gn_groups)
    d2 = up_block(d1, s3, f3, use_gn=use_gn, gn_groups=gn_groups)
    d3 = up_block(d2, s2, f2, use_gn=use_gn, gn_groups=gn_groups)
    d4 = up_block(d3, s1, f1, use_gn=use_gn, gn_groups=gn_groups)

    if prior_p is None:
        out = Conv2D(1, 1, activation="sigmoid")(d4)
    else:
        bias = np.log(prior_p / (1 - prior_p))
        out = Conv2D(
            1, 1, activation="sigmoid",
            bias_initializer=tf.keras.initializers.Constant(bias)
        )(d4)

    return Model(inputs, out, name="ResUNet_Stable_2D")
