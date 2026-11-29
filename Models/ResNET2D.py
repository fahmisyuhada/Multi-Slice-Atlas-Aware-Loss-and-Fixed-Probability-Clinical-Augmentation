"""
ResUNet_Stable.py

Residual U-Net (reworked) - stable for medical segmentation with small batch size.
Features:
 - GroupNormalization (default) to avoid BN instability on batch size 1-4
 - Reduced filter counts to save VRAM
 - Dropout only in bottleneck
 - Optional prior_logit bias initializer for output
 - Mixed-precision friendly (user can enable)
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, UpSampling2D, MaxPooling2D, Concatenate, Add,
    Dropout, Activation
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# Optional: GroupNormalization (tensorflow_addons)
try:
    from tensorflow_addons.layers import GroupNormalization as GN
    _HAS_GN = True
except Exception:
    GN = None
    _HAS_GN = False

# ------------------------------
# Utility: conv -> GN/Activation
# ------------------------------
def conv_gn_relu(x, filters, kernel_size=3, ker_init='he_normal', use_gn=True, gn_groups=8):
    x = Conv2D(filters, kernel_size, padding='same', kernel_initializer=ker_init)(x)
    if use_gn and _HAS_GN:
        x = GN(groups=gn_groups)(x)
    else:
        # fallback to BatchNorm if GN unavailable (less ideal for small batch)
        x = tf.keras.layers.BatchNormalization()(x)
    x = Activation('relu')(x)
    return x

# ------------------------------
# Residual Block (light)
# ------------------------------
def residual_block(x, filters, ker_init='he_normal', use_gn=True, gn_groups=8):
    shortcut = x
    # 1) conv
    x = conv_gn_relu(x, filters, 3, ker_init, use_gn, gn_groups)
    # 2) conv
    x = Conv2D(filters, 3, padding='same', kernel_initializer=ker_init)(x)
    if use_gn and _HAS_GN:
        x = GN(groups=gn_groups)(x)
    else:
        x = tf.keras.layers.BatchNormalization()(x)
    # 1x1 proj if channel mismatch
    if shortcut.shape[-1] != filters:
        shortcut = Conv2D(filters, 1, padding='same', kernel_initializer=ker_init)(shortcut)
    x = Add()([shortcut, x])
    x = Activation('relu')(x)
    return x

# ------------------------------
# Encoder / Decoder helpers
# ------------------------------
def down_block(x, filters, ker_init='he_normal', use_gn=True, gn_groups=8):
    c = residual_block(x, filters, ker_init, use_gn, gn_groups)
    p = MaxPooling2D((2,2))(c)
    return c, p

def up_block(x, skip, filters, ker_init='he_normal', use_gn=True, gn_groups=8):
    x = UpSampling2D((2,2))(x)
    x = Concatenate()([x, skip])
    x = residual_block(x, filters, ker_init, use_gn, gn_groups)
    return x

# ------------------------------
# Stable Residual U-Net builder
# ------------------------------
def ResUNet_Stable(
    input_shape=(128,128,1),
    ker_init='he_normal',
    dropout_bottleneck=0.3,
    use_gn=True,
    gn_groups=8,
    base_filters=16,
    prior_p=None,   # if None: no prior bias; if float in (0,1) use prior_logit
):
    """
    Build a stable Residual U-Net suitable for medical segmentation with small batches.
    - base_filters: int, number of filters at first level (16 recommended)
    - use_gn: use GroupNorm (recommended). Requires tensorflow-addons.
    - dropout_bottleneck: dropout applied only at bottleneck, default 0.15
    - prior_p: float probability for foreground prior (e.g. 0.001). None disables bias init.
    """
    inputs = Input(shape=input_shape)

    f1 = base_filters
    f2 = base_filters*2
    f3 = base_filters*4
    f4 = base_filters*8
    f5 = base_filters*16

    # Encoder
    s1, p1 = down_block(inputs, f1, ker_init, use_gn, gn_groups)
    s2, p2 = down_block(p1, f2, ker_init, use_gn, gn_groups)
    s3, p3 = down_block(p2, f3, ker_init, use_gn, gn_groups)
    s4, p4 = down_block(p3, f4, ker_init, use_gn, gn_groups)

    # Bridge (bottleneck) with dropout
    b = residual_block(p4, f5, ker_init, use_gn, gn_groups)
    if dropout_bottleneck and dropout_bottleneck > 0:
        b = Dropout(dropout_bottleneck)(b)

    # Decoder
    d1 = up_block(b, s4, f4, ker_init, use_gn, gn_groups)
    d2 = up_block(d1, s3, f3, ker_init, use_gn, gn_groups)
    d3 = up_block(d2, s2, f2, ker_init, use_gn, gn_groups)
    d4 = up_block(d3, s1, f1, ker_init, use_gn, gn_groups)

    # Final conv + optional prior bias
    if prior_p is None:
        out = Conv2D(1, 1, activation='sigmoid', kernel_initializer=ker_init)(d4)
    else:
        prior_logit = np.log(prior_p / (1.0 - prior_p))
        out = Conv2D(
            1, 1, activation='sigmoid',
            kernel_initializer=ker_init,
            bias_initializer=tf.keras.initializers.Constant(prior_logit)
        )(d4)

    model = Model(inputs=inputs, outputs=out, name='ResUNet_Stable')
    return model