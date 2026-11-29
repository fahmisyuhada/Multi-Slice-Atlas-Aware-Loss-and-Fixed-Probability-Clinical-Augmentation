import tensorflow as tf
from tensorflow.keras.layers import Conv2D, MaxPooling2D, UpSampling2D, concatenate
from tensorflow.keras.layers import Dropout, Input, Activation
from tensorflow.keras.models import Model
import numpy as np


# ============================================================
# ATTENTION GATE
# ============================================================
def attention_gate(x, g, inter_channels):
    """
    x : skip connection (encoder)
    g : gating signal    (decoder)
    """
    theta_x = Conv2D(inter_channels, 1, padding='same')(x)
    phi_g   = Conv2D(inter_channels, 1, padding='same')(g)

    add = Activation('relu')(theta_x + phi_g)

    psi = Conv2D(1, 1, padding='same')(add)
    psi = Activation('sigmoid')(psi)

    out = x * psi     # element-wise multiplication
    return out


# ============================================================
# ATTENTION U-NET 2D
# ============================================================
def Attention_UNet_2D(input_shape=(128,128,1), ker_init='he_normal', dropout=0.2):

    inputs = Input(input_shape)

    # Encoder
    c1 = Conv2D(32, 3, activation='relu', padding='same', kernel_initializer=ker_init)(inputs)
    c1 = Dropout(dropout)(c1)
    c1 = Conv2D(32, 3, activation='relu', padding='same', kernel_initializer=ker_init)(c1)
    p1 = MaxPooling2D()(c1)

    c2 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer=ker_init)(p1)
    c2 = Dropout(dropout)(c2)
    c2 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer=ker_init)(c2)
    p2 = MaxPooling2D()(c2)

    c3 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer=ker_init)(p2)
    c3 = Dropout(dropout)(c3)
    c3 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer=ker_init)(c3)
    p3 = MaxPooling2D()(c3)

    c4 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer=ker_init)(p3)
    c4 = Dropout(dropout)(c4)
    c4 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer=ker_init)(c4)
    p4 = MaxPooling2D()(c4)

    bn = Conv2D(512, 3, activation='relu', padding='same', kernel_initializer=ker_init)(p4)
    bn = Dropout(dropout)(bn)
    bn = Conv2D(512, 3, activation='relu', padding='same', kernel_initializer=ker_init)(bn)

    # Decoder + Attention Gates
    g4 = UpSampling2D()(bn)
    att4 = attention_gate(c4, g4, 256)
    u4 = concatenate([g4, att4])
    c5 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer=ker_init)(u4)

    g3 = UpSampling2D()(c5)
    att3 = attention_gate(c3, g3, 128)
    u3 = concatenate([g3, att3])
    c6 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer=ker_init)(u3)

    g2 = UpSampling2D()(c6)
    att2 = attention_gate(c2, g2, 64)
    u2 = concatenate([g2, att2])
    c7 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer=ker_init)(u2)

    g1 = UpSampling2D()(c7)
    att1 = attention_gate(c1, g1, 32)
    u1 = concatenate([g1, att1])
    c8 = Conv2D(32, 3, activation='relu', padding='same', kernel_initializer=ker_init)(u1)

    # Bias prior untuk class imbalance
    prior_logit = np.log(0.001 / (1 - 0.001))

    output = Conv2D(
        1, 1,
        activation='sigmoid',
        bias_initializer=tf.keras.initializers.Constant(prior_logit)
    )(c8)

    return Model(inputs, output)


