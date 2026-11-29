import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    UpSampling2D,
    Dropout,
    Activation,
    Add,
    Multiply,
    Concatenate,
)
from tensorflow.keras.models import Model


def conv_block(x, filters, ker_init="he_normal", dropout=0.0):
    x = Conv2D(filters, 3, padding="same", kernel_initializer=ker_init)(x)
    x = Activation("relu")(x)
    if dropout and dropout > 0:
        x = Dropout(dropout)(x)
    x = Conv2D(filters, 3, padding="same", kernel_initializer=ker_init)(x)
    x = Activation("relu")(x)
    return x


def attention_gate(x, g, inter_channels, ker_init="he_normal"):
    """
    x : skip connection from encoder
    g : gating signal from decoder (already at the same spatial resolution as x)
    """
    theta_x = Conv2D(inter_channels, 1, padding="same", kernel_initializer=ker_init)(x)
    phi_g = Conv2D(inter_channels, 1, padding="same", kernel_initializer=ker_init)(g)

    add = Add()([theta_x, phi_g])
    add = Activation("relu")(add)

    psi = Conv2D(1, 1, padding="same", kernel_initializer=ker_init)(add)
    psi = Activation("sigmoid")(psi)

    out = Multiply()([x, psi])
    return out


def Attention_UNet_2D(input_shape=(128, 128, 1), ker_init="he_normal", dropout=0.2, pos_prior=0.001):
    inputs = Input(shape=input_shape)

    # Encoder
    c1 = conv_block(inputs, 32, ker_init=ker_init, dropout=dropout)
    p1 = MaxPooling2D(pool_size=(2, 2))(c1)

    c2 = conv_block(p1, 64, ker_init=ker_init, dropout=dropout)
    p2 = MaxPooling2D(pool_size=(2, 2))(c2)

    c3 = conv_block(p2, 128, ker_init=ker_init, dropout=dropout)
    p3 = MaxPooling2D(pool_size=(2, 2))(c3)

    c4 = conv_block(p3, 256, ker_init=ker_init, dropout=dropout)
    p4 = MaxPooling2D(pool_size=(2, 2))(c4)

    # Bottleneck
    bn = conv_block(p4, 512, ker_init=ker_init, dropout=dropout)

    # Decoder level 4
    g4 = UpSampling2D(size=(2, 2))(bn)
    g4 = Conv2D(256, 2, padding="same", kernel_initializer=ker_init)(g4)
    g4 = Activation("relu")(g4)

    att4 = attention_gate(c4, g4, inter_channels=max(1, 256 // 2), ker_init=ker_init)
    u4 = Concatenate(axis=-1)([g4, att4])
    c5 = conv_block(u4, 256, ker_init=ker_init, dropout=dropout)

    # Decoder level 3
    g3 = UpSampling2D(size=(2, 2))(c5)
    g3 = Conv2D(128, 2, padding="same", kernel_initializer=ker_init)(g3)
    g3 = Activation("relu")(g3)

    att3 = attention_gate(c3, g3, inter_channels=max(1, 128 // 2), ker_init=ker_init)
    u3 = Concatenate(axis=-1)([g3, att3])
    c6 = conv_block(u3, 128, ker_init=ker_init, dropout=dropout)

    # Decoder level 2
    g2 = UpSampling2D(size=(2, 2))(c6)
    g2 = Conv2D(64, 2, padding="same", kernel_initializer=ker_init)(g2)
    g2 = Activation("relu")(g2)

    att2 = attention_gate(c2, g2, inter_channels=max(1, 64 // 2), ker_init=ker_init)
    u2 = Concatenate(axis=-1)([g2, att2])
    c7 = conv_block(u2, 64, ker_init=ker_init, dropout=dropout)

    # Decoder level 1
    g1 = UpSampling2D(size=(2, 2))(c7)
    g1 = Conv2D(32, 2, padding="same", kernel_initializer=ker_init)(g1)
    g1 = Activation("relu")(g1)

    att1 = attention_gate(c1, g1, inter_channels=max(1, 32 // 2), ker_init=ker_init)
    u1 = Concatenate(axis=-1)([g1, att1])
    c8 = conv_block(u1, 32, ker_init=ker_init, dropout=dropout)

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
    )(c8)

    model = Model(inputs=inputs, outputs=outputs, name="Attention_UNet_2D")
    return model
