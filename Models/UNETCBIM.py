import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPool2D, Conv2DTranspose, concatenate,
    Activation, BatchNormalization, GlobalAveragePooling2D,
    GlobalMaxPooling2D, Dense, Reshape, Multiply, Lambda, Concatenate
)
from tensorflow.keras.models import Model

def cbam_block(x, reduction=8):
    """CBAM: Channel + Spatial Attention (Keras-safe)"""

    # CHANNEL ATTENTION
    channel = int(x.shape[-1])

    # shared MLP on pooled descriptors
    avg_pool = GlobalAveragePooling2D()(x)    # shape (batch, C)
    max_pool = GlobalMaxPooling2D()(x)

    dense_1 = Dense(channel // reduction, activation='relu', kernel_initializer='he_normal')
    dense_2 = Dense(channel, kernel_initializer='he_normal')

    avg_fc = dense_1(avg_pool)
    avg_fc = dense_2(avg_fc)

    max_fc = dense_1(max_pool)
    max_fc = dense_2(max_fc)

    channel_att = Activation('sigmoid')(avg_fc + max_fc)  # (batch, C)
    channel_att = Reshape((1, 1, channel))(channel_att)   # (batch,1,1,C)
    x = Multiply()([x, channel_att])

    # SPATIAL ATTENTION (use Lambda with K.backend)
    avg_spatial = Lambda(lambda z: K.mean(z, axis=-1, keepdims=True))(x)
    max_spatial = Lambda(lambda z: K.max(z, axis=-1, keepdims=True))(x)
    concat = Concatenate(axis=-1)([avg_spatial, max_spatial])  # (batch,H,W,2)

    spatial_att = Conv2D(1, kernel_size=7, padding='same', activation='sigmoid',
                         kernel_initializer='he_normal')(concat)
    x = Multiply()([x, spatial_att])

    return x


def conv_block(x, filters):
    x = Conv2D(filters, 3, padding='same', kernel_initializer='he_normal')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(filters, 3, padding='same', kernel_initializer='he_normal')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x


def UNet_CBAM_2D(input_shape=(128, 128, 1), base_filters=16, dropout=0.0):
    inputs = Input(shape=input_shape)

    c1 = conv_block(inputs, base_filters)
    c1 = cbam_block(c1)
    p1 = MaxPool2D((2,2))(c1)

    c2 = conv_block(p1, base_filters*2)
    c2 = cbam_block(c2)
    p2 = MaxPool2D((2,2))(c2)

    c3 = conv_block(p2, base_filters*4)
    c3 = cbam_block(c3)
    p3 = MaxPool2D((2,2))(c3)

    c4 = conv_block(p3, base_filters*8)
    c4 = cbam_block(c4)
    p4 = MaxPool2D((2,2))(c4)

    bn = conv_block(p4, base_filters*16)
    bn = cbam_block(bn)

    u4 = Conv2DTranspose(base_filters*8, 2, strides=2, padding='same')(bn)
    u4 = concatenate([u4, c4])
    u4 = conv_block(u4, base_filters*8)
    u4 = cbam_block(u4)

    u3 = Conv2DTranspose(base_filters*4, 2, strides=2, padding='same')(u4)
    u3 = concatenate([u3, c3])
    u3 = conv_block(u3, base_filters*4)
    u3 = cbam_block(u3)

    u2 = Conv2DTranspose(base_filters*2, 2, strides=2, padding='same')(u3)
    u2 = concatenate([u2, c2])
    u2 = conv_block(u2, base_filters*2)
    u2 = cbam_block(u2)

    u1 = Conv2DTranspose(base_filters, 2, strides=2, padding='same')(u2)
    u1 = concatenate([u1, c1])
    u1 = conv_block(u1, base_filters)
    u1 = cbam_block(u1)

    out = Conv2D(1, 1, activation='sigmoid')(u1)

    model = Model(inputs, out)
    return model
