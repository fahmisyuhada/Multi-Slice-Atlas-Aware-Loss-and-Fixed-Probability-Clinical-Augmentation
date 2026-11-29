import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, Dropout, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, CSVLogger
import numpy as np 


def UNET2D_Enhanced(input_shape=(128, 128, 1), 
                   filters_start=32,
                   dropout_rate=0.2,
                   use_batch_norm=True,
                   use_residual=False):
    """
    Enhanced 2D U-Net dengan improvements
    """
    inputs = Input(input_shape)
    
    def conv_block(x, filters, dropout_rate=0.0):
        if use_residual:
            identity = x
            
        x = Conv2D(filters, 3, padding='same')(x)
        if use_batch_norm:
            x = BatchNormalization()(x)
        x = Activation('relu')(x)
        
        x = Conv2D(filters, 3, padding='same')(x)
        if use_batch_norm:
            x = BatchNormalization()(x)
        
        if use_residual:
            # Adjust dimensions if needed
            if identity.shape[-1] != filters:
                identity = Conv2D(filters, 1, padding='same')(identity)
            x = tf.keras.layers.add([x, identity])
        
        x = Activation('relu')(x)
        
        if dropout_rate > 0:
            x = Dropout(dropout_rate)(x)
            
        return x
    
    # Encoder
    c1 = conv_block(inputs, filters_start, 0)
    p1 = MaxPooling2D((2, 2))(c1)
    
    c2 = conv_block(p1, filters_start*2, 0)
    p2 = MaxPooling2D((2, 2))(c2)
    
    c3 = conv_block(p2, filters_start*4, 0)
    p3 = MaxPooling2D((2, 2))(c3)
    
    c4 = conv_block(p3, filters_start*8, 0)
    p4 = MaxPooling2D((2, 2))(c4)
    
    # Bottleneck
    c5 = conv_block(p4, filters_start*16, dropout_rate)
    
    # Decoder
    u6 = UpSampling2D((2, 2))(c5)
    u6 = Conv2D(filters_start*8, 2, padding='same')(u6)
    u6 = concatenate([u6, c4])
    c6 = conv_block(u6, filters_start*8, 0)
    
    u7 = UpSampling2D((2, 2))(c6)
    u7 = Conv2D(filters_start*4, 2, padding='same')(u7)
    u7 = concatenate([u7, c3])
    c7 = conv_block(u7, filters_start*4, 0)
    
    u8 = UpSampling2D((2, 2))(c7)
    u8 = Conv2D(filters_start*2, 2, padding='same')(u8)
    u8 = concatenate([u8, c2])
    c8 = conv_block(u8, filters_start*2, 0)
    
    u9 = UpSampling2D((2, 2))(c8)
    u9 = Conv2D(filters_start, 2, padding='same')(u9)
    u9 = concatenate([u9, c1])
    c9 = conv_block(u9, filters_start, 0)
    
    # Output
    outputs = Conv2D(1, 1, activation='sigmoid')(c9)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model