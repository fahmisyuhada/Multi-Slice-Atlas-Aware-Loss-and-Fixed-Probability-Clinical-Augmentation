import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, Dropout, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, CSVLogger
import numpy as np 


def UNET2D_regularized(inputs, ker_init='he_normal', dropout_rate=0.3):
    
    input_layer = Input(inputs)

    # Level 1
    conv1 = Conv2D(32, 3, activation='relu', padding='same', kernel_initializer=ker_init)(input_layer)
    conv1 = Conv2D(32, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv1)
    conv1 = Dropout(dropout_rate * 0.5)(conv1)  # Dropout ringan di awal
    
    pool = MaxPooling2D(pool_size=(2, 2))(conv1)
    
    # Level 2
    conv = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer=ker_init)(pool)
    conv = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv)
    conv = Dropout(dropout_rate * 0.6)(conv)
    
    pool1 = MaxPooling2D(pool_size=(2, 2))(conv)
    
    # Level 3
    conv2 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer=ker_init)(pool1)
    conv2 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv2)
    conv2 = Dropout(dropout_rate * 0.7)(conv2)
    
    pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)
    
    # Level 4
    conv3 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer=ker_init)(pool2)
    conv3 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv3)
    conv3 = Dropout(dropout_rate * 0.8)(conv3)
    
    pool4 = MaxPooling2D(pool_size=(2, 2))(conv3)
    
    # Bottleneck
    conv5 = Conv2D(512, 3, activation='relu', padding='same', kernel_initializer=ker_init)(pool4)
    conv5 = Conv2D(512, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv5)
    drop5 = Dropout(dropout_rate)(conv5)  # Dropout maksimal di bottleneck
    
    # Decoder dengan dropout juga
    up7 = Conv2D(256, 2, activation='relu', padding='same', kernel_initializer=ker_init)(UpSampling2D(size=(2,2))(drop5))
    merge7 = concatenate([conv3, up7], axis=3)
    merge7 = Dropout(dropout_rate * 0.7)(merge7)  # Dropout di skip connections
    conv7 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer=ker_init)(merge7)
    conv7 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv7)
    
    up8 = Conv2D(128, 2, activation='relu', padding='same', kernel_initializer=ker_init)(UpSampling2D(size=(2,2))(conv7))
    merge8 = concatenate([conv2, up8], axis=3)
    merge8 = Dropout(dropout_rate * 0.6)(merge8)
    conv8 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer=ker_init)(merge8)
    conv8 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv8)
    
    up9 = Conv2D(64, 2, activation='relu', padding='same', kernel_initializer=ker_init)(UpSampling2D(size=(2,2))(conv8))
    merge9 = concatenate([conv, up9], axis=3)
    merge9 = Dropout(dropout_rate * 0.5)(merge9)
    conv9 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer=ker_init)(merge9)
    conv9 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv9)
    
    up = Conv2D(32, 2, activation='relu', padding='same', kernel_initializer=ker_init)(UpSampling2D(size=(2,2))(conv9))
    merge = concatenate([conv1, up], axis=3)
    merge = Dropout(dropout_rate * 0.4)(merge)
    conv = Conv2D(32, 3, activation='relu', padding='same', kernel_initializer=ker_init)(merge)
    conv = Conv2D(32, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv)
    
    out = Conv2D(1, 1, activation='sigmoid')(conv)

    return Model(inputs=input_layer, outputs=out)