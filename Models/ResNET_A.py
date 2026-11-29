import tensorflow as tf
from tensorflow.keras import layers, Model

# --- Residual Block dengan Bottleneck (mengurangi parameter) ---
def residual_block(x, filters, kernel_size=3, strides=1, use_batchnorm=True, bottleneck_ratio=4):
    """
    Residual block dengan bottleneck untuk mengurangi parameter
    """
    shortcut = x
    
    # Bottleneck: kurangi dimensi dulu, lalu kembalikan
    reduced_filters = filters // bottleneck_ratio
    
    # Convolution 1x1 untuk mengurangi dimensi
    x = layers.Conv2D(reduced_filters, 1, padding='same', 
                      kernel_initializer='he_normal')(x)
    if use_batchnorm:
        x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    # Convolution 3x3
    x = layers.Conv2D(reduced_filters, kernel_size, strides=strides, 
                      padding='same', kernel_initializer='he_normal')(x)
    if use_batchnorm:
        x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    # Convolution 1x1 untuk mengembalikan dimensi
    x = layers.Conv2D(filters, 1, padding='same', 
                      kernel_initializer='he_normal')(x)
    if use_batchnorm:
        x = layers.BatchNormalization()(x)
    
    # Shortcut connection
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, padding='same', 
                                 kernel_initializer='he_normal')(shortcut)
    
    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    
    return x

# --- Encoder Block dengan Reduction yang Efisien ---
def encoder_block(x, filters, num_blocks=2, pool_size=2):
    """
    Encoder dengan pooling yang lebih efisien
    """
    # Apply residual blocks
    for _ in range(num_blocks):
        x = residual_block(x, filters, bottleneck_ratio=4)
    
    # Save skip connection
    skip = x
    
    # MaxPooling dengan stride untuk mengurangi dimensi
    x = layers.MaxPooling2D(pool_size=pool_size, strides=2)(x)
    
    return skip, x

# --- Decoder Block dengan Feature Reduction ---
def decoder_block(x, skip, filters, num_blocks=2):
    """
    Decoder dengan pengurangan dimensi skip connection
    """
    # Upsampling
    x = layers.Conv2DTranspose(filters, 3, strides=2, padding='same', kernel_initializer='he_normal')(x)  # upsample
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    # Sesuaikan dimensi skip connection jika diperlukan
    if skip.shape[-1] != filters:
        skip = layers.Conv2D(filters, 1, padding='same', 
                             kernel_initializer='he_normal')(skip)
    
    # Concatenate dengan skip connection yang sudah direduksi
    x = layers.Concatenate()([x, skip])
    
    # Apply residual blocks bottleneck
    for _ in range(num_blocks):
        x = residual_block(x, filters, bottleneck_ratio=4)
    
    return x

# --- ResUNet-A yang Lebih Efisien ---
def build_resunet_a_optimized(
    input_shape=(128, 128, 1), 
    initial_filters=16,  # Kurangi filter awal
    num_blocks=1,  # Kurangi jumlah block
    dropout_rate=0.2  # Tambah dropout untuk regularisasi
):
    """
    ResUNet-A yang dioptimalkan untuk menghemat memory
    """
    inputs = layers.Input(shape=input_shape)
    
    # Initial convolution dengan kernel 3x3 untuk mengurangi informasi awal
    x = layers.Conv2D(initial_filters, 3, padding='same', 
                      kernel_initializer='he_normal')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    # Encoder path dengan filter yang dikontrol
    s1, p1 = encoder_block(x, initial_filters, num_blocks)
    p1 = layers.Dropout(dropout_rate)(p1)
    
    s2, p2 = encoder_block(p1, initial_filters * 2, num_blocks)
    p2 = layers.Dropout(dropout_rate)(p2)
    
    s3, p3 = encoder_block(p2, initial_filters * 4, num_blocks)
    p3 = layers.Dropout(dropout_rate)(p3)
    
    s4, p4 = encoder_block(p3, initial_filters * 8, num_blocks)
    p4 = layers.Dropout(dropout_rate)(p4)
    
    # Bottleneck (lebih ringan)
    b = residual_block(p4, initial_filters * 16, bottleneck_ratio=8)
    b = layers.Dropout(dropout_rate * 1.5)(b)
    
    # Decoder path
    d4 = decoder_block(b, s4, initial_filters * 8, num_blocks)
    d4 = layers.Dropout(dropout_rate)(d4)
    
    d3 = decoder_block(d4, s3, initial_filters * 4, num_blocks)
    d3 = layers.Dropout(dropout_rate)(d3)
    
    d2 = decoder_block(d3, s2, initial_filters * 2, num_blocks)
    d2 = layers.Dropout(dropout_rate)(d2)
    
    d1 = decoder_block(d2, s1, initial_filters, num_blocks)
    
    # Final output
    outputs = layers.Conv2D(1, 1, activation='sigmoid')(d1)
    
    model = Model(inputs, outputs)
    
    return model

# --- ALTERNATIF: Model yang lebih sederhana ---
def build_light_resunet(input_shape=(128, 128, 1)):
    """
    Alternatif: ResUNet yang sangat ringan
    """
    inputs = layers.Input(shape=input_shape)
    
    # Encoder
    x = layers.Conv2D(16, 3, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    s1 = x
    x = layers.MaxPooling2D(2)(x)
    
    x = layers.Conv2D(32, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    s2 = x
    x = layers.MaxPooling2D(2)(x)
    
    x = layers.Conv2D(64, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    s3 = x
    x = layers.MaxPooling2D(2)(x)
    
    # Bottleneck
    x = layers.Conv2D(128, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    # Decoder
    x = layers.UpSampling2D(2)(x)
    x = layers.Concatenate()([x, s3])
    x = layers.Conv2D(64, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    x = layers.UpSampling2D(2)(x)
    x = layers.Concatenate()([x, s2])
    x = layers.Conv2D(32, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    x = layers.UpSampling2D(2)(x)
    x = layers.Concatenate()([x, s1])
    x = layers.Conv2D(16, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    outputs = layers.Conv2D(1, 1, activation='sigmoid')(x)
    
    return Model(inputs, outputs)