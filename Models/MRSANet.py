import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, UpSampling2D,
    Activation, Add, Multiply, Concatenate, BatchNormalization,
    GlobalAveragePooling2D, GlobalMaxPooling2D, Reshape, Dense,
    Layer, AveragePooling2D, Dropout, GaussianNoise, SpatialDropout2D
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l1_l2
from tensorflow.keras import mixed_precision
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint


# =========================================================
# OPTIONAL: Mixed precision untuk hemat memori
# Aktifkan jika GPU mendukung
# =========================================================
mixed_precision.set_global_policy("mixed_float16")


# =========================================================
# FIXED STOCHASTIC DEPTH BLOCK - Compatible with mixed precision
# =========================================================
class StochasticDepthBlock(Layer):
    def __init__(self, survival_prob=0.8, **kwargs):
        super(StochasticDepthBlock, self).__init__(**kwargs)
        self.survival_prob = survival_prob

    def call(self, inputs, training=None):
        if not training:
            return inputs
            
        # Randomly drop entire block during training
        batch_size = tf.shape(inputs)[0]
        
        # Cast ke tipe yang sama dengan inputs
        random_tensor = self.survival_prob + tf.random.uniform(
            [batch_size, 1, 1, 1], 
            dtype=inputs.dtype  # Gunakan dtype yang sama dengan inputs
        )
        binary_tensor = tf.floor(random_tensor)
        
        # Scale output untuk menjaga expected value
        survival_prob_cast = tf.cast(self.survival_prob, inputs.dtype)
        output = inputs / survival_prob_cast * binary_tensor
        return output

    def get_config(self):
        config = super().get_config()
        config.update({'survival_prob': self.survival_prob})
        return config


# =========================================================
# IMPROVED LIGHT ATTENTION GATE dengan Regularization
# =========================================================
class ImprovedLightAttentionGate(Layer):
    def __init__(self, filters, dropout_rate=0.1, **kwargs):
        super(ImprovedLightAttentionGate, self).__init__(**kwargs)
        self.filters = filters
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        # Gunakan L1/L2 regularization
        reg = l1_l2(l1=1e-5, l2=1e-4)
        
        self.theta_x = Conv2D(self.filters, 1, padding='same', 
                              kernel_initializer='he_normal',
                              kernel_regularizer=reg)
        self.phi_g = Conv2D(self.filters, 1, padding='same', 
                           kernel_initializer='he_normal',
                           kernel_regularizer=reg)
        self.psi = Conv2D(1, 1, padding='same', 
                         kernel_initializer='he_normal',
                         kernel_regularizer=reg)
        self.bn = BatchNormalization()
        self.dropout = Dropout(self.dropout_rate)
        super(ImprovedLightAttentionGate, self).build(input_shape)

    def call(self, inputs, training=None):
        encoder_feat, decoder_feat = inputs

        theta_x = self.theta_x(encoder_feat)
        phi_g = self.phi_g(decoder_feat)

        att = Add()([theta_x, phi_g])
        att = Activation('relu')(att)
        att = self.psi(att)
        att = Activation('sigmoid')(att)
        
        # Dropout pada attention map untuk regularisasi
        att = self.dropout(att, training=training)

        out = Multiply()([encoder_feat, att])
        out = self.bn(out)
        return out

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters, 'dropout_rate': self.dropout_rate})
        return config


# =========================================================
# IMPROVED DUAL ATTENTION dengan Channel Dropout
# =========================================================
class ImprovedDualAttentionBlock(Layer):
    def __init__(self, filters, reduction=8, use_spatial=False, 
                 dropout_rate=0.2, **kwargs):
        super(ImprovedDualAttentionBlock, self).__init__(**kwargs)
        self.filters = filters
        self.reduction = max(1, reduction)
        self.use_spatial = use_spatial
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reduced_filters = max(1, self.filters // self.reduction)
        reg = l1_l2(l1=1e-5, l2=1e-4)

        self.gap = GlobalAveragePooling2D()
        self.gmp = GlobalMaxPooling2D()
        self.fc1 = Dense(reduced_filters, activation='relu', 
                        kernel_regularizer=reg)
        self.dropout1 = Dropout(self.dropout_rate)
        self.fc2 = Dense(self.filters, activation='sigmoid', 
                        kernel_regularizer=reg)

        if self.use_spatial:
            self.spatial_conv = Conv2D(1, 7, padding='same', 
                                       activation='sigmoid',
                                       kernel_regularizer=reg)
            self.spatial_dropout = SpatialDropout2D(0.1)

        super(ImprovedDualAttentionBlock, self).build(input_shape)

    def call(self, x, training=None):
        avg_pool = self.gap(x)
        max_pool = self.gmp(x)

        ch = Add()([avg_pool, max_pool])
        ch = self.fc1(ch)
        ch = self.dropout1(ch, training=training)
        ch = self.fc2(ch)
        ch = Reshape((1, 1, self.filters))(ch)

        out = Multiply()([x, ch])

        if self.use_spatial:
            sp = self.spatial_conv(out)
            sp = self.spatial_dropout(sp, training=training)
            out = Multiply()([out, sp])

        # Residual connection dengan scaling untuk stabilisasi
        out = Add()([out, x * tf.cast(0.1, x.dtype)])
        return out

    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'reduction': self.reduction,
            'use_spatial': self.use_spatial,
            'dropout_rate': self.dropout_rate
        })
        return config


# =========================================================
# IMPROVED CASCADED ATTENTION dengan Regularisasi Lebih Kuat
# =========================================================
class ImprovedCascadedAttentionBlock(Layer):
    def __init__(self, filters, dropout_rate=0.3, **kwargs):
        super(ImprovedCascadedAttentionBlock, self).__init__(**kwargs)
        self.filters = filters
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reg = l1_l2(l1=1e-5, l2=2e-4)
        
        # Spatial path
        self.spatial_conv1 = Conv2D(max(1, self.filters // 2), 1, padding='same',
                                    kernel_regularizer=reg)
        self.spatial_conv2 = Conv2D(1, 7, padding='same', activation='sigmoid',
                                    kernel_regularizer=reg)
        self.spatial_dropout = SpatialDropout2D(0.1)

        # Channel path
        self.channel_gap = GlobalAveragePooling2D()
        self.channel_gmp = GlobalMaxPooling2D()
        self.channel_fc1 = Dense(max(1, self.filters // 4), activation='relu',
                                kernel_regularizer=reg)
        self.channel_dropout = Dropout(self.dropout_rate)
        self.channel_fc2 = Dense(self.filters, activation='sigmoid',
                                kernel_regularizer=reg)

        # Pixel path
        self.pixel_conv1 = Conv2D(max(1, self.filters // 4), 3, padding='same', 
                                  activation='relu', kernel_regularizer=reg)
        self.pixel_conv2 = Conv2D(1, 3, padding='same', activation='sigmoid',
                                  kernel_regularizer=reg)

        # Scale path
        self.scale_avg_pool = AveragePooling2D(pool_size=(2, 2))
        self.scale_conv = Conv2D(self.filters, 1, padding='same', activation='sigmoid',
                                kernel_regularizer=reg)
        self.scale_up = UpSampling2D(size=(2, 2), interpolation='bilinear')
        
        # Noise untuk regularisasi tambahan
        self.noise = GaussianNoise(0.01)

        super(ImprovedCascadedAttentionBlock, self).build(input_shape)

    def call(self, x, training=None):
        # Tambah noise kecil untuk regularisasi
        x_noisy = self.noise(x, training=training)
        
        # Spatial attention
        spatial_feat = Activation('relu')(self.spatial_conv1(x_noisy))
        spatial_att = self.spatial_conv2(spatial_feat)
        spatial_att = self.spatial_dropout(spatial_att, training=training)
        x1 = Multiply()([x, spatial_att])

        # Channel attention
        gap = self.channel_gap(x1)
        gmp = self.channel_gmp(x1)
        channel_feat = Add()([gap, gmp])
        channel_feat = self.channel_fc1(channel_feat)
        channel_feat = self.channel_dropout(channel_feat, training=training)
        channel_att = self.channel_fc2(channel_feat)
        channel_att = Reshape((1, 1, self.filters))(channel_att)
        x2 = Multiply()([x1, channel_att])

        # Pixel attention
        pixel_feat = self.pixel_conv1(x2)
        pixel_att = self.pixel_conv2(pixel_feat)
        x3 = Multiply()([x2, pixel_att])

        # Scale attention
        scale_small = self.scale_avg_pool(x3)
        scale_att = self.scale_conv(scale_small)
        scale_att = self.scale_up(scale_att)
        x4 = Multiply()([x3, scale_att])

        # Residual dengan weight decay
        out = Add()([x4, x * tf.cast(0.1, x.dtype)])
        out = Activation('relu')(out)
        return out

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters, 'dropout_rate': self.dropout_rate})
        return config


# =========================================================
# LIGHT ATTENTION GATE (Original)
# =========================================================
class LightAttentionGate(Layer):
    def __init__(self, filters, **kwargs):
        super(LightAttentionGate, self).__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        self.theta_x = Conv2D(self.filters, 1, padding='same', kernel_initializer='he_normal')
        self.phi_g = Conv2D(self.filters, 1, padding='same', kernel_initializer='he_normal')
        self.psi = Conv2D(1, 1, padding='same', kernel_initializer='he_normal')
        self.bn = BatchNormalization()
        super(LightAttentionGate, self).build(input_shape)

    def call(self, inputs):
        encoder_feat, decoder_feat = inputs

        theta_x = self.theta_x(encoder_feat)
        phi_g = self.phi_g(decoder_feat)

        att = Add()([theta_x, phi_g])
        att = Activation('relu')(att)
        att = self.psi(att)
        att = Activation('sigmoid')(att)

        out = Multiply()([encoder_feat, att])
        out = self.bn(out)
        return out

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config


# =========================================================
# LIGHT DUAL ATTENTION BLOCK (Original)
# =========================================================
class LightDualAttentionBlock(Layer):
    def __init__(self, filters, reduction=8, use_spatial=False, **kwargs):
        super(LightDualAttentionBlock, self).__init__(**kwargs)
        self.filters = filters
        self.reduction = max(1, reduction)
        self.use_spatial = use_spatial

    def build(self, input_shape):
        reduced_filters = max(1, self.filters // self.reduction)

        self.gap = GlobalAveragePooling2D()
        self.gmp = GlobalMaxPooling2D()
        self.fc1 = Dense(reduced_filters, activation='relu')
        self.fc2 = Dense(self.filters, activation='sigmoid')

        if self.use_spatial:
            self.spatial_conv = Conv2D(1, 7, padding='same', activation='sigmoid')

        super(LightDualAttentionBlock, self).build(input_shape)

    def call(self, x):
        avg_pool = self.gap(x)
        max_pool = self.gmp(x)

        ch = Add()([avg_pool, max_pool])
        ch = self.fc1(ch)
        ch = self.fc2(ch)
        ch = Reshape((1, 1, self.filters))(ch)

        out = Multiply()([x, ch])

        if self.use_spatial:
            sp = self.spatial_conv(out)
            out = Multiply()([out, sp])

        out = Add()([out, x])
        return out

    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'reduction': self.reduction,
            'use_spatial': self.use_spatial
        })
        return config


# =========================================================
# PYRAMID ATTENTION FUSION (Original)
# =========================================================
class PyramidAttentionFusion(Layer):
    def __init__(self, filters, **kwargs):
        super(PyramidAttentionFusion, self).__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        self.att_1x1 = Conv2D(1, 1, padding='same', activation='sigmoid')
        self.att_3x3 = Conv2D(1, 3, padding='same', activation='sigmoid')
        self.att_5x5 = Conv2D(1, 5, padding='same', activation='sigmoid')

        self.fusion_conv = Conv2D(self.filters, 1, padding='same', kernel_initializer='he_normal')
        self.fusion_bn = BatchNormalization()

        super(PyramidAttentionFusion, self).build(input_shape)

    def call(self, x):
        att1 = self.att_1x1(x)
        att3 = self.att_3x3(x)
        att5 = self.att_5x5(x)

        out1 = Multiply()([x, att1])
        out3 = Multiply()([x, att3])
        out5 = Multiply()([x, att5])

        concat = Concatenate()([out1, out3, out5])

        fused = self.fusion_conv(concat)
        fused = self.fusion_bn(fused)
        fused = Activation('relu')(fused)
        return fused

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config


# =========================================================
# CASCADED ATTENTION BLOCK (Original)
# =========================================================
class CascadedAttentionBlock(Layer):
    def __init__(self, filters, **kwargs):
        super(CascadedAttentionBlock, self).__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        self.spatial_conv1 = Conv2D(max(1, self.filters // 2), 1, padding='same')
        self.spatial_conv2 = Conv2D(1, 7, padding='same', activation='sigmoid')

        self.channel_gap = GlobalAveragePooling2D()
        self.channel_gmp = GlobalMaxPooling2D()
        self.channel_fc1 = Dense(max(1, self.filters // 4), activation='relu')
        self.channel_fc2 = Dense(self.filters, activation='sigmoid')

        self.pixel_conv1 = Conv2D(max(1, self.filters // 4), 3, padding='same', activation='relu')
        self.pixel_conv2 = Conv2D(1, 3, padding='same', activation='sigmoid')

        self.scale_avg_pool = AveragePooling2D(pool_size=(2, 2))
        self.scale_conv = Conv2D(self.filters, 1, padding='same', activation='sigmoid')
        self.scale_up = UpSampling2D(size=(2, 2), interpolation='bilinear')

        super(CascadedAttentionBlock, self).build(input_shape)

    def call(self, x):
        spatial_feat = Activation('relu')(self.spatial_conv1(x))
        spatial_att = self.spatial_conv2(spatial_feat)
        x1 = Multiply()([x, spatial_att])

        gap = self.channel_gap(x1)
        gmp = self.channel_gmp(x1)
        channel_feat = Add()([gap, gmp])
        channel_feat = self.channel_fc1(channel_feat)
        channel_att = self.channel_fc2(channel_feat)
        channel_att = Reshape((1, 1, self.filters))(channel_att)
        x2 = Multiply()([x1, channel_att])

        pixel_feat = self.pixel_conv1(x2)
        pixel_att = self.pixel_conv2(pixel_feat)
        x3 = Multiply()([x2, pixel_att])

        scale_small = self.scale_avg_pool(x3)
        scale_att = self.scale_conv(scale_small)
        scale_att = self.scale_up(scale_att)
        x4 = Multiply()([x3, scale_att])

        out = Add()([x4, x])
        out = Activation('relu')(out)
        return out

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config


# =========================================================
# SELF ATTENTION LAYER (Original)
# =========================================================
class SelfAttentionLayer(Layer):
    def __init__(self, filters, **kwargs):
        super(SelfAttentionLayer, self).__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        inter_filters = max(1, self.filters // 8)

        self.query_conv = Conv2D(inter_filters, 1, padding='same')
        self.key_conv = Conv2D(inter_filters, 1, padding='same')
        self.value_conv = Conv2D(self.filters, 1, padding='same')

        self.gamma = self.add_weight(
            name='gamma',
            shape=(),
            initializer='zeros',
            trainable=True
        )

        super(SelfAttentionLayer, self).build(input_shape)

    def call(self, x):
        shape = tf.shape(x)
        batch_size = shape[0]
        h = shape[1]
        w = shape[2]
        c = self.filters
        inter_c = max(1, c // 8)

        query = self.query_conv(x)
        key = self.key_conv(x)
        value = self.value_conv(x)

        query = tf.reshape(query, [batch_size, h * w, inter_c])
        key = tf.reshape(key, [batch_size, h * w, inter_c])
        value = tf.reshape(value, [batch_size, h * w, c])

        scores = tf.matmul(query, key, transpose_b=True)
        scores = tf.nn.softmax(scores, axis=-1)

        att_out = tf.matmul(scores, value)
        att_out = tf.reshape(att_out, [batch_size, h, w, c])

        out = self.gamma * att_out + x
        return out

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config


# =========================================================
# IMPROVED HIERARCHICAL ATTENTION U-NET dengan Regularisasi
# =========================================================
class ImprovedHierarchicalAttentionUNet:
    def __init__(self, input_shape=(64, 64, 1), base_filters=8, 
                 l1_reg=1e-5, l2_reg=1e-4, dropout_rate=0.3):
        self.input_shape = input_shape
        self.base_filters = base_filters
        self.l1_reg = l1_reg
        self.l2_reg = l2_reg
        self.dropout_rate = dropout_rate

    def conv_block(self, x, filters, dropout=True):
        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)
        
        x = Conv2D(filters, 3, padding='same',
                  kernel_initializer='he_normal',
                  kernel_regularizer=reg)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        
        if dropout:
            x = SpatialDropout2D(0.1)(x)

        x = Conv2D(filters, 3, padding='same',
                  kernel_initializer='he_normal',
                  kernel_regularizer=reg)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        
        return x

    def residual_block(self, x, filters, dropout=True):
        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)
        shortcut = x

        x = Conv2D(filters, 3, padding='same',
                  kernel_initializer='he_normal',
                  kernel_regularizer=reg)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        
        if dropout:
            x = SpatialDropout2D(0.1)(x)

        x = Conv2D(filters, 3, padding='same',
                  kernel_initializer='he_normal',
                  kernel_regularizer=reg)(x)
        x = BatchNormalization()(x)

        if shortcut.shape[-1] != filters:
            shortcut = Conv2D(filters, 1, padding='same',
                            kernel_regularizer=reg)(shortcut)
            shortcut = BatchNormalization()(shortcut)

        x = Add()([x, shortcut])
        x = Activation('relu')(x)
        return x

    def encoder_block(self, x, filters, depth=0):
        # Residual block dengan dropout
        x = self.residual_block(x, filters, dropout=True)
        
        # Attention dengan dropout
        if depth <= 1:
            x = ImprovedDualAttentionBlock(filters, use_spatial=False, 
                                          dropout_rate=self.dropout_rate)(x)
        else:
            x = ImprovedDualAttentionBlock(filters, use_spatial=True,
                                          dropout_rate=self.dropout_rate)(x)

        if depth >= 2:
            x = ImprovedCascadedAttentionBlock(filters, 
                                              dropout_rate=self.dropout_rate)(x)
        
        # Stochastic depth untuk regularisasi ekstra di depth tinggi
        if depth >= 3:
            survival_prob = 0.9 - 0.1 * depth
            x = StochasticDepthBlock(survival_prob=survival_prob)(x)

        return x

    def bottleneck_block(self, x, filters):
        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)
        
        # Pyramid attention
        x = PyramidAttentionFusion(filters)(x)

        # Dilated convolutions
        x = Conv2D(filters, 3, padding='same', dilation_rate=2,
                  kernel_regularizer=reg)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = SpatialDropout2D(0.2)(x)

        x = Conv2D(filters, 3, padding='same', dilation_rate=4,
                  kernel_regularizer=reg)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        
        # Self attention dengan dropout
        x = SelfAttentionLayer(filters)(x)
        x = Dropout(0.2)(x)
        x = Activation('relu')(x)

        return x

    def decoder_block(self, x, skip, filters, depth=0):
        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)
        
        x = UpSampling2D(size=(2, 2), interpolation='bilinear')(x)
        x = Conv2D(filters, 3, padding='same',
                  kernel_regularizer=reg)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        # Improved attention gate dengan dropout
        attended_skip = ImprovedLightAttentionGate(filters, 
                                                  dropout_rate=0.1)([skip, x])

        x = Concatenate()([x, attended_skip])
        x = self.residual_block(x, filters, dropout=True)

        # Attention di decoder
        if depth >= 1:
            x = ImprovedDualAttentionBlock(filters, use_spatial=True,
                                          dropout_rate=self.dropout_rate)(x)
        else:
            x = ImprovedDualAttentionBlock(filters, use_spatial=False,
                                          dropout_rate=self.dropout_rate)(x)

        return x

    def build_model(self):
        inputs = Input(shape=self.input_shape)
        
        # Tambah input noise untuk regularisasi
        x = inputs

        # Encoder path
        e1 = self.encoder_block(x, self.base_filters, depth=0)
        p1 = MaxPooling2D(pool_size=(2, 2))(e1)

        e2 = self.encoder_block(p1, self.base_filters * 2, depth=1)
        p2 = MaxPooling2D(pool_size=(2, 2))(e2)

        e3 = self.encoder_block(p2, self.base_filters * 4, depth=2)
        p3 = MaxPooling2D(pool_size=(2, 2))(e3)

        e4 = self.encoder_block(p3, self.base_filters * 8, depth=3)
        p4 = MaxPooling2D(pool_size=(2, 2))(e4)

        # Bottleneck
        b = self.encoder_block(p4, self.base_filters * 16, depth=4)
        b = self.bottleneck_block(b, self.base_filters * 16)

        # Decoder path
        d4 = self.decoder_block(b, e4, self.base_filters * 8, depth=3)
        d3 = self.decoder_block(d4, e3, self.base_filters * 4, depth=2)
        d2 = self.decoder_block(d3, e2, self.base_filters * 2, depth=1)
        d1 = self.decoder_block(d2, e1, self.base_filters, depth=0)

        # Final fusion dengan dropout
        d1 = PyramidAttentionFusion(self.base_filters)(d1)
        d1 = SpatialDropout2D(0.1)(d1)

        # Output layer - Pastikan output dalam float32 untuk kompatibilitas loss
        output = Conv2D(1, 1, activation='sigmoid', 
                       padding='same', dtype='float32')(d1)

        model = Model(inputs, output, name='ImprovedHierarchicalAttentionUNet')
        return model


# =========================================================
# CUSTOM CALLBACKS untuk Training yang Lebih Baik
# =========================================================
def get_callbacks(model_path='best_model.h5'):
    callbacks = [
        # Reduce learning rate when validation loss plateaus
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        
        # Early stopping to prevent overfitting
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Save best model
        ModelCheckpoint(
            model_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]
    return callbacks


# =========================================================
# FUNGSI UNTUK MEMBANGUN MODEL DENGAN KONFIGURASI BERBEDA
# =========================================================
def build_regularized_model(input_shape=(64, 64, 1), base_filters=8, 
                           version='improved'):
    """
    Membangun model dengan berbagai konfigurasi regularisasi
    
    Args:
        version: 'improved' untuk regularisasi kuat,
                'balanced' untuk keseimbangan,
                'light' untuk model lebih ringan
    """
    
    if version == 'improved':
        # Regularisasi kuat untuk mengatasi overfitting
        model_builder = ImprovedHierarchicalAttentionUNet(
            input_shape=input_shape,
            base_filters=base_filters,
            l1_reg=2e-5,
            l2_reg=2e-4,
            dropout_rate=0.4
        )
        return model_builder.build_model()
    
    elif version == 'balanced':
        # Keseimbangan antara performa dan regularisasi
        model_builder = ImprovedHierarchicalAttentionUNet(
            input_shape=input_shape,
            base_filters=base_filters,
            l1_reg=1e-5,
            l2_reg=1e-4,
            dropout_rate=0.3
        )
        return model_builder.build_model()
    
    elif version == 'light':
        # Model lebih ringan untuk eksperimen cepat
        return create_attention_unet_v1_light(input_shape, base_filters)
    
    else:
        # Default ke model original Anda
        return HierarchicalAttentionUNet(
            input_shape=input_shape,
            base_filters=base_filters
        ).build_model()
