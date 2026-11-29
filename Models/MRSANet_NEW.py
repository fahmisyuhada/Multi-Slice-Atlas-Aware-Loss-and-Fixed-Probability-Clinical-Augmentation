
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, SeparableConv2D, MaxPooling2D, UpSampling2D,
    Activation, Add, Multiply, Concatenate, BatchNormalization,
    GlobalAveragePooling2D, GlobalMaxPooling2D, Reshape, Dense,
    Layer, AveragePooling2D, Dropout, GaussianNoise, SpatialDropout2D
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l1_l2
from tensorflow.keras import mixed_precision


# =========================================================
# OPTIONAL: Mixed precision untuk hemat memori
# =========================================================
mixed_precision.set_global_policy("mixed_float16")


# =========================================================
# FIXED STOCHASTIC DEPTH BLOCK
# =========================================================
class StochasticDepthBlock(Layer):
    def __init__(self, survival_prob=0.8, **kwargs):
        super(StochasticDepthBlock, self).__init__(**kwargs)
        self.survival_prob = survival_prob

    def call(self, inputs, training=None):
        if not training:
            return inputs

        batch_size = tf.shape(inputs)[0]
        random_tensor = self.survival_prob + tf.random.uniform(
            [batch_size, 1, 1, 1],
            dtype=inputs.dtype
        )
        binary_tensor = tf.floor(random_tensor)
        survival_prob_cast = tf.cast(self.survival_prob, inputs.dtype)
        output = inputs / survival_prob_cast * binary_tensor
        return output

    def get_config(self):
        config = super().get_config()
        config.update({'survival_prob': self.survival_prob})
        return config


# =========================================================
# IMPROVED LIGHT ATTENTION GATE
# =========================================================
class ImprovedLightAttentionGate(Layer):
    def __init__(self, filters, dropout_rate=0.05, **kwargs):
        super(ImprovedLightAttentionGate, self).__init__(**kwargs)
        self.filters = filters
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)

        self.theta_x = Conv2D(
            self.filters, 1, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.phi_g = Conv2D(
            self.filters, 1, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.psi = Conv2D(
            1, 1, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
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
        att = self.dropout(att, training=training)

        out = Multiply()([encoder_feat, att])
        out = self.bn(out, training=training)
        return out

    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'dropout_rate': self.dropout_rate
        })
        return config



# =========================================================
# IMPROVED DUAL ATTENTION BLOCK
# =========================================================

class ImprovedDualAttentionBlockV2(Layer):
    """
    Enhanced Dual Attention Block with better feature refinement
    """
    def __init__(self, filters, reduction=8, use_spatial=True,
                 dropout_rate=0.05, **kwargs):
        super(ImprovedDualAttentionBlockV2, self).__init__(**kwargs)
        self.filters = filters
        self.reduction = max(1, reduction)
        self.use_spatial = use_spatial
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reduced_filters = max(4, self.filters // self.reduction)
        reg = l1_l2(l1=1e-7, l2=1e-6)  # Reduced regularization
        
        # =========================================================
        # 1. IMPROVED CHANNEL ATTENTION
        # =========================================================
        # Separate branches for avg and max pool
        self.gap = GlobalAveragePooling2D()
        self.gmp = GlobalMaxPooling2D()
        
        # Learnable weights for combining avg and max
        self.combine_weight = self.add_weight(
            name='combine_weight',
            shape=(2,),
            initializer=tf.keras.initializers.constant(0.5),
            trainable=True
        )
        
        # Shared MLP for channel attention (better than separate)
        self.fc_shared = Dense(
            reduced_filters,
            activation='relu',
            kernel_regularizer=reg
        )
        self.fc_out = Dense(
            self.filters,
            activation='sigmoid',
            kernel_regularizer=reg
        )
        self.dropout = Dropout(self.dropout_rate)
        
        # =========================================================
        # 2. IMPROVED SPATIAL ATTENTION
        # =========================================================
        if self.use_spatial:
            # Multi-scale spatial attention
            self.spatial_conv1 = Conv2D(
                self.filters // 4, 3, padding='same',
                activation='relu',
                kernel_regularizer=reg
            )
            self.spatial_conv2 = Conv2D(
                1, 1, padding='same',
                activation='sigmoid',
                kernel_regularizer=reg
            )
            self.spatial_bn = BatchNormalization()
            self.spatial_dropout = SpatialDropout2D(0.03)  # Reduced dropout
        
        # =========================================================
        # 3. FEATURE REFINEMENT (optional)
        # =========================================================
        self.refine_conv = Conv2D(
            self.filters, 1, padding='same',
            kernel_regularizer=reg
        )
        self.refine_bn = BatchNormalization()
        
        super(ImprovedDualAttentionBlockV2, self).build(input_shape)

    def call(self, x, training=None):
        # =========================================================
        # Step 1: Channel Attention with weighted combination
        # =========================================================
        # Get pooled features
        avg_pool = self.gap(x)  # [B, C]
        max_pool = self.gmp(x)  # [B, C]
        
        # Apply softmax to combine weights
        combine_weights = tf.nn.softmax(self.combine_weight)
        
        # Weighted combination
        ch = avg_pool * combine_weights[0] + max_pool * combine_weights[1]
        
        # Apply shared MLP
        ch = self.fc_shared(ch)
        ch = self.dropout(ch, training=training)
        ch = self.fc_out(ch)
        ch = Reshape((1, 1, self.filters))(ch)
        
        # Apply channel attention
        out = Multiply()([x, ch])
        
        # =========================================================
        # Step 2: Spatial Attention (if enabled)
        # =========================================================
        if self.use_spatial:
            # Multi-scale spatial attention
            spatial_feat = self.spatial_conv1(out)
            spatial_feat = self.spatial_bn(spatial_feat, training=training)
            spatial_att = self.spatial_conv2(spatial_feat)
            spatial_att = self.spatial_dropout(spatial_att, training=training)
            
            # Apply spatial attention
            out = Multiply()([out, spatial_att])
        
        # =========================================================
        # Step 3: Feature Refinement with Residual
        # =========================================================
        # Refine features
        refined = self.refine_conv(out)
        refined = self.refine_bn(refined, training=training)
        
        # Residual connection with learned gate
        # Use learnable gate to control information flow
        gate = tf.nn.sigmoid(refined)  # Learnable gate
        out = Add()([x, refined * gate])
        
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

class ImprovedDualAttentionBlock(Layer):
    def __init__(self, filters, reduction=8, use_spatial=False,
                 dropout_rate=0.1, **kwargs):
        super(ImprovedDualAttentionBlock, self).__init__(**kwargs)
        self.filters = filters
        self.reduction = max(1, reduction)
        self.use_spatial = use_spatial
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reduced_filters = max(1, self.filters // self.reduction)
        reg = l1_l2(l1=1e-6, l2=1e-5)

        self.gap = GlobalAveragePooling2D()
        self.gmp = GlobalMaxPooling2D()
        self.fc1 = Dense(
            reduced_filters,
            activation='relu',
            kernel_regularizer=reg
        )
        self.dropout1 = Dropout(self.dropout_rate)
        self.fc2 = Dense(
            self.filters,
            activation='sigmoid',
            kernel_regularizer=reg
        )

        if self.use_spatial:
            self.spatial_conv = Conv2D(
                1, 7, padding='same',
                activation='sigmoid',
                kernel_regularizer=reg
            )
            self.spatial_dropout = SpatialDropout2D(self.dropout_rate * 0.5)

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

        out = Add()([out, x])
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
# IMPROVED CASCADED ATTENTION BLOCK
# =========================================================
class ImprovedCascadedAttentionBlock(Layer):
    def __init__(self, filters, dropout_rate=0.15, **kwargs):
        super(ImprovedCascadedAttentionBlock, self).__init__(**kwargs)
        self.filters = filters
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)

        self.spatial_conv1 = Conv2D(
            max(1, self.filters // 2), 1, padding='same',
            kernel_regularizer=reg
        )
        self.spatial_conv2 = Conv2D(
            1, 7, padding='same', activation='sigmoid',
            kernel_regularizer=reg
        )
        self.spatial_dropout = SpatialDropout2D(0.05)

        self.channel_gap = GlobalAveragePooling2D()
        self.channel_gmp = GlobalMaxPooling2D()
        self.channel_fc1 = Dense(
            max(1, self.filters // 4),
            activation='relu',
            kernel_regularizer=reg
        )
        self.channel_dropout = Dropout(self.dropout_rate)
        self.channel_fc2 = Dense(
            self.filters,
            activation='sigmoid',
            kernel_regularizer=reg
        )

        self.pixel_conv1 = Conv2D(
            max(1, self.filters // 4), 3, padding='same',
            activation='relu',
            kernel_regularizer=reg
        )
        self.pixel_conv2 = Conv2D(
            1, 3, padding='same',
            activation='sigmoid',
            kernel_regularizer=reg
        )

        self.scale_avg_pool = AveragePooling2D(pool_size=(2, 2))
        self.scale_conv = Conv2D(
            self.filters, 1, padding='same',
            activation='sigmoid',
            kernel_regularizer=reg
        )
        self.scale_up = UpSampling2D(size=(2, 2), interpolation='bilinear')

        self.noise = GaussianNoise(0.005)

        super(ImprovedCascadedAttentionBlock, self).build(input_shape)

    def call(self, x, training=None):
        x_noisy = self.noise(x, training=training)

        spatial_feat = Activation('relu')(self.spatial_conv1(x_noisy))
        spatial_att = self.spatial_conv2(spatial_feat)
        spatial_att = self.spatial_dropout(spatial_att, training=training)
        x1 = Multiply()([x, spatial_att])

        gap = self.channel_gap(x1)
        gmp = self.channel_gmp(x1)
        channel_feat = Add()([gap, gmp])
        channel_feat = self.channel_fc1(channel_feat)
        channel_feat = self.channel_dropout(channel_feat, training=training)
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
        config.update({
            'filters': self.filters,
            'dropout_rate': self.dropout_rate
        })
        return config


# =========================================================
# PYRAMID ATTENTION FUSION
# =========================================================
class PyramidAttentionFusion(Layer):
    def __init__(self, filters, **kwargs):
        super(PyramidAttentionFusion, self).__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        self.att_1x1 = Conv2D(1, 1, padding='same', activation='sigmoid')
        self.att_3x3 = Conv2D(1, 3, padding='same', activation='sigmoid')
        self.att_5x5 = Conv2D(1, 5, padding='same', activation='sigmoid')

        self.fusion_conv = Conv2D(
            self.filters, 1, padding='same',
            kernel_initializer='he_normal'
        )
        self.fusion_bn = BatchNormalization()

        super(PyramidAttentionFusion, self).build(input_shape)

    def call(self, x, training=None):
        att1 = self.att_1x1(x)
        att3 = self.att_3x3(x)
        att5 = self.att_5x5(x)

        out1 = Multiply()([x, att1])
        out3 = Multiply()([x, att3])
        out5 = Multiply()([x, att5])

        concat = Concatenate()([out1, out3, out5])

        fused = self.fusion_conv(concat)
        fused = self.fusion_bn(fused, training=training)
        fused = Activation('relu')(fused)
        return fused

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config


# =========================================================
# SELF ATTENTION LAYER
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
# TAHAP 2: ASPP LITE
# =========================================================
class ASPPLite(Layer):
    def __init__(self, filters, **kwargs):
        super(ASPPLite, self).__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)

        self.branch1 = Conv2D(
            self.filters, 1, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.bn1 = BatchNormalization()

        self.branch2 = SeparableConv2D(
            self.filters, 3, dilation_rate=2, padding='same',
            depthwise_initializer='he_normal',
            pointwise_initializer='he_normal',
            depthwise_regularizer=reg,
            pointwise_regularizer=reg
        )
        self.bn2 = BatchNormalization()

        self.branch3 = SeparableConv2D(
            self.filters, 3, dilation_rate=4, padding='same',
            depthwise_initializer='he_normal',
            pointwise_initializer='he_normal',
            depthwise_regularizer=reg,
            pointwise_regularizer=reg
        )
        self.bn3 = BatchNormalization()

        self.branch4 = SeparableConv2D(
            self.filters, 3, dilation_rate=6, padding='same',
            depthwise_initializer='he_normal',
            pointwise_initializer='he_normal',
            depthwise_regularizer=reg,
            pointwise_regularizer=reg
        )
        self.bn4 = BatchNormalization()

        self.project = Conv2D(
            self.filters, 1, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.project_bn = BatchNormalization()

        super(ASPPLite, self).build(input_shape)

    def call(self, x, training=None):
        b1 = self.branch1(x)
        b1 = self.bn1(b1, training=training)
        b1 = Activation('relu')(b1)

        b2 = self.branch2(x)
        b2 = self.bn2(b2, training=training)
        b2 = Activation('relu')(b2)

        b3 = self.branch3(x)
        b3 = self.bn3(b3, training=training)
        b3 = Activation('relu')(b3)

        b4 = self.branch4(x)
        b4 = self.bn4(b4, training=training)
        b4 = Activation('relu')(b4)

        out = Concatenate()([b1, b2, b3, b4])
        out = self.project(out)
        out = self.project_bn(out, training=training)
        out = Activation('relu')(out)
        return out

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config


# =========================================================
# TAHAP 3: BOUNDARY REFINEMENT BLOCK
# =========================================================
class BoundaryRefinementBlock(Layer):
    def __init__(self, filters, dropout_rate=0.05, **kwargs):
        super(BoundaryRefinementBlock, self).__init__(**kwargs)
        self.filters = filters
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)

        self.conv1 = SeparableConv2D(
            self.filters, 3, padding='same',
            depthwise_initializer='he_normal',
            pointwise_initializer='he_normal',
            depthwise_regularizer=reg,
            pointwise_regularizer=reg
        )
        self.bn1 = BatchNormalization()

        self.conv2 = SeparableConv2D(
            self.filters, 3, padding='same',
            depthwise_initializer='he_normal',
            pointwise_initializer='he_normal',
            depthwise_regularizer=reg,
            pointwise_regularizer=reg
        )
        self.bn2 = BatchNormalization()

        self.edge_conv = Conv2D(
            1, 3, padding='same', activation='sigmoid',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.drop = SpatialDropout2D(self.dropout_rate)

        super(BoundaryRefinementBlock, self).build(input_shape)

    def call(self, x, training=None):
        out = self.conv1(x)
        out = self.bn1(out, training=training)
        out = Activation('relu')(out)

        out = self.conv2(out)
        out = self.bn2(out, training=training)
        out = Activation('relu')(out)

        edge_att = self.edge_conv(out)
        out = Multiply()([out, edge_att])
        out = self.drop(out, training=training)

        out = Add()([x, out])
        return out

    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'dropout_rate': self.dropout_rate
        })
        return config

# ======================================================================================
# 1. Focal Frequency Loss Module - Untuk menangani detail frekuensi tinggi (tepi/corner)
# ======================================================================================


# =========================================================
# SIMPLIFIED FOURIER UNIT
# =========================================================

class ImprovedGlobalFilterLayer(Layer):
    """
    Improved Global Filter Layer with better initialization and non-linear processing
    FIXED: Dynamic shape handling, mixed precision compatibility, and memory efficiency
    """
    def __init__(self, filters, use_separable=True, use_fft=False, **kwargs):
        super(ImprovedGlobalFilterLayer, self).__init__(**kwargs)
        self.filters = filters
        self.use_separable = use_separable
        self.use_fft = use_fft  # NEW: Optional FFT-based filtering
        self.h = None
        self.w = None
        
    def build(self, input_shape):
        # Reduced regularization for better learning
        reg = l1_l2(l1=1e-7, l2=1e-6)
        
        # Store spatial dimensions
        self.h = input_shape[1]
        self.w = input_shape[2]
        c = input_shape[3]
        
        # FIX: Handle dynamic shapes gracefully
        if self.h is None or self.w is None:
            # Use adaptive approach for dynamic shapes
            self.dynamic_shape = True
            self.spatial_adaptor = self.add_weight(
                name='spatial_adaptor',
                shape=(1, 1, 1, c),
                initializer='ones',
                trainable=True
            )
        else:
            self.dynamic_shape = False
        
        # =========================================================
        # 1. IMPROVED CHANNEL FILTER (better initialization)
        # =========================================================
        # FIX: Use variance scaling initialization for better convergence
        init_scale = tf.math.sqrt(2.0 / c)
        self.channel_filter = self.add_weight(
            name='channel_filter',
            shape=(1, 1, 1, c),
            initializer=tf.keras.initializers.RandomNormal(stddev=init_scale * 0.02),
            trainable=True,
            regularizer=reg
        )
        
        # =========================================================
        # 2. IMPROVED SPATIAL FILTER (with frequency domain option)
        # =========================================================
        if not self.dynamic_shape:
            if self.use_separable:
                # Separable approach with better initialization
                # Initialize with Gaussian-like pattern
                h_center = self.h // 2
                h_gauss = np.exp(-np.square(np.arange(self.h) - h_center) / (2 * (self.h/8)**2))
                h_init = h_gauss.reshape(1, self.h, 1, 1) * 0.1
                
                w_center = self.w // 2
                w_gauss = np.exp(-np.square(np.arange(self.w) - w_center) / (2 * (self.w/8)**2))
                w_init = w_gauss.reshape(1, 1, self.w, 1) * 0.1
                
                self.spatial_filter_h = self.add_weight(
                    name='spatial_filter_h',
                    shape=(1, self.h, 1, 1),
                    initializer=tf.keras.initializers.Constant(h_init),
                    trainable=True,
                    regularizer=reg
                )
                
                self.spatial_filter_w = self.add_weight(
                    name='spatial_filter_w',
                    shape=(1, 1, self.w, 1),
                    initializer=tf.keras.initializers.Constant(w_init),
                    trainable=True,
                    regularizer=reg
                )
            else:
                # Full 2D filter with frequency domain optimization
                if self.use_fft:
                    # Learn in frequency domain for better efficiency
                    self.freq_filter_real = self.add_weight(
                        name='freq_filter_real',
                        shape=(1, self.h, self.w, 1),
                        initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
                        trainable=True,
                        regularizer=reg
                    )
                    self.freq_filter_imag = self.add_weight(
                        name='freq_filter_imag',
                        shape=(1, self.h, self.w, 1),
                        initializer=tf.keras.initializers.Zeros(),
                        trainable=True,
                        regularizer=reg
                    )
                else:
                    # Spatial domain 2D filter
                    self.spatial_filter_2d = self.add_weight(
                        name='spatial_filter_2d',
                        shape=(1, self.h, self.w, 1),
                        initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
                        trainable=True,
                        regularizer=reg
                    )
        
        # =========================================================
        # 3. IMPROVED NON-LINEAR PROCESSING
        # =========================================================
        # Learnable scale and bias with better initialization
        self.scale = self.add_weight(
            name='scale',
            shape=(1, 1, 1, c),
            initializer=tf.keras.initializers.ones(),
            trainable=True,
            regularizer=reg
        )
        
        self.bias = self.add_weight(
            name='bias',
            shape=(1, 1, 1, c),
            initializer=tf.keras.initializers.Zeros(),
            trainable=True,
            regularizer=reg
        )
        
        # Add learnable gate for residual connection
        self.residual_gate = self.add_weight(
            name='residual_gate',
            shape=(1, 1, 1, 1),
            initializer=tf.keras.initializers.Constant(0.5),
            trainable=True
        )
        
        # =========================================================
        # 4. IMPROVED OUTPUT PROJECTION
        # =========================================================
        # Use separable convolution with batch norm for efficiency
        if self.use_separable:
            self.conv_out = SeparableConv2D(
                c, 3, padding='same',
                depthwise_initializer='he_normal',
                pointwise_initializer='he_normal',
                depthwise_regularizer=reg,
                pointwise_regularizer=reg
            )
        else:
            self.conv_out = Conv2D(
                c, 3, padding='same',
                kernel_initializer='he_normal',
                kernel_regularizer=reg
            )
        
        # =========================================================
        # 5. ADDITIONAL COMPONENTS
        # =========================================================
        self.bn_input = BatchNormalization()
        self.bn_filtered = BatchNormalization()
        self.bn_out = BatchNormalization()
        self.activation = Activation('relu')
        self.dropout = SpatialDropout2D(0.05)
        
        super(ImprovedGlobalFilterLayer, self).build(input_shape)

    def apply_spatial_filter(self, x, training=None):
        """Apply spatial filtering with optional FFT"""
        if self.dynamic_shape:
            # For dynamic shapes, use adaptive convolution
            x_filtered = x * self.spatial_adaptor
            return x_filtered
        
        if self.use_separable:
            # Separable filtering (efficient)
            spatial_filter_h = tf.cast(self.spatial_filter_h, x.dtype)
            spatial_filter_w = tf.cast(self.spatial_filter_w, x.dtype)
            x_filtered = x * spatial_filter_h
            x_filtered = x_filtered * spatial_filter_w
            return x_filtered
        else:
            if self.use_fft:
                # FFT-based filtering (more efficient for large kernels)
                # FIX: Handle FFT with proper normalization
                # NOTE: FFT is numerically unstable in float16, always compute in float32
                x_f32 = tf.cast(x, tf.float32)
                x_complex = tf.cast(x_f32, tf.complex64)
                x_fft = tf.signal.fft2d(x_complex)
                
                # Create complex filter
                freq_filter = tf.complex(
                    self.freq_filter_real,
                    self.freq_filter_imag
                )
                freq_filter = tf.cast(freq_filter, tf.complex64)
                
                # Apply in frequency domain
                filtered_fft = x_fft * freq_filter
                
                # Inverse FFT
                x_filtered = tf.signal.ifft2d(filtered_fft)
                x_filtered = tf.math.real(x_filtered)
                x_filtered = tf.cast(x_filtered, x.dtype)
                return x_filtered
            else:
                # Spatial domain filtering
                spatial_filter_2d = tf.cast(self.spatial_filter_2d, x.dtype)
                x_filtered = x * spatial_filter_2d
                return x_filtered

    def call(self, x, training=None):
        # FIX: Input normalization for stability.
        # Mean/variance reduction is numerically unstable in float16 under
        # mixed_float16 policy (risk of overflow/underflow), so always
        # compute statistics in float32 and cast back at the end.
        compute_dtype = x.dtype
        x_f32 = tf.cast(x, tf.float32)
        x_mean = tf.reduce_mean(x_f32, axis=[1, 2, 3], keepdims=True)
        x_std = tf.math.reduce_std(x_f32, axis=[1, 2, 3], keepdims=True) + 1e-6
        x_norm = (x_f32 - x_mean) / x_std
        x_norm = tf.cast(x_norm, compute_dtype)
        x_norm = self.bn_input(x_norm, training=training)
        
        # Apply channel filtering with scale and bias
        channel_filter = tf.cast(self.channel_filter, x.dtype)
        x_filtered = x_norm * channel_filter
        x_filtered = x_filtered * self.scale + self.bias
        
        # Apply spatial filtering
        x_filtered = self.apply_spatial_filter(x_filtered, training)
        
        # Apply non-linear transformation with dropout
        x_filtered = self.conv_out(x_filtered)
        x_filtered = self.bn_filtered(x_filtered, training=training)
        x_filtered = self.activation(x_filtered)
        x_filtered = self.dropout(x_filtered, training=training)
        
        # FIX: Gated residual connection
        residual_gate = tf.cast(tf.sigmoid(self.residual_gate), x.dtype)
        out = x_filtered * residual_gate + x_norm * (1 - residual_gate)
        
        # Final normalization
        out = self.bn_out(out, training=training)
        
        # Denormalize output (back in compute_dtype, cast mean/std accordingly)
        out = out * tf.cast(x_std, compute_dtype) + tf.cast(x_mean, compute_dtype)
        
        return out

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'use_separable': self.use_separable,
            'use_fft': self.use_fft
        })
        return config
    
# =========================================================
# GLOBAL FILTER LAYER (FIXED untuk Mixed Precision)
# =========================================================
class GlobalFilterLayer(Layer):
    def __init__(self, filters, **kwargs):
        super(GlobalFilterLayer, self).__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)

        h = input_shape[1]
        w = input_shape[2]
        c = input_shape[3]

        if h is None or w is None or c is None:
            raise ValueError("GlobalFilterLayer membutuhkan input shape statis untuk H, W, dan C.")

        # Channel-wise filter
        self.channel_filter = self.add_weight(
            name='channel_filter',
            shape=(1, 1, 1, c),
            initializer='ones',
            trainable=True
        )

        # Height-wise filter: broadcast ke (B, H, W, C)
        self.spatial_filter_h = self.add_weight(
            name='spatial_filter_h',
            shape=(1, h, 1, 1),
            initializer='ones',
            trainable=True
        )

        # Width-wise filter: broadcast ke (B, H, W, C)
        self.spatial_filter_w = self.add_weight(
            name='spatial_filter_w',
            shape=(1, 1, w, 1),
            initializer='ones',
            trainable=True
        )

        self.conv_out = Conv2D(
            c, 1, padding='same',
            kernel_regularizer=reg
        )
        self.bn_out = BatchNormalization()

        super(GlobalFilterLayer, self).build(input_shape)

    def call(self, x, training=None):
        channel_filter = tf.cast(self.channel_filter, x.dtype)
        spatial_filter_h = tf.cast(self.spatial_filter_h, x.dtype)
        spatial_filter_w = tf.cast(self.spatial_filter_w, x.dtype)

        x_filtered = x * channel_filter
        x_filtered = x_filtered * spatial_filter_h
        x_filtered = x_filtered * spatial_filter_w

        out = self.conv_out(x_filtered)
        out = self.bn_out(out, training=training)
        out = Add()([out, x])

        return out

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config

# =========================================================
# 2. Multi-Scale Feature Fusion dengan Adaptive Weights
# =========================================================



# =========================================================
# ADAPTIVE MULTI-SCALE FUSION (FIXED untuk Mixed Precision)
# =========================================================
class AdaptiveMultiScaleFusion(Layer):
    def __init__(self, filters, num_scales=3, **kwargs):
        super(AdaptiveMultiScaleFusion, self).__init__(**kwargs)
        self.filters = filters
        self.num_scales = num_scales
        
    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)
        
        # Convolutions untuk setiap scale
        self.scale_convs = []
        self.scale_bns = []
        for i in range(self.num_scales):
            dilation_rate = min(2**i, 4)  # Batasi maksimum 4
                
            conv = SeparableConv2D(
                self.filters, 3, 
                dilation_rate=dilation_rate, 
                padding='same',
                depthwise_regularizer=reg,
                pointwise_regularizer=reg
            )
            self.scale_convs.append(conv)
            self.scale_bns.append(BatchNormalization())
            
        # Adaptive weight generator
        self.weight_gap = GlobalAveragePooling2D()
        reduced_dim = max(8, input_shape[-1] // 8)
        self.weight_fc1 = Dense(reduced_dim, activation='relu', kernel_regularizer=reg)
        self.weight_fc2 = Dense(self.num_scales, activation='softmax', kernel_regularizer=reg)
        self.weight_dropout = Dropout(0.1)
        
        self.fusion_conv = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.fusion_bn = BatchNormalization()
        
        super(AdaptiveMultiScaleFusion, self).build(input_shape)
        
    def call(self, x, training=None):
        scale_features = []
        
        # Extract multi-scale features
        for i, (conv, bn) in enumerate(zip(self.scale_convs, self.scale_bns)):
            feat = conv(x)
            feat = bn(feat, training=training)
            feat = Activation('relu')(feat)
            scale_features.append(feat)
            
        # Generate adaptive weights
        pooled = self.weight_gap(x)
        weights = self.weight_fc1(pooled)
        weights = self.weight_dropout(weights, training=training)
        weights = self.weight_fc2(weights)  # [batch, num_scales]
        
        # Weighted sum dengan casting yang tepat
        weighted_sum = None
        for i, feat in enumerate(scale_features):
            weight = weights[:, i]
            weight = tf.reshape(weight, [-1, 1, 1, 1])
            weight = tf.cast(weight, feat.dtype)
            
            if weighted_sum is None:
                weighted_sum = feat * weight
            else:
                weighted_sum = weighted_sum + feat * weight
                
        out = self.fusion_conv(weighted_sum)
        out = self.fusion_bn(out, training=training)
        out = Activation('relu')(out)
        
        return out
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'num_scales': self.num_scales
        })
        return config


# =========================================================
# EDGE-AWARE ENHANCEMENT MODULE (FIXED)
# =========================================================

class ImprovedEdgeAwareEnhancement(Layer):
    """
    Improved Edge-Aware Enhancement dengan learnable edge detection
    Fixed version with better performance and stability
    """
    def __init__(self, filters, learnable_edges=True, use_mixed_precision=True, **kwargs):
        super(ImprovedEdgeAwareEnhancement, self).__init__(**kwargs)
        self.filters = filters
        self.learnable_edges = learnable_edges
        self.use_mixed_precision = use_mixed_precision
        
    def build(self, input_shape):
        # Reduced regularization
        reg = l1_l2(l1=1e-7, l2=1e-6)
        
        # =========================================================
        # 1. LEARNABLE EDGE DETECTION (if enabled)
        # =========================================================
        if self.learnable_edges:
            # Improved initialization for better edge detection
            # Initialize with Sobel-like patterns
            sobel_x_init = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
            sobel_y_init = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
            
            # Expand for input channels
            sobel_x_init = np.tile(sobel_x_init[:, :, np.newaxis, np.newaxis], 
                                  (1, 1, input_shape[-1], 1)) * 0.1
            sobel_y_init = np.tile(sobel_y_init[:, :, np.newaxis, np.newaxis], 
                                  (1, 1, input_shape[-1], 1)) * 0.1
            
            self.edge_kernel_x = self.add_weight(
                name='edge_kernel_x',
                shape=(3, 3, input_shape[-1], 1),
                initializer=tf.keras.initializers.Constant(sobel_x_init),
                trainable=True,
                regularizer=reg
            )
            self.edge_kernel_y = self.add_weight(
                name='edge_kernel_y',
                shape=(3, 3, input_shape[-1], 1),
                initializer=tf.keras.initializers.Constant(sobel_y_init),
                trainable=True,
                regularizer=reg
            )
        else:
            # Fixed Sobel but dengan per-channel edge detection
            sobel_x = tf.constant([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=tf.float32)
            sobel_y = tf.constant([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=tf.float32)
            
            # Expand for all channels
            self.sobel_x = tf.reshape(sobel_x, [3, 3, 1, 1])
            self.sobel_y = tf.reshape(sobel_y, [3, 3, 1, 1])
        
        # =========================================================
        # 2. EDGE FEATURE EXTRACTION (with proper residual)
        # =========================================================
        # First edge conv - reduces channels to filters // 2
        self.edge_conv1 = Conv2D(
            self.filters // 2, 3, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.edge_bn1 = BatchNormalization()
        
        # Second edge conv - increases back to filters
        self.edge_conv2 = Conv2D(
            self.filters, 3, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.edge_bn2 = BatchNormalization()
        
        # Residual projection for edge path (to match dimensions)
        # FIX: Always create projection for consistency
        self.edge_residual_proj = Conv2D(
            self.filters, 1, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        
        # =========================================================
        # 3. IMPROVED FUSION GATE (with spatial attention)
        # =========================================================
        # Spatial attention for fusion - improved with batch norm
        self.fusion_conv1 = Conv2D(
            self.filters // 4, 3, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.fusion_bn1 = BatchNormalization()
        self.fusion_conv2 = Conv2D(
            1, 1, padding='same',
            activation='sigmoid',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        
        # Channel attention for fusion - improved with layer norm
        self.fusion_gap = GlobalAveragePooling2D()
        self.fusion_fc1 = Dense(
            max(4, self.filters // 8),
            activation='relu',
            kernel_regularizer=reg
        )
        self.fusion_fc2 = Dense(
            self.filters,
            activation='sigmoid',
            kernel_regularizer=reg
        )
        self.fusion_dropout = Dropout(0.1)
        
        # =========================================================
        # 4. RESIDUAL PROJECTION for main path
        # =========================================================
        self.residual_proj = Conv2D(
            self.filters, 1, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        
        # =========================================================
        # 5. ADDITIONAL: Output refinement
        # =========================================================
        self.output_conv = Conv2D(
            self.filters, 3, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.output_bn = BatchNormalization()
        
        super(ImprovedEdgeAwareEnhancement, self).build(input_shape)
        
    def call(self, x, training=None):
        # Store original dtype for mixed precision
        original_dtype = x.dtype
        
        # =========================================================
        # Step 1: Edge Detection (optimized)
        # =========================================================
        if self.learnable_edges:
            # Learnable edge detection (per-channel)
            # FIX: Use tf.nn.depthwise_conv2d for better efficiency
            edges_x = tf.nn.depthwise_conv2d(
                x, self.edge_kernel_x, 
                strides=[1, 1, 1, 1], 
                padding='SAME',
                data_format='NHWC'
            )
            edges_y = tf.nn.depthwise_conv2d(
                x, self.edge_kernel_y, 
                strides=[1, 1, 1, 1], 
                padding='SAME',
                data_format='NHWC'
            )
            edges = tf.sqrt(tf.square(edges_x) + tf.square(edges_y) + 1e-6)
        else:
            # Fixed Sobel - optimized without loop
            x_float = tf.cast(x, tf.float32)
            
            # Use depthwise conv for efficiency
            edges_x = tf.nn.depthwise_conv2d(
                x_float, self.sobel_x,
                strides=[1, 1, 1, 1],
                padding='SAME'
            )
            edges_y = tf.nn.depthwise_conv2d(
                x_float, self.sobel_y,
                strides=[1, 1, 1, 1],
                padding='SAME'
            )
            edges = tf.sqrt(tf.square(edges_x) + tf.square(edges_y) + 1e-6)
            edges = tf.cast(edges, original_dtype)
        
        # =========================================================
        # Step 2: Edge Feature Enhancement with Proper Residual
        # =========================================================
        # First convolution
        edge_features = self.edge_conv1(edges)
        edge_features = self.edge_bn1(edge_features, training=training)
        edge_features = Activation('relu')(edge_features)
        
        # Save for residual (always project)
        edge_features_residual = self.edge_residual_proj(edge_features)
        
        # Second convolution
        edge_features = self.edge_conv2(edge_features)
        edge_features = self.edge_bn2(edge_features, training=training)
        
        # Add residual
        edge_features = Add()([edge_features, edge_features_residual])
        edge_features = Activation('relu')(edge_features)
        
        # =========================================================
        # Step 3: Adaptive Fusion with Spatial and Channel Attention
        # =========================================================
        # Spatial attention gate - improved
        spatial_gate = self.fusion_conv1(x)
        spatial_gate = self.fusion_bn1(spatial_gate, training=training)
        spatial_gate = Activation('relu')(spatial_gate)
        spatial_gate = self.fusion_conv2(spatial_gate)
        
        # Channel attention gate - improved
        channel_gate = self.fusion_gap(x)
        channel_gate = self.fusion_fc1(channel_gate)
        channel_gate = self.fusion_dropout(channel_gate, training=training)
        channel_gate = self.fusion_fc2(channel_gate)
        channel_gate = Reshape((1, 1, self.filters))(channel_gate)
        
        # Combined gate with temperature scaling for sharper attention
        temperature = 1.0
        fusion_weight = spatial_gate * channel_gate
        fusion_weight = tf.pow(fusion_weight, 1.0 / temperature)
        fusion_weight = tf.clip_by_value(fusion_weight, 0.0, 1.0)
        
        # =========================================================
        # Step 4: Apply Enhancement with Residual
        # =========================================================
        # Project original features
        x_proj = self.residual_proj(x)
        
        # Apply edge enhancement with adaptive weighting
        enhanced = x_proj + edge_features * fusion_weight
        
        # Optional: Final refinement
        enhanced = self.output_conv(enhanced)
        enhanced = self.output_bn(enhanced, training=training)
        enhanced = Activation('relu')(enhanced)
        
        # Final residual connection
        output = Add()([x_proj, enhanced])
        
        return output
    
    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1], input_shape[2], self.filters)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'learnable_edges': self.learnable_edges,
            'use_mixed_precision': self.use_mixed_precision
        })
        return config
    
class EdgeAwareEnhancement(Layer):
    def __init__(self, filters, **kwargs):
        super(EdgeAwareEnhancement, self).__init__(**kwargs)
        self.filters = filters
        
    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)
        
        # Sobel edge detection kernels sebagai tensor
        sobel_x = tf.constant([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=tf.float32)
        sobel_y = tf.constant([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=tf.float32)
        
        # Reshape untuk convolution
        self.sobel_x = tf.reshape(sobel_x, [3, 3, 1, 1])
        self.sobel_y = tf.reshape(sobel_y, [3, 3, 1, 1])
        
        # Edge feature extraction
        self.edge_conv1 = Conv2D(self.filters // 2, 3, padding='same', kernel_regularizer=reg)
        self.edge_bn1 = BatchNormalization()
        self.edge_conv2 = Conv2D(self.filters, 3, padding='same', kernel_regularizer=reg)
        
        # Feature fusion
        self.fusion_gate = Conv2D(self.filters, 1, activation='sigmoid', kernel_regularizer=reg)
        
        super(EdgeAwareEnhancement, self).build(input_shape)
        
    def call(self, x, training=None):
        # Pastikan x dalam float32 untuk edge detection
        x_float = tf.cast(x, tf.float32)
        
        # Apply Sobel edge detection
        x_gray = tf.reduce_mean(x_float, axis=-1, keepdims=True)
        
        edges_x = tf.nn.conv2d(x_gray, self.sobel_x, strides=[1,1,1,1], padding='SAME')
        edges_y = tf.nn.conv2d(x_gray, self.sobel_y, strides=[1,1,1,1], padding='SAME')
        edges = tf.sqrt(edges_x**2 + edges_y**2 + 1e-6)
        
        # Kembalikan ke dtype original
        edges = tf.cast(edges, x.dtype)
        
        # Edge feature enhancement
        edge_features = self.edge_conv1(edges)
        edge_features = self.edge_bn1(edge_features, training=training)
        edge_features = Activation('relu')(edge_features)
        edge_features = self.edge_conv2(edge_features)
        
        # Adaptive fusion gate
        fusion_weight = self.fusion_gate(x)
        
        # Enhance edges in original features
        enhanced = x + edge_features * fusion_weight
        
        return enhanced
    
    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config

# =========================================================
# UNCERTAINTY-AWARE REFINEMENT MODULE
# =========================================================
class UncertaintyAwareRefinement(Layer):
    def __init__(self, filters, **kwargs):
        super(UncertaintyAwareRefinement, self).__init__(**kwargs)
        self.filters = filters
        
    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)
        
        # Feature variance estimation
        self.var_conv1 = Conv2D(self.filters, 3, padding='same', kernel_regularizer=reg)
        self.var_conv2 = Conv2D(1, 3, padding='same', activation='sigmoid', kernel_regularizer=reg)
        
        # Refinement network
        self.refine_conv1 = Conv2D(self.filters, 3, padding='same', kernel_regularizer=reg)
        self.refine_bn1 = BatchNormalization()
        self.refine_conv2 = Conv2D(self.filters, 3, padding='same', kernel_regularizer=reg)
        self.refine_dropout = SpatialDropout2D(0.1)
        
        super(UncertaintyAwareRefinement, self).build(input_shape)
        
    def call(self, x, training=None):
        # Estimate uncertainty (variance across channels)
        x_var = tf.math.reduce_variance(x, axis=-1, keepdims=True)
        uncertainty_map = self.var_conv1(x)
        uncertainty_map = self.var_conv2(uncertainty_map)
        
        # Refine uncertain regions
        refined = self.refine_conv1(x)
        refined = self.refine_bn1(refined, training=training)
        refined = Activation('relu')(refined)
        refined = self.refine_conv2(refined)
        refined = self.refine_dropout(refined, training=training)
        
        # Apply uncertainty-guided refinement
        out = x * (1 - uncertainty_map) + refined * uncertainty_map
        
        return out
    
    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config


# =========================================================
# MULTI-SCALE CONTEXT AGGREGATION (Tambahan baru)
# =========================================================
class MultiScaleContextAggregation(Layer):
    def __init__(self, filters, **kwargs):
        super(MultiScaleContextAggregation, self).__init__(**kwargs)
        self.filters = filters
        
    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)
        
        # Parallel branches dengan different receptive fields
        # FIX: was referencing an undefined global `filters` (NameError).
        # Must use self.filters, which is set in __init__.
        self.branch3x3 = Conv2D(self.filters, 3, padding='same', dilation_rate=1, kernel_regularizer=reg)
        self.branch5x5 = Conv2D(self.filters, 3, padding='same', dilation_rate=2, kernel_regularizer=reg)
        self.branch7x7 = Conv2D(self.filters, 3, padding='same', dilation_rate=3, kernel_regularizer=reg)
        self.branch9x9 = Conv2D(self.filters, 3, padding='same', dilation_rate=4, kernel_regularizer=reg)
        
        # Channel attention for fusion
        self.fusion_gap = GlobalAveragePooling2D()
        self.fusion_fc1 = Dense(max(8, self.filters // 8), activation='relu', kernel_regularizer=reg)
        self.fusion_fc2 = Dense(4, activation='softmax', kernel_regularizer=reg)
        
        # Output projection
        self.project = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.project_bn = BatchNormalization()
        
        super(MultiScaleContextAggregation, self).build(input_shape)
        
    def call(self, x, training=None):
        # Multi-scale features
        f1 = Activation('relu')(self.branch3x3(x))
        f2 = Activation('relu')(self.branch5x5(x))
        f3 = Activation('relu')(self.branch7x7(x))
        f4 = Activation('relu')(self.branch9x9(x))
        
        # Adaptive fusion weights
        pooled = self.fusion_gap(x)
        weights = self.fusion_fc1(pooled)
        weights = self.fusion_fc2(weights)  # [B, 4]
        
        # Weighted sum
        fused = None
        for i, f in enumerate([f1, f2, f3, f4]):
            w = tf.reshape(weights[:, i], [-1, 1, 1, 1])
            w = tf.cast(w, f.dtype)
            if fused is None:
                fused = f * w
            else:
                fused = fused + f * w
                
        # Residual connection
        out = self.project(fused)
        out = self.project_bn(out, training=training)
        out = Add()([out, x])
        out = Activation('relu')(out)
        
        return out

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config


class EdgeDetectionHead(Layer):
    """
    Additional edge detection branch untuk membantu model belajar edge
    """
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        
    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)
        
        # Edge-specific convolutions
        self.edge_conv1 = Conv2D(self.filters // 2, 3, padding='same', 
                                  kernel_regularizer=reg)
        self.edge_bn1 = BatchNormalization()
        
        self.edge_conv2 = Conv2D(self.filters // 4, 3, padding='same',
                                  kernel_regularizer=reg)
        self.edge_bn2 = BatchNormalization()
        
        # Output edge map
        self.edge_out = Conv2D(1, 1, activation='sigmoid', padding='same',
                                kernel_regularizer=reg)
        
        super().build(input_shape)
        
    def call(self, x, training=None):
        x = self.edge_conv1(x)
        x = self.edge_bn1(x, training=training)
        x = Activation('relu')(x)
        
        x = self.edge_conv2(x)
        x = self.edge_bn2(x, training=training)
        x = Activation('relu')(x)
        
        edge_map = self.edge_out(x)
        
        return edge_map

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config

# =========================================================
# IMPROVED HIERARCHICAL ATTENTION U-NET
# TAHAP 1 + 2 + 3
# =========================================================
class ImprovedHierarchicalAttentionUNetV2:
    def __init__(
        self,
        input_shape=(64, 64, 1),
        base_filters=8,
        l1_reg=1e-5,
        l2_reg=1e-4,
        dropout_rate=0.3,
        deep_supervision=True
    ):
        self.input_shape = input_shape
        self.base_filters = base_filters
        self.l1_reg = l1_reg
        self.l2_reg = l2_reg
        self.dropout_rate = dropout_rate
        self.deep_supervision = deep_supervision

    def residual_block(self, x, filters, dropout=True):
        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)
        shortcut = x

        x = Conv2D(
            filters, 3, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        if dropout:
            x = SpatialDropout2D(0.03)(x)

        x = Conv2D(
            filters, 3, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )(x)
        x = BatchNormalization()(x)

        if shortcut.shape[-1] != filters:
            shortcut = Conv2D(
                filters, 1, padding='same',
                kernel_regularizer=reg
            )(shortcut)
            shortcut = BatchNormalization()(shortcut)

        x = Add()([x, shortcut])
        x = Activation('relu')(x)
        return x

    def encoder_block(self, x, filters, depth=0):
        x = self.residual_block(x, filters, dropout=True)

        # FIX: the attention-block dropout used to be hard-capped at 0.15
        # via min(self.dropout_rate, 0.15), which silently made the
        # 'improved' (0.15) and 'balanced' (0.2) configs produce IDENTICAL
        # attention dropout despite different dropout_rate settings -- this
        # would have invalidated any ablation comparing dropout_rate.
        # Now the configured dropout_rate is used directly (still clipped
        # to a sane upper bound to avoid pathological values).
        attn_dropout = min(self.dropout_rate, 0.5)

        if depth <= 1:
            x = ImprovedDualAttentionBlock(
                filters,
                use_spatial=False,
                dropout_rate=attn_dropout
            )(x)
        else:
            x = ImprovedDualAttentionBlock(
                filters,
                use_spatial=True,
                dropout_rate=attn_dropout
            )(x)

        # if depth >= 2:
        #     x = ImprovedCascadedAttentionBlock(
        #         filters,
        #         dropout_rate=attn_dropout
        #     )(x)

        if depth >= 3:
            survival_prob = max(0.7, 0.95 - 0.05 * depth)
            x = StochasticDepthBlock(survival_prob=survival_prob)(x)

        return x

    # =========================
    # TAHAP 2: ASPP + Self-Attention
    # =========================
    def bottleneck_block(self, x, filters):
        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)

        x = ASPPLite(filters)(x)
        
        # Gunakan GlobalFilterLayer yang lebih stabil
        x = ImprovedGlobalFilterLayer(filters)(x)

        x = Conv2D(filters, 3, padding='same', kernel_regularizer=reg)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        # x = SelfAttentionLayer(filters)(x)
        x = Dropout(0.1)(x)
        x = Activation('relu')(x)
        
        # Adaptive Multi-Scale Fusion
        x = AdaptiveMultiScaleFusion(filters, num_scales=3)(x)

        return x


    # =========================
    # TAHAP 3: Boundary Refinement di decoder
    # =========================
    def decoder_block(self, x, skip, filters, depth=0):
        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)

        x = UpSampling2D(size=(2, 2), interpolation='bilinear')(x)
        x = Conv2D(filters, 3, padding='same', kernel_regularizer=reg)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        attended_skip = ImprovedLightAttentionGate(filters, dropout_rate=0.05)([skip, x])

        x = Concatenate()([x, attended_skip])
        x = self.residual_block(x, filters, dropout=False)
        
        # Tambahkan Edge-Aware Enhancement
        x = ImprovedEdgeAwareEnhancement(filters)(x)

        # FIX: same dropout-cap fix applied here for consistency with encoder_block
        attn_dropout = min(self.dropout_rate, 0.5)

        if depth >= 1:
            x = ImprovedDualAttentionBlock(filters, use_spatial=True, dropout_rate=attn_dropout)(x)
        else:
            x = ImprovedDualAttentionBlock(filters, use_spatial=False, dropout_rate=attn_dropout)(x)

        # x = BoundaryRefinementBlock(filters, dropout_rate=0.03)(x)
        
        # Tambahkan Uncertainty-Aware Refinement di decoder akhir
        if depth == 0:
            x = UncertaintyAwareRefinement(filters)(x)

        if depth == 0:  # Hanya di final decoder
            x = SpatialDropout2D(0.05)(x)

        return x

    # =========================
    # TAHAP 1: Deep Supervision Head
    # =========================
    def supervision_head(self, x, upsample_factor, name):
        out = Conv2D(
            1, 1,
            activation='sigmoid',
            padding='same',
            dtype='float32'
        )(x)

        if upsample_factor > 1:
            out = UpSampling2D(
                size=(upsample_factor, upsample_factor),
                interpolation='bilinear'
            )(out)

        out = tf.keras.layers.Activation('linear', dtype='float32', name=name)(out)
        return out

    def build_model(self):
        inputs = Input(shape=self.input_shape)

        x = inputs

        # Encoder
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

        # Decoder
        d4 = self.decoder_block(b, e4, self.base_filters * 8, depth=3)
        d3 = self.decoder_block(d4, e3, self.base_filters * 4, depth=2)
        d2 = self.decoder_block(d3, e2, self.base_filters * 2, depth=1)
        d1 = self.decoder_block(d2, e1, self.base_filters, depth=0)

        # d1 = PyramidAttentionFusion(self.base_filters)(d1)
        d1 = BoundaryRefinementBlock(self.base_filters, dropout_rate=0.0)(d1)
        d1 = SpatialDropout2D(0.05)(d1)

        main_output = Conv2D(
            1, 1,
            activation='sigmoid',
            padding='same',
            dtype='float32',
            name='main_output'
        )(d1)

        if self.deep_supervision:
            aux_d2 = self.supervision_head(d2, upsample_factor=2, name='aux_d2')
            aux_d3 = self.supervision_head(d3, upsample_factor=4, name='aux_d3')
            aux_d4 = self.supervision_head(d4, upsample_factor=8, name='aux_d4')

            model = Model(
                inputs=inputs,
                outputs=[main_output, aux_d2, aux_d3, aux_d4],
                name='ImprovedHierarchicalAttentionUNetV2'
            )
        else:
            model = Model(
                inputs=inputs,
                outputs=main_output,
                name='ImprovedHierarchicalAttentionUNetV2'
            )

        return model


# =========================================================
# BUILDER
# =========================================================
def build_regularized_model_v2(
    input_shape=(64, 64, 1),
    base_filters=8,
    version='improved',
    deep_supervision=True
):
    if version == 'improved':
        model_builder = ImprovedHierarchicalAttentionUNetV2(
            input_shape=input_shape,
            base_filters=base_filters,
            l1_reg=1e-6,
            l2_reg=1e-5,
            dropout_rate=0.15,
            deep_supervision=deep_supervision
        )
        return model_builder.build_model()

    elif version == 'balanced':
        model_builder = ImprovedHierarchicalAttentionUNetV2(
            input_shape=input_shape,
            base_filters=base_filters,
            l1_reg=5e-6,
            l2_reg=5e-5,
            dropout_rate=0.2,
            deep_supervision=deep_supervision
        )
        return model_builder.build_model()

    else:
        model_builder = ImprovedHierarchicalAttentionUNetV2(
            input_shape=input_shape,
            base_filters=base_filters,
            l1_reg=1e-6,
            l2_reg=1e-5,
            dropout_rate=0.15,
            deep_supervision=deep_supervision
        )
        return model_builder.build_model()