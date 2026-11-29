import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D,Conv2DTranspose, SeparableConv2D, MaxPooling2D, UpSampling2D,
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
mixed_precision.set_global_policy("mixed_bfloat16")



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
        self.psi_bn  = BatchNormalization()
        self.out_bn  = BatchNormalization()
        self.dropout = Dropout(self.dropout_rate)

        self.residual_gate = self.add_weight(
            name='residual_gate',
            shape=(),
            initializer=tf.keras.initializers.constant(0.1),
            trainable=True
        )

        super(ImprovedLightAttentionGate, self).build(input_shape)

    def call(self, inputs, training=None):
        encoder_feat, decoder_feat = inputs

        # ── Resize decoder ke ukuran encoder jika berbeda ──────────
        # Gunakan tf.image.resize langsung (bukan tf.cond) — lebih
        # stabil saat build graph. Cast ke dtype encoder agar konsisten.
        enc_h = tf.shape(encoder_feat)[1]
        enc_w = tf.shape(encoder_feat)[2]

        # Cast decoder ke dtype encoder dulu (atasi float16 vs float32)
        decoder_feat = tf.cast(decoder_feat, encoder_feat.dtype)

        # Resize selalu — tf.image.resize no-op jika size sudah sama
        decoder_feat = tf.image.resize(
            decoder_feat,
            [enc_h, enc_w],
            method='bilinear'
        )
        # Kembalikan ke dtype asli setelah resize (resize output = float32)
        decoder_feat = tf.cast(decoder_feat, encoder_feat.dtype)

        # ── Attention computation ───────────────────────────────────
        theta_x = self.theta_x(encoder_feat)
        phi_g   = self.phi_g(decoder_feat)

        att = Add()([theta_x, phi_g])
        att = Activation('relu')(att)
        att = self.psi(att)
        att = self.psi_bn(att, training=training)
        att = Activation('sigmoid')(att)
        att = self.dropout(att, training=training)

        # Attended encoder feature
        attended = Multiply()([encoder_feat, att])

        # Learnable residual gate
        gate = tf.cast(tf.nn.sigmoid(self.residual_gate), attended.dtype)
        out  = attended + gate * encoder_feat
        out  = self.out_bn(out, training=training)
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
            self.spatial_dropout = SpatialDropout2D(0.05)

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


class LinearSelfAttentionLayer(Layer):
    """
    Linear Self-Attention: O(N) complexity vs O(N²) standard self-attention.
    Menggunakan kernel feature map (ELU+1) sebagai approximasi softmax.
    Aman untuk input besar (128×128, 256×256).
    """
    def __init__(self, filters, num_heads=4, **kwargs):
        super(LinearSelfAttentionLayer, self).__init__(**kwargs)
        self.filters = filters
        self.num_heads = num_heads

    def build(self, input_shape):
        reg = l1_l2(l1=1e-7, l2=1e-6)
        assert self.filters % self.num_heads == 0, \
            f"filters ({self.filters}) harus habis dibagi num_heads ({self.num_heads})"

        self.head_dim = self.filters // self.num_heads

        self.query_conv = Conv2D(
            self.filters, 1, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.key_conv = Conv2D(
            self.filters, 1, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.value_conv = Conv2D(
            self.filters, 1, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.out_conv = Conv2D(
            self.filters, 1, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )

        # Learnable gamma untuk residual — init 0 agar awal training stabil
        self.gamma = self.add_weight(
            name='gamma',
            shape=(),
            initializer='zeros',
            trainable=True
        )

        self.bn = BatchNormalization()

        super(LinearSelfAttentionLayer, self).build(input_shape)

    def _feature_map(self, x):
        """
        Kernel feature map sebagai approximasi softmax.
        φ(x) = ELU(x) + 1  → selalu positif, mendekati exp(x) secara lokal.
        """
        return tf.nn.elu(x) + 1.0

    def call(self, x, training=None):
        shape   = tf.shape(x)
        B       = shape[0]
        H       = shape[1]
        W       = shape[2]
        N       = H * W
        C       = self.filters
        h       = self.num_heads
        d       = self.head_dim

        Q = self.query_conv(x)
        K = self.key_conv(x)
        V = self.value_conv(x)

        Q = tf.reshape(Q, [B, N, h, d])
        Q = tf.transpose(Q, [0, 2, 1, 3])

        K = tf.reshape(K, [B, N, h, d])
        K = tf.transpose(K, [0, 2, 1, 3])

        V = tf.reshape(V, [B, N, h, d])
        V = tf.transpose(V, [0, 2, 1, 3])

        scale = tf.cast(tf.math.rsqrt(tf.cast(d, tf.float32)), Q.dtype)
        Q = self._feature_map(Q * scale)
        K = self._feature_map(K)

        KtV = tf.matmul(K, V, transpose_a=True)
        numerator = tf.matmul(Q, KtV)

        K_sum = tf.reduce_sum(K, axis=2, keepdims=True)
        denominator = tf.reduce_sum(
            Q * tf.broadcast_to(K_sum, tf.shape(Q)),
            axis=-1, keepdims=True
        ) + 1e-4  # ← lebih besar dari 1e-6 untuk bfloat16 safety

        attn_out = numerator / denominator
        attn_out = tf.clip_by_value(attn_out, -1e4, 1e4)

        # ── Reshape balik ke [B, H, W, C] DULU sebelum out_conv ──
        attn_out = tf.transpose(attn_out, [0, 2, 1, 3])   # [B, N, h, d]
        attn_out = tf.reshape(attn_out, [B, H, W, C])       # [B, H, W, C]

        # ── Baru apply out_conv + BN ──
        attn_out = self.out_conv(attn_out)
        attn_out = self.bn(attn_out, training=training)

        out = x + self.gamma * attn_out
        return out

    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'num_heads': self.num_heads
        })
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

class GlobalFilterLayer(Layer):
    def __init__(self, filters, **kwargs):
        super(GlobalFilterLayer, self).__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)

        h = input_shape[1]
        w = input_shape[2]
        c = input_shape[3]

        self.channel_filter = self.add_weight(
            name='channel_filter',
            shape=(1, 1, 1, c),   # broadcast ke (B, H, W, C) ✓
            initializer='ones',
            trainable=True
        )

        self.spatial_filter_h = self.add_weight(
            name='spatial_filter_h',
            shape=(1, h, 1, 1),   # ← WAJIB ada leading 1 untuk batch dim
            initializer='ones',
            trainable=True
        )

        self.spatial_filter_w = self.add_weight(
            name='spatial_filter_w',
            shape=(1, 1, w, 1),   # ← WAJIB ada leading 1 untuk batch dim
            initializer='ones',
            trainable=True
        )

        self.conv_out = Conv2D(c, 1, padding='same', kernel_regularizer=reg)
        self.bn_out = BatchNormalization()

        super(GlobalFilterLayer, self).build(input_shape)

    def call(self, x, training=None):
        ch_f  = tf.cast(self.channel_filter,   x.dtype)
        sp_h  = tf.cast(self.spatial_filter_h, x.dtype)
        sp_w  = tf.cast(self.spatial_filter_w, x.dtype)

        x_filtered = x * ch_f   # (B, H, W, C) * (1, 1, 1, C) → (B, H, W, C)
        x_filtered = x_filtered * sp_h  # * (1, H, 1, 1) → (B, H, W, C)
        x_filtered = x_filtered * sp_w  # * (1, 1, W, 1) → (B, H, W, C)

        out = self.conv_out(x_filtered)
        out = self.bn_out(out, training=training)
        out = Add()([out, x])
        return out

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config


class ImprovedGlobalFilterLayer(Layer):
    """
    Improved Global Filter Layer with better initialization and non-linear processing
    """
    def __init__(self, filters, use_separable=True, **kwargs):
        super(ImprovedGlobalFilterLayer, self).__init__(**kwargs)
        self.filters = filters
        self.use_separable = use_separable

    def build(self, input_shape):
        # Reduced regularization for better learning
        reg = l1_l2(l1=1e-7, l2=1e-6)
        
        h = input_shape[1]
        w = input_shape[2]
        c = input_shape[3]
        
        if h is None or w is None or c is None:
            raise ValueError("ImprovedGlobalFilterLayer membutuhkan input shape statis untuk H, W, dan C.")
        
        # =========================================================
        # 1. IMPROVED CHANNEL FILTER (better initialization)
        # =========================================================
        # Initialize with small positive values instead of ones
        self.channel_filter = self.add_weight(
            name='channel_filter',
            shape=(1, 1, 1, c),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
            trainable=True,
            regularizer=reg
        )
        
        # =========================================================
        # 2. IMPROVED SPATIAL FILTER (2D separable or full 2D)
        # =========================================================
        if self.use_separable:
            # Separable approach (H and W separate) - lebih efisien
            self.spatial_filter_h = self.add_weight(
                name='spatial_filter_h',
                shape=(1, h, 1, 1),
                initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
                trainable=True,
                regularizer=reg
            )
            
            self.spatial_filter_w = self.add_weight(
                name='spatial_filter_w',
                shape=(1, 1, w, 1),
                initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
                trainable=True,
                regularizer=reg
            )
        else:
            # Full 2D filter - lebih powerful tapi lebih banyak parameter
            self.spatial_filter_2d = self.add_weight(
                name='spatial_filter_2d',
                shape=(1, h, w, 1),
                initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
                trainable=True,
                regularizer=reg
            )
        
        # =========================================================
        # 3. NON-LINEAR PROCESSING (add non-linearity)
        # =========================================================
        # Learnable scale and bias
        self.scale = self.add_weight(
            name='scale',
            shape=(1, 1, 1, c),
            initializer=tf.keras.initializers.ones(),
            trainable=True
        )
        
        self.bias = self.add_weight(
            name='bias',
            shape=(1, 1, 1, c),
            initializer=tf.keras.initializers.zeros(),
            trainable=True
        )
        
        # =========================================================
        # 4. OUTPUT PROJECTION (more powerful)
        # =========================================================
        # Use separable convolution for efficiency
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
        
        self.bn1 = BatchNormalization()
        self.bn2 = BatchNormalization()
        self.activation = Activation('relu')
        
        super(ImprovedGlobalFilterLayer, self).build(input_shape)

    def call(self, x, training=None):
        # Cast weights to match input dtype
        channel_filter = tf.cast(self.channel_filter, x.dtype)
        
        # Apply channel filtering with scale and bias
        x_filtered = x * channel_filter
        x_filtered = x_filtered * self.scale + self.bias
        
        # Apply spatial filtering
        if self.use_separable:
            spatial_filter_h = tf.cast(self.spatial_filter_h, x.dtype)
            spatial_filter_w = tf.cast(self.spatial_filter_w, x.dtype)
            x_filtered = x_filtered * spatial_filter_h
            x_filtered = x_filtered * spatial_filter_w
        else:
            spatial_filter_2d = tf.cast(self.spatial_filter_2d, x.dtype)
            x_filtered = x_filtered * spatial_filter_2d
        
        # Apply non-linear transformation
        x_filtered = self.conv_out(x_filtered)
        x_filtered = self.bn1(x_filtered, training=training)
        x_filtered = self.activation(x_filtered)
        
        # Residual connection with proper ordering
        out = Add()([x_filtered, x])
        out = self.bn2(out, training=training)
        
        return out

    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'use_separable': self.use_separable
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
        self.weight_dropout = Dropout(0.08)
        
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
    def __init__(self, filters, learnable_edges=True, **kwargs):
        super(ImprovedEdgeAwareEnhancement, self).__init__(**kwargs)
        self.filters = filters
        self.learnable_edges = learnable_edges
        
    def build(self, input_shape):
        reg = l1_l2(l1=1e-7, l2=1e-6)
        in_channels = input_shape[-1]
        
        # =========================================================
        # 1. LEARNABLE EDGE DETECTION dengan dtype-safe weights
        # =========================================================
        if self.learnable_edges:
            # Buat init yang di-tile ke semua channel
            sobel_x = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
            sobel_y = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=np.float32)
            
            # shape: (3, 3, in_channels, 1)
            kx_init = np.tile(
                sobel_x[:, :, np.newaxis, np.newaxis], 
                [1, 1, in_channels, 1]
            ) * 0.1  # scale kecil agar tidak dominan di awal
            
            ky_init = np.tile(
                sobel_y[:, :, np.newaxis, np.newaxis],
                [1, 1, in_channels, 1]
            ) * 0.1

            self.edge_kernel_x = self.add_weight(
                name='edge_kernel_x',
                shape=(3, 3, in_channels, 1),
                initializer=tf.keras.initializers.Constant(kx_init),
                trainable=True,
                regularizer=l1_l2(1e-7, 1e-6),
                dtype=tf.float32
            )
            self.edge_kernel_y = self.add_weight(
                name='edge_kernel_y',
                shape=(3, 3, in_channels, 1),
                initializer=tf.keras.initializers.Constant(ky_init),
                trainable=True,
                regularizer=l1_l2(1e-7, 1e-6),
                dtype=tf.float32
            )
        else:
            # Fixed Sobel — reshape untuk per-channel (depthwise style)
            sobel_x = tf.constant(
                [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                dtype=tf.float32
            )
            sobel_y = tf.constant(
                [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                dtype=tf.float32
            )
            self.sobel_x = tf.reshape(sobel_x, [3, 3, 1, 1])
            self.sobel_y = tf.reshape(sobel_y, [3, 3, 1, 1])
        
        # =========================================================
        # 2. MULTI-SCALE EDGE FEATURE EXTRACTION
        #    Dua conv dengan skip — menangkap edge di berbagai skala
        # =========================================================
        # Branch 1: fine-grained edge (3×3)
        self.edge_conv1a = Conv2D(
            self.filters // 2, 3, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.edge_bn1a = BatchNormalization()

        # Branch 2: coarse edge (5×5 via dilation)
        self.edge_conv1b = Conv2D(
            self.filters // 2, 3, padding='same',
            dilation_rate=2,
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.edge_bn1b = BatchNormalization()

        # Merge kedua branch
        self.edge_merge = Conv2D(
            self.filters // 2, 1, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.edge_merge_bn = BatchNormalization()

        # Final edge feature projection → filters
        self.edge_conv2 = Conv2D(
            self.filters, 3, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.edge_bn2 = BatchNormalization()

        # Residual projection untuk edge path (filters//2 → filters)
        self.edge_residual_proj = Conv2D(
            self.filters, 1, padding='same',
            kernel_initializer='he_normal',
            kernel_regularizer=reg
        )
        self.edge_residual_proj_bn = BatchNormalization()

        # =========================================================
        # 3. ADAPTIVE FUSION GATE
        #    Spatial gate + Channel gate digabung
        # =========================================================
        # Spatial gate: menentukan DIMANA edge enhancement diterapkan
        self.fusion_spatial_conv1 = Conv2D(
            self.filters // 4, 3, padding='same',
            activation='relu',
            kernel_regularizer=reg
        )
        self.fusion_spatial_conv2 = Conv2D(
            1, 1, padding='same',
            activation='sigmoid',
            kernel_regularizer=reg
        )

        # Channel gate: menentukan CHANNEL MANA yang diperkuat
        self.fusion_gap = GlobalAveragePooling2D()
        self.fusion_gmp = GlobalMaxPooling2D()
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

        # =========================================================
        # 4. EDGE CONFIDENCE MAP
        #    Prediksi seberapa yakin model ini adalah edge region
        # =========================================================
        self.confidence_conv = Conv2D(
            self.filters // 4, 3, padding='same',
            activation='relu',
            kernel_regularizer=reg
        )
        self.confidence_out = Conv2D(
            1, 1, padding='same',
            activation='sigmoid',
            kernel_regularizer=reg
        )

        # =========================================================
        # 5. RESIDUAL PROJECTION untuk main path
        #    Jika channel input != filters
        # =========================================================
        if in_channels != self.filters:
            self.residual_proj = Conv2D(
                self.filters, 1, padding='same',
                kernel_regularizer=reg
            )
            self.residual_proj_bn = BatchNormalization()
        else:
            self.residual_proj = None
            self.residual_proj_bn = None

        # Output normalization
        self.output_bn = BatchNormalization()

        super(ImprovedEdgeAwareEnhancement, self).build(input_shape)
        
    def _detect_edges(self, x):
        """
        Edge detection yang dtype-safe untuk mixed precision.
        Selalu komputasi dalam float32, return ke dtype input.
        """
        # Cast ke float32 untuk edge detection — wajib untuk stability
        x_f32 = tf.cast(x, tf.float32)

        if self.learnable_edges:
            # Cast weight ke float32 (weight sudah disimpan float32)
            kx = tf.cast(self.edge_kernel_x, tf.float32)
            ky = tf.cast(self.edge_kernel_y, tf.float32)

            edges_x = tf.nn.conv2d(
                x_f32, kx, strides=[1, 1, 1, 1], padding='SAME'
            )
            edges_y = tf.nn.conv2d(
                x_f32, ky, strides=[1, 1, 1, 1], padding='SAME'
            )
        else:
            # Fixed Sobel: proses per-channel (depthwise)
            num_channels = tf.shape(x_f32)[-1]
            channels = tf.unstack(x_f32, axis=-1)

            edge_list = []
            for ch in channels:
                ch_expanded = tf.expand_dims(ch, axis=-1)  # [B,H,W,1]
                ex = tf.nn.conv2d(
                    ch_expanded, self.sobel_x,
                    strides=[1, 1, 1, 1], padding='SAME'
                )
                ey = tf.nn.conv2d(
                    ch_expanded, self.sobel_y,
                    strides=[1, 1, 1, 1], padding='SAME'
                )
                edge_list.append(tf.sqrt(ex**2 + ey**2 + 1e-6))

            edges_x = tf.concat(edge_list, axis=-1)
            edges_y = tf.zeros_like(edges_x)  # sudah tergabung di atas

        # Magnitude
        if self.learnable_edges:
            edges = tf.sqrt(edges_x**2 + edges_y**2 + 1e-6)
        else:
            edges = edges_x  # sudah magnitude dari loop

        # Normalize edge map ke [0,1] untuk stabilitas training
        edges_min = tf.reduce_min(edges, axis=[1, 2, 3], keepdims=True)
        edges_max = tf.reduce_max(edges, axis=[1, 2, 3], keepdims=True)
        edges = (edges - edges_min) / (edges_max - edges_min + 1e-8)

        # Kembalikan ke dtype asli (float16 jika mixed precision)
        return tf.cast(edges, x.dtype)

    def call(self, x, training=None):
        # =========================================================
        # Step 1: Edge Detection (dtype-safe)
        # =========================================================
        edges = self._detect_edges(x)

        # =========================================================
        # Step 2: Multi-Scale Edge Feature Extraction
        # =========================================================
        # Branch fine
        branch_fine = self.edge_conv1a(edges)
        branch_fine = self.edge_bn1a(branch_fine, training=training)
        branch_fine = Activation('relu')(branch_fine)

        # Branch coarse
        branch_coarse = self.edge_conv1b(edges)
        branch_coarse = self.edge_bn1b(branch_coarse, training=training)
        branch_coarse = Activation('relu')(branch_coarse)

        # Merge (Concatenate → 1×1 conv)
        merged = Concatenate()([branch_fine, branch_coarse])
        merged = self.edge_merge(merged)
        merged = self.edge_merge_bn(merged, training=training)
        merged = Activation('relu')(merged)

        # Save untuk residual
        edge_residual = self.edge_residual_proj(merged)
        edge_residual = self.edge_residual_proj_bn(
            edge_residual, training=training
        )

        # Project ke filters
        edge_features = self.edge_conv2(merged)
        edge_features = self.edge_bn2(edge_features, training=training)

        # Residual pada edge path
        edge_features = Add()([edge_features, edge_residual])
        edge_features = Activation('relu')(edge_features)

        # =========================================================
        # Step 3: Edge Confidence Map
        #         Seberapa yakin ini adalah region tepi?
        # =========================================================
        confidence = self.confidence_conv(edge_features)
        confidence = self.confidence_out(confidence)
        # confidence: [B, H, W, 1], nilai tinggi = edge region

        # =========================================================
        # Step 4: Adaptive Fusion Gate
        # =========================================================
        # Spatial gate
        spatial_gate = self.fusion_spatial_conv1(x)
        spatial_gate = self.fusion_spatial_conv2(spatial_gate)
        # [B, H, W, 1]

        # Channel gate (avg + max pool)
        ch_avg = self.fusion_gap(x)
        ch_max = self.fusion_gmp(x)
        ch_combined = Add()([ch_avg, ch_max])
        ch_gate = self.fusion_fc1(ch_combined)
        ch_gate = self.fusion_fc2(ch_gate)
        ch_gate = Reshape((1, 1, self.filters))(ch_gate)
        # [B, 1, 1, filters]

        # Combined gate: spatial × channel × confidence
        fusion_weight = spatial_gate * ch_gate * confidence
        fusion_weight = tf.clip_by_value(fusion_weight, 0.0, 1.0)

        # =========================================================
        # Step 5: Apply Enhancement + Main Residual
        # =========================================================
        # Project main path jika perlu
        if self.residual_proj is not None:
            x_proj = self.residual_proj(x)
            x_proj = self.residual_proj_bn(x_proj, training=training)
        else:
            x_proj = x

        # Weighted edge enhancement
        enhanced = x_proj + edge_features * fusion_weight

        # Final normalization
        enhanced = self.output_bn(enhanced, training=training)
        enhanced = Activation('relu')(enhanced)

        return enhanced
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'learnable_edges': self.learnable_edges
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
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)
        in_ch = input_shape[-1]

        self.refine_conv1 = SeparableConv2D(
            self.filters, 3, padding='same',
            depthwise_regularizer=reg, pointwise_regularizer=reg
        )
        self.refine_bn1 = BatchNormalization()
        self.refine_conv2 = SeparableConv2D(
            self.filters, 3, padding='same',
            depthwise_regularizer=reg, pointwise_regularizer=reg
        )
        self.mc_dropout = SpatialDropout2D(0.05)

        # Terima in_ch+1 channel (x + variance map)
        self.uncertainty_conv = Conv2D(
            1, 1, padding='same',
            activation='sigmoid',
            kernel_regularizer=reg
        )
        # Adapter: in_ch+1 → 1 untuk uncertainty
        self.var_adapter = Conv2D(
            1, 1, padding='same',
            activation='sigmoid',
            kernel_regularizer=reg
        )
        super().build(input_shape)

    def call(self, x, training=None):
        x_f32 = tf.cast(x, tf.float32)
        x_var = tf.math.reduce_variance(x_f32, axis=-1, keepdims=True)
        x_var = tf.clip_by_value(x_var, 0.0, 1e4)
        x_var = tf.cast(x_var, x.dtype)

        uncertainty_input = tf.concat([x, x_var], axis=-1)
        uncertainty_map = self.var_adapter(uncertainty_input)
        uncertainty_map = tf.clip_by_value(uncertainty_map, 0.0, 1.0)

        refined = self.refine_conv1(x)
        refined = self.refine_bn1(refined, training=training)
        refined = Activation('relu')(refined)
        
        # ← GANTI training=True menjadi training=training
        refined = self.mc_dropout(refined, training=training)
        refined = self.refine_conv2(refined)

        out = x * (1.0 - uncertainty_map) + refined * uncertainty_map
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
        self.branch3x3 = Conv2D(filters, 3, padding='same', dilation_rate=1, kernel_regularizer=reg)
        self.branch5x5 = Conv2D(filters, 3, padding='same', dilation_rate=2, kernel_regularizer=reg)
        self.branch7x7 = Conv2D(filters, 3, padding='same', dilation_rate=3, kernel_regularizer=reg)
        self.branch9x9 = Conv2D(filters, 3, padding='same', dilation_rate=4, kernel_regularizer=reg)
        
        # Channel attention for fusion
        self.fusion_gap = GlobalAveragePooling2D()
        self.fusion_fc1 = Dense(max(8, filters // 8), activation='relu', kernel_regularizer=reg)
        self.fusion_fc2 = Dense(4, activation='softmax', kernel_regularizer=reg)
        
        # Output projection
        self.project = Conv2D(filters, 1, padding='same', kernel_regularizer=reg)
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


class CoordConv2D(Layer):
    def __init__(self, filters, kernel_size=3, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size

    def build(self, input_shape):
        reg = l1_l2(1e-7, 1e-6)
        # +2 channel untuk koordinat x dan y
        self.conv = Conv2D(self.filters, self.kernel_size,
                            padding='same', kernel_regularizer=reg)
        self.bn   = BatchNormalization()
        super().build(input_shape)

    def call(self, x, training=None):
        shape = tf.shape(x)
        B, H, W = shape[0], shape[1], shape[2]

        # Grid koordinat [0,1] — dtype sama dengan input
        yy = tf.cast(tf.linspace(0.0, 1.0, H), x.dtype)
        xx = tf.cast(tf.linspace(0.0, 1.0, W), x.dtype)
        xx_grid, yy_grid = tf.meshgrid(xx, yy)  # [H, W]

        xx_grid = tf.tile(xx_grid[tf.newaxis, :, :, tf.newaxis],
                          [B, 1, 1, 1])  # [B, H, W, 1]
        yy_grid = tf.tile(yy_grid[tf.newaxis, :, :, tf.newaxis],
                          [B, 1, 1, 1])

        x_coord = tf.concat([x, xx_grid, yy_grid], axis=-1)
        out = self.conv(x_coord)
        out = self.bn(out, training=training)
        return Activation('relu')(out)

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters, 'kernel_size': self.kernel_size})
        return config


class FeatureMixup(Layer):
    """Mixup antar-sample di feature space, hanya aktif saat training."""
    def __init__(self, alpha=0.2, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha

    def call(self, x, training=None):
        if not training:
            return x
        
        batch_size = tf.shape(x)[0]
        
        # Sample lambda dari Beta distribution
        lam = tf.cast(
            tf.random.uniform([], self.alpha, 1.0 - self.alpha),
            x.dtype
        )
        
        # Shuffle batch
        indices = tf.random.shuffle(tf.range(batch_size))
        x_shuffled = tf.gather(x, indices)
        
        # Mixup
        return lam * x + (1.0 - lam) * x_shuffled

    def get_config(self):
        config = super().get_config()
        config.update({'alpha': self.alpha})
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

    def project_bottleneck(self, b, target_filters, target_size):
        """Upsample + project bottleneck ke spatial size tertentu."""
        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)
        b_proj = UpSampling2D(size=target_size, interpolation='bilinear')(b)
        b_proj = Conv2D(target_filters // 2, 1, padding='same',
                        kernel_regularizer=reg)(b_proj)
        b_proj = BatchNormalization()(b_proj)
        return Activation('relu')(b_proj)

    def separable_residual_block(self, x, filters, dropout=True, dilation=1):
        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)
        shortcut = x
        expand = filters * 2

        # Expand
        x = Conv2D(expand, 1, padding='same', kernel_regularizer=reg)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        # Depthwise dengan dilation opsional
        x = SeparableConv2D(
            expand, 3, dilation_rate=dilation,
            padding='same',
            depthwise_regularizer=reg,
            pointwise_regularizer=reg
        )(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        if dropout:
            x = SpatialDropout2D(0.03)(x)

        # Project back
        x = Conv2D(filters, 1, padding='same', kernel_regularizer=reg)(x)
        x = BatchNormalization()(x)

        # Residual
        if shortcut.shape[-1] != filters:
            shortcut = Conv2D(filters, 1, padding='same',
                            kernel_regularizer=reg)(shortcut)
            shortcut = BatchNormalization()(shortcut)

        return Add()([x, shortcut])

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
        if depth >= 2:
            x = self.separable_residual_block(x, filters,
                                            dropout=True,
                                            dilation=min(depth-1, 2))
        else:
            x = self.residual_block(x, filters, dropout=True)

        # Early encoder: channel attention ringan
        if depth == 0:
            x = CoordConv2D(filters)(x)
        elif depth == 1:
            x = ImprovedDualAttentionBlock(filters, use_spatial=False)(x)
        else:
            x = ImprovedDualAttentionBlockV2(filters, use_spatial=True)(x)
        # Cascaded attention hanya di low-resolution
        if depth >= 3:
            x = ImprovedCascadedAttentionBlock(
                filters,
                dropout_rate=min(self.dropout_rate, 0.15)
            )(x)

        if depth >= 3:
            survival_prob = max(0.7, 0.95 - 0.05 * depth)
            x = StochasticDepthBlock(survival_prob=survival_prob)(x)

        return x

    # =========================
    # TAHAP 2: ASPP + Self-Attention
    # =========================

    
    
    def bottleneck_block(self, x, filters):
        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)

        b1 = Conv2D(filters, 1, padding='same', kernel_regularizer=reg)(x)
        b1 = BatchNormalization()(b1)
        b1 = Activation('relu')(b1)

        b2 = SeparableConv2D(filters, 3, dilation_rate=2, padding='same',
                            depthwise_regularizer=reg, pointwise_regularizer=reg)(x)
        b2 = BatchNormalization()(b2)
        b2 = Activation('relu')(b2)
        b2 = Add()([b2, b1])

        b3 = SeparableConv2D(filters, 3, dilation_rate=4, padding='same',
                            depthwise_regularizer=reg, pointwise_regularizer=reg)(b2)
        b3 = BatchNormalization()(b3)
        b3 = Activation('relu')(b3)
        b3 = Add()([b3, b2, b1])

        out = Concatenate()([b1, b2, b3])
        out = Conv2D(filters, 1, padding='same', kernel_regularizer=reg)(out)
        out = BatchNormalization()(out)
        out = Activation('relu')(out)

        # ← GANTI ImprovedGlobalFilterLayer dengan GlobalFilterLayer
        out = GlobalFilterLayer(filters)(out)

        # out = FeatureMixup(alpha=0.2)(out)

        out = LinearSelfAttentionLayer(filters, num_heads=4)(out)
        out = Dropout(0.08)(out)

        out = AdaptiveMultiScaleFusion(filters, num_scales=3)(out)
        return out



    # =========================
    # TAHAP 3: Boundary Refinement di decoder
    # =========================
    def decoder_block(self, x, skip, filters, depth=0):
        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)

        if depth == 0:
            x = Conv2DTranspose(filters, 4, strides=2, padding='same')(x)
        else:
            x = UpSampling2D(size=(2,2), interpolation='bilinear')(x)
            x = Conv2D(filters, 3, padding='same')(x)

        x = Conv2D(filters, 3, padding='same', kernel_regularizer=reg)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        attended_skip = ImprovedLightAttentionGate(
            filters, dropout_rate=0.05)([skip, x])

        x = Concatenate()([x, attended_skip])
        x = self.residual_block(x, filters, dropout=True)

        # ← EdgeAware hanya di depth 0 saja (output akhir), bukan depth 2
        if depth == 0:
            x = ImprovedEdgeAwareEnhancement(filters)(x)

        # ← Attention hanya di depth >= 2 (resolusi rendah)
        if depth >= 2:
            x = ImprovedDualAttentionBlock(
                filters,
                use_spatial=True,
                dropout_rate=0.1
            )(x)

        if depth == 0:
            x = BoundaryRefinementBlock(filters, dropout_rate=0.05)(x)
            x = UncertaintyAwareRefinement(filters)(x)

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
    
        x = CoordConv2D(self.base_filters)(inputs)

        # ← Tambah level pre-encoder (tidak di-pool dulu)
        e0 = self.encoder_block(x, self.base_filters, depth=0)
        
        # Encoder — sekarang 5× downsampling
        e1 = self.encoder_block(e0, self.base_filters, depth=0)
        p1 = MaxPooling2D(pool_size=(2, 2))(e1)    # 64→32

        e2 = self.encoder_block(p1, self.base_filters * 2, depth=1)
        p2 = MaxPooling2D(pool_size=(2, 2))(e2)    # 32→16

        e3 = self.encoder_block(p2, self.base_filters * 4, depth=2)
        p3 = MaxPooling2D(pool_size=(2, 2))(e3)    # 16→8

        e4 = self.encoder_block(p3, self.base_filters * 8, depth=3)
        p4 = MaxPooling2D(pool_size=(2, 2))(e4)    # 8→4

        # Bottleneck tetap di 4×4
        b = self.encoder_block(p4, self.base_filters * 16, depth=4)
        b = self.bottleneck_block(b, self.base_filters * 16)
        # # Decoder
        # d4 = self.decoder_block(b, e4, self.base_filters * 8, depth=3)
        # d3 = self.decoder_block(d4, e3, self.base_filters * 4, depth=2)
        # d2 = self.decoder_block(d3, e2, self.base_filters * 2, depth=1)
        # d1 = self.decoder_block(d2, e1, self.base_filters, depth=0)

        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)

        
        # Injeksi informasi global ke tiap decoder skip
        b_to_d4 = self.project_bottleneck(b, self.base_filters * 8,  (2, 2))
        b_to_d3 = self.project_bottleneck(b, self.base_filters * 4,  (4, 4))
        b_to_d2 = self.project_bottleneck(b, self.base_filters * 2,  (8, 8))
        b_to_d1 = self.project_bottleneck(b, self.base_filters, (16, 16))

        # Gabungkan dengan encoder skip sebelum masuk decoder
        e4_aug = Concatenate()([e4, b_to_d4])
        e4_aug = Conv2D(self.base_filters * 8, 1, padding='same',
                        kernel_regularizer=reg)(e4_aug)

        e3_aug = Concatenate()([e3, b_to_d3])
        e3_aug = Conv2D(self.base_filters * 4, 1, padding='same',
                        kernel_regularizer=reg)(e3_aug)

        e2_aug = Concatenate()([e2, b_to_d2])
        e2_aug = Conv2D(self.base_filters * 2, 1, padding='same',
                        kernel_regularizer=reg)(e2_aug)

        e1_aug = Concatenate()([e1, b_to_d1])
        e1_aug = Conv2D(self.base_filters, 1, padding='same',
                        kernel_regularizer=reg)(e1_aug)

        d4 = self.decoder_block(b,   e4_aug, self.base_filters * 8,  depth=3)
        d3 = self.decoder_block(d4,  e3_aug, self.base_filters * 4,  depth=2)
        d2 = self.decoder_block(d3,  e2_aug, self.base_filters * 2,  depth=1)
        d1 = self.decoder_block(d2,  e1_aug, self.base_filters,       depth=0)  # ← pakai e1_aug

        d1 = PyramidAttentionFusion(self.base_filters)(d1)
        # d1 = BoundaryRefinementBlock(self.base_filters, dropout_rate=0.02)(d1)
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
            dropout_rate=0.12,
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

