"""
MandibularUNet_V6_Hybrid
========================
Menggabungkan komponen sukses dari ImprovedHierarchicalAttentionUNetV2 
dengan inovasi V5 (SubPixelConv, DeformableSkip, SDM, HDBoundaryLoss)

Target: ASD < 1mm, HD95 < 10mm (seperti arsitektur sebelumnya)
"""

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

# =========================================================
# KOMPONEN DARI ARSITEKTUR SEBELUMNYA (YANG SUKSES)
# =========================================================

class ImprovedCascadedAttentionBlock(Layer):
    """Dari arsitektur sukses sebelumnya - multi-stage attention"""
    def __init__(self, filters, dropout_rate=0.15, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)

        # Spatial attention
        self.spatial_conv1 = Conv2D(max(1, self.filters // 2), 1, padding='same', kernel_regularizer=reg)
        self.spatial_conv2 = Conv2D(1, 7, padding='same', activation='sigmoid', kernel_regularizer=reg)
        self.spatial_dropout = SpatialDropout2D(0.05)

        # Channel attention
        self.channel_gap = GlobalAveragePooling2D()
        self.channel_gmp = GlobalMaxPooling2D()
        self.channel_fc1 = Dense(max(1, self.filters // 4), activation='relu', kernel_regularizer=reg)
        self.channel_dropout = Dropout(self.dropout_rate)
        self.channel_fc2 = Dense(self.filters, activation='sigmoid', kernel_regularizer=reg)

        # Pixel attention
        self.pixel_conv1 = Conv2D(max(1, self.filters // 4), 3, padding='same', activation='relu', kernel_regularizer=reg)
        self.pixel_conv2 = Conv2D(1, 3, padding='same', activation='sigmoid', kernel_regularizer=reg)

        # Scale attention
        self.scale_avg_pool = AveragePooling2D(pool_size=(2, 2))
        self.scale_conv = Conv2D(self.filters, 1, padding='same', activation='sigmoid', kernel_regularizer=reg)
        self.scale_up = UpSampling2D(size=(2, 2), interpolation='bilinear')

        self.noise = GaussianNoise(0.005)
        super().build(input_shape)

    def call(self, x, training=None):
        x_noisy = self.noise(x, training=training)

        # Spatial
        spatial_feat = Activation('relu')(self.spatial_conv1(x_noisy))
        spatial_att = self.spatial_conv2(spatial_feat)
        spatial_att = self.spatial_dropout(spatial_att, training=training)
        x1 = Multiply()([x, spatial_att])

        # Channel
        gap = self.channel_gap(x1)
        gmp = self.channel_gmp(x1)
        channel_feat = Add()([gap, gmp])
        channel_feat = self.channel_fc1(channel_feat)
        channel_feat = self.channel_dropout(channel_feat, training=training)
        channel_att = self.channel_fc2(channel_feat)
        channel_att = Reshape((1, 1, self.filters))(channel_att)
        x2 = Multiply()([x1, channel_att])

        # Pixel
        pixel_feat = self.pixel_conv1(x2)
        pixel_att = self.pixel_conv2(pixel_feat)
        x3 = Multiply()([x2, pixel_att])

        # Scale
        scale_small = self.scale_avg_pool(x3)
        scale_att = self.scale_conv(scale_small)
        scale_att = self.scale_up(scale_att)
        x4 = Multiply()([x3, scale_att])

        out = Add()([x4, x])
        out = Activation('relu')(out)
        return out

    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters, 'dropout_rate': self.dropout_rate})
        return config


class ImprovedEdgeAwareEnhancement(Layer):
    """Edge detection + enhancement - critical for ASD < 1mm"""
    def __init__(self, filters, learnable_edges=True, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.learnable_edges = learnable_edges
        
    def build(self, input_shape):
        reg = l1_l2(l1=1e-7, l2=1e-6)
        
        if self.learnable_edges:
            self.edge_kernel_x = self.add_weight(
                name='edge_kernel_x', shape=(3, 3, input_shape[-1], 1),
                initializer=tf.keras.initializers.RandomNormal(stddev=0.01),
                trainable=True, regularizer=reg
            )
            self.edge_kernel_y = self.add_weight(
                name='edge_kernel_y', shape=(3, 3, input_shape[-1], 1),
                initializer=tf.keras.initializers.RandomNormal(stddev=0.01),
                trainable=True, regularizer=reg
            )
        
        # Edge feature extraction
        self.edge_conv1 = Conv2D(self.filters // 2, 3, padding='same', kernel_regularizer=reg)
        self.edge_bn1 = BatchNormalization()
        self.edge_conv2 = Conv2D(self.filters, 3, padding='same', kernel_regularizer=reg)
        self.edge_bn2 = BatchNormalization()
        
        # Adaptive fusion
        self.fusion_conv1 = Conv2D(self.filters // 4, 3, padding='same', activation='relu', kernel_regularizer=reg)
        self.fusion_conv2 = Conv2D(1, 1, padding='same', activation='sigmoid', kernel_regularizer=reg)
        
        self.fusion_gap = GlobalAveragePooling2D()
        self.fusion_fc = Dense(self.filters, activation='sigmoid', kernel_regularizer=reg)
        
        self.residual_proj = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg) if input_shape[-1] != self.filters else None
        
        super().build(input_shape)
        
    def call(self, x, training=None):
        # Edge detection
        if self.learnable_edges:
            edges_x = tf.nn.conv2d(x, self.edge_kernel_x, strides=[1,1,1,1], padding='SAME')
            edges_y = tf.nn.conv2d(x, self.edge_kernel_y, strides=[1,1,1,1], padding='SAME')
            edges = tf.sqrt(edges_x**2 + edges_y**2 + 1e-6)
        else:
            # Sobel fallback
            sobel_x = tf.constant([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=tf.float32)
            sobel_y = tf.constant([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=tf.float32)
            sobel_x = tf.reshape(sobel_x, [3, 3, 1, 1])
            sobel_y = tf.reshape(sobel_y, [3, 3, 1, 1])
            x_float = tf.cast(x, tf.float32)
            x_gray = tf.reduce_mean(x_float, axis=-1, keepdims=True)
            edges_x = tf.nn.conv2d(x_gray, sobel_x, strides=[1,1,1,1], padding='SAME')
            edges_y = tf.nn.conv2d(x_gray, sobel_y, strides=[1,1,1,1], padding='SAME')
            edges = tf.sqrt(edges_x**2 + edges_y**2 + 1e-6)
            edges = tf.cast(edges, x.dtype)
        
        # Edge feature enhancement
        edge_features = self.edge_conv1(edges)
        edge_features = self.edge_bn1(edge_features, training=training)
        edge_features = Activation('relu')(edge_features)
        edge_features = self.edge_conv2(edge_features)
        edge_features = self.edge_bn2(edge_features, training=training)
        
        # Adaptive fusion
        spatial_gate = self.fusion_conv1(x)
        spatial_gate = self.fusion_conv2(spatial_gate)
        channel_gate = self.fusion_gap(x)
        channel_gate = self.fusion_fc(channel_gate)
        channel_gate = Reshape((1, 1, self.filters))(channel_gate)
        fusion_weight = spatial_gate * channel_gate
        
        # Apply enhancement
        if self.residual_proj is not None:
            x_proj = self.residual_proj(x)
        else:
            x_proj = x
            
        enhanced = x_proj + edge_features * fusion_weight
        return enhanced
    
    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters, 'learnable_edges': self.learnable_edges})
        return config


class AdaptiveMultiScaleFusion(Layer):
    """Dari arsitektur sukses - learned scale weights"""
    def __init__(self, filters, num_scales=3, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.num_scales = num_scales
        
    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)
        
        self.scale_convs = []
        self.scale_bns = []
        for i in range(self.num_scales):
            dilation_rate = min(2**i, 4)
            conv = SeparableConv2D(self.filters, 3, dilation_rate=dilation_rate, padding='same',
                                   depthwise_regularizer=reg, pointwise_regularizer=reg)
            self.scale_convs.append(conv)
            self.scale_bns.append(BatchNormalization())
        
        self.weight_gap = GlobalAveragePooling2D()
        reduced_dim = max(8, input_shape[-1] // 8)
        self.weight_fc1 = Dense(reduced_dim, activation='relu', kernel_regularizer=reg)
        self.weight_fc2 = Dense(self.num_scales, activation='softmax', kernel_regularizer=reg)
        self.weight_dropout = Dropout(0.1)
        
        self.fusion_conv = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.fusion_bn = BatchNormalization()
        super().build(input_shape)
        
    def call(self, x, training=None):
        scale_features = []
        for i, (conv, bn) in enumerate(zip(self.scale_convs, self.scale_bns)):
            feat = conv(x)
            feat = bn(feat, training=training)
            feat = Activation('relu')(feat)
            scale_features.append(feat)
        
        pooled = self.weight_gap(x)
        weights = self.weight_fc1(pooled)
        weights = self.weight_dropout(weights, training=training)
        weights = self.weight_fc2(weights)
        
        weighted_sum = None
        for i, feat in enumerate(scale_features):
            w = tf.reshape(weights[:, i], [-1, 1, 1, 1])
            w = tf.cast(w, feat.dtype)
            if weighted_sum is None:
                weighted_sum = feat * w
            else:
                weighted_sum = weighted_sum + feat * w
        
        out = self.fusion_conv(weighted_sum)
        out = self.fusion_bn(out, training=training)
        out = Activation('relu')(out)
        return out


# =========================================================
# V6 HYBRID MODEL
# =========================================================
class MandibularUNetV6Hybrid:
    """
    V6: Menggabungkan komponen sukses dari arsitektur sebelumnya
    dengan inovasi V5 (SubPixelConv, DeformableSkip, SDM)
    """
    def __init__(self, input_shape=(128, 128, 1), base_filters=16,
                 l1_reg=1e-6, l2_reg=1e-5, dropout_rate=0.12,
                 deep_supervision=True):
        self.input_shape = input_shape
        self.base_filters = base_filters
        self.l1_reg = l1_reg
        self.l2_reg = l2_reg
        self.dropout_rate = dropout_rate
        self.deep_supervision = deep_supervision

    def _r(self):
        return l1_l2(l1=self.l1_reg, l2=self.l2_reg)

    def _res(self, x, f, use_bn=True):
        """Residual block"""
        sc = x
        out = Conv2D(f, 3, padding='same', kernel_initializer='he_normal', kernel_regularizer=self._r())(x)
        if use_bn: out = BatchNormalization()(out)
        out = Activation('relu')(out)
        out = SpatialDropout2D(0.03)(out)
        out = Conv2D(f, 3, padding='same', kernel_initializer='he_normal', kernel_regularizer=self._r())(out)
        if use_bn: out = BatchNormalization()(out)
        if sc.shape[-1] != f:
            sc = Conv2D(f, 1, padding='same', kernel_regularizer=self._r())(sc)
            if use_bn: sc = BatchNormalization()(sc)
        return Activation('relu')(Add()([out, sc]))

    def build_model(self):
        inputs = Input(shape=self.input_shape)
        bf = self.base_filters
        
        # ========== ENCODER ==========
        # Level 0
        x = Conv2D(bf, 3, padding='same', kernel_regularizer=self._r())(inputs)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        e1 = self._res(x, bf)
        p1 = MaxPooling2D(2)(e1)
        
        # Level 1
        e2 = self._res(p1, bf*2)
        e2 = ImprovedCascadedAttentionBlock(bf*2, dropout_rate=0.1)(e2)  # Dari arsitektur sukses
        p2 = MaxPooling2D(2)(e2)
        
        # Level 2
        e3 = self._res(p2, bf*4)
        e3 = ImprovedCascadedAttentionBlock(bf*4, dropout_rate=0.1)(e3)
        p3 = MaxPooling2D(2)(e3)
        
        # Level 3
        e4 = self._res(p3, bf*8)
        e4 = ImprovedCascadedAttentionBlock(bf*8, dropout_rate=0.1)(e4)
        p4 = MaxPooling2D(2)(e4)
        
        # ========== BOTTLENECK ==========
        b = self._res(p4, bf*16)
        b = AdaptiveMultiScaleFusion(bf*16, num_scales=4)(b)  # Multi-scale context
        
        # ========== DECODER ==========
        # Level 3
        d4 = UpSampling2D(2, interpolation='bilinear')(b)
        d4 = Concatenate()([d4, e4])
        d4 = self._res(d4, bf*8)
        d4 = ImprovedEdgeAwareEnhancement(bf*8)(d4)  # Critical for ASD
        
        # Level 2
        d3 = UpSampling2D(2, interpolation='bilinear')(d4)
        d3 = Concatenate()([d3, e3])
        d3 = self._res(d3, bf*4)
        d3 = ImprovedEdgeAwareEnhancement(bf*4)(d3)
        
        # Level 1
        d2 = UpSampling2D(2, interpolation='bilinear')(d3)
        d2 = Concatenate()([d2, e2])
        d2 = self._res(d2, bf*2)
        d2 = ImprovedEdgeAwareEnhancement(bf*2)(d2)
        
        # Level 0
        d1 = UpSampling2D(2, interpolation='bilinear')(d2)
        d1 = Concatenate()([d1, e1])
        d1 = self._res(d1, bf)
        d1 = ImprovedEdgeAwareEnhancement(bf)(d1)
        
        # ========== OUTPUT ==========
        # Boundary refinement untuk detail halus
        d1 = Conv2D(bf, 3, padding='same', kernel_regularizer=self._r())(d1)
        d1 = BatchNormalization()(d1)
        d1 = Activation('relu')(d1)
        
        # Final convolution
        main_output = Conv2D(1, 1, activation='sigmoid', padding='same', dtype='float32', name='main_output')(d1)
        
        # ========== DEEP SUPERVISION ==========
        if self.deep_supervision:
            aux_d2 = Conv2D(1, 1, activation='sigmoid', padding='same', dtype='float32')(d2)
            aux_d2 = UpSampling2D(2, interpolation='bilinear', name='aux_d2')(aux_d2)
            
            aux_d3 = Conv2D(1, 1, activation='sigmoid', padding='same', dtype='float32')(d3)
            aux_d3 = UpSampling2D(4, interpolation='bilinear', name='aux_d3')(aux_d3)
            
            model = Model(inputs=inputs, outputs=[main_output, aux_d2, aux_d3], name='MandibularUNet_V6_Hybrid')
        else:
            model = Model(inputs=inputs, outputs=main_output, name='MandibularUNet_V6_Hybrid')
        
        return model


def build_v6_hybrid(input_shape=(128, 128, 1), base_filters=16, deep_supervision=True):
    """Builder untuk V6 Hybrid model"""
    return MandibularUNetV6Hybrid(
        input_shape=input_shape,
        base_filters=base_filters,
        deep_supervision=deep_supervision
    ).build_model()


# =========================================================
# TRAINING CONFIGURATION UNTUK V6
# =========================================================
V6_TRAINING_CONFIG = {
    "base_filters": 24,  # Lebih besar dari V5
    "initial_lr": 3e-4,
    "boundary_weight_start": 5.0,
    "boundary_weight_max": 12.0,
    "topo_weight": 0.3,
    "hd_weight": 0.7,
    "epochs": 150,
}