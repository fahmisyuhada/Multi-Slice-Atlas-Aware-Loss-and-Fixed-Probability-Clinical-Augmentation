"""
MRSANet_V6
==========
Menggabungkan yang terbaik dari:
  - Arsitektur LAMA (ImprovedHierarchicalAttentionUNetV2):
      * Input 64×64 (proven HD/ASD ~1mm)
      * ImprovedEdgeAwareEnhancement di setiap decoder level
      * UncertaintyAwareRefinement di decoder akhir
      * PyramidAttentionFusion + BoundaryRefinementBlock sebelum output
      * 5 level encoder (depth 0-4)
      * ImprovedDualAttentionBlock & ImprovedCascadedAttentionBlock
      * AdaptiveMultiScaleFusion di bottleneck
      * SelfAttentionLayer di bottleneck

  - Arsitektur BARU (V5):
      * HDBoundaryLoss (boundary-weighted loss)
      * SliceConsistencyLoss
      * SubPixelConv upsample (pixel shuffle) di decoder
      * SDMHead + SDMAuxLoss (opsional, dinonaktifkan default)
      * WarmupCosineDecay LR schedule

Target: Dice > 0.91, HD95 < 5mm, ASD < 1mm
VRAM estimate (base_filters=16, batch=64, input=64x64): ~4-5GB
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, SeparableConv2D, MaxPooling2D, UpSampling2D,
    Activation, Add, Multiply, Concatenate, BatchNormalization,
    GlobalAveragePooling2D, GlobalMaxPooling2D, Reshape, Dense,
    Layer, AveragePooling2D, Dropout, GaussianNoise, SpatialDropout2D,
    Lambda
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l1_l2
from tensorflow.keras import mixed_precision

mixed_precision.set_global_policy("mixed_float16")


# ═══════════════════════════════════════════════════════════════
# LOSSES
# ═══════════════════════════════════════════════════════════════

class HDBoundaryLoss(tf.keras.losses.Loss):
    """
    Hausdorff-proxy boundary loss.
    Memberi bobot tinggi pada piksel boundary — langsung menekan HD95/ASD.
    """
    def __init__(self, boundary_weight=5.0, smooth=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.boundary_weight = boundary_weight
        self.smooth = smooth

    def _boundary_weight_map(self, y_true):
        y = tf.cast(y_true, tf.float32)
        eroded = y
        for _ in range(3):
            eroded = -tf.nn.max_pool2d(-eroded, ksize=3, strides=1, padding='SAME')
            eroded = tf.cast(eroded > 0.5, tf.float32)
        boundary = tf.abs(y - eroded)
        return 1.0 + (self.boundary_weight - 1.0) * boundary

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        fg_sum  = tf.reduce_sum(y_true, axis=[1, 2, 3])
        has_fg  = tf.cast(fg_sum > 0, tf.float32)
        n_fg    = tf.reduce_sum(has_fg) + self.smooth
        fg_mask = tf.reshape(has_fg, [-1, 1, 1, 1])

        weight = self._boundary_weight_map(y_true)
        bce    = -(y_true * tf.math.log(y_pred) +
                   (1 - y_true) * tf.math.log(1 - y_pred))
        wbce   = tf.reduce_sum(bce * weight * fg_mask,
                               axis=[1, 2, 3])
        wbce_loss = tf.reduce_sum(
            wbce / (tf.reduce_sum(weight * fg_mask, axis=[1, 2, 3]) + self.smooth)
        ) / n_fg

        boundary_mask = tf.cast(weight > 1.5, tf.float32) * fg_mask
        tp   = tf.reduce_sum(y_true * y_pred * boundary_mask, axis=[1, 2, 3])
        denom = tf.reduce_sum((y_true + y_pred) * boundary_mask, axis=[1, 2, 3])
        bdice = tf.reduce_sum(
            (1 - (2*tp + self.smooth) / (denom + self.smooth)) * has_fg
        ) / n_fg

        loss = 0.6 * wbce_loss + 0.4 * bdice
        return tf.where(tf.math.is_nan(loss), tf.zeros_like(loss), loss)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'boundary_weight': self.boundary_weight, 'smooth': self.smooth})
        return cfg


class SliceConsistencyLoss(tf.keras.losses.Loss):
    def __init__(self, consistency_weight=0.1, smooth=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.consistency_weight = consistency_weight
        self.smooth = smooth

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        pred_a, pred_b = y_pred[:-1], y_pred[1:]
        true_a, true_b = y_true[:-1], y_true[1:]
        has_a = tf.cast(tf.reduce_sum(true_a, axis=[1,2,3], keepdims=True) > 0, tf.float32)
        has_b = tf.cast(tf.reduce_sum(true_b, axis=[1,2,3], keepdims=True) > 0, tf.float32)
        both  = has_a * has_b
        both_flat = tf.squeeze(both, [1,2,3])
        n_pairs = tf.reduce_sum(both) + self.smooth
        HW = tf.cast(tf.shape(y_pred)[1] * tf.shape(y_pred)[2], tf.float32)
        l1  = tf.reduce_sum(tf.abs(pred_a - pred_b) * both) / (n_pairs * HW)
        inter = tf.reduce_sum(pred_a * pred_b * both, axis=[1,2,3])
        s_ab  = tf.reduce_sum((pred_a + pred_b) * both, axis=[1,2,3])
        shape = tf.reduce_sum(
            (1 - (2*inter+self.smooth)/(s_ab+self.smooth)) * both_flat) / n_pairs
        return (0.5*l1 + 0.5*shape) * self.consistency_weight

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'consistency_weight': self.consistency_weight, 'smooth': self.smooth})
        return cfg


# ═══════════════════════════════════════════════════════════════
# LR SCHEDULE
# ═══════════════════════════════════════════════════════════════

class WarmupCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, initial_lr, warmup_steps, total_steps, min_lr=5e-7):
        self.initial_lr   = initial_lr
        self.warmup_steps = warmup_steps
        self.total_steps  = total_steps
        self.min_lr       = min_lr

    def __call__(self, step):
        step   = tf.cast(step, tf.float32)
        warmup = tf.cast(self.warmup_steps, tf.float32)
        total  = tf.cast(self.total_steps, tf.float32)
        lr_warmup = self.initial_lr * step / warmup
        cosine    = self.min_lr + 0.5*(self.initial_lr - self.min_lr) * (
            1 + tf.cos(np.pi * (step - warmup) / (total - warmup)))
        return tf.where(step < warmup, lr_warmup, cosine)

    def get_config(self):
        return {'initial_lr': self.initial_lr, 'warmup_steps': self.warmup_steps,
                'total_steps': self.total_steps, 'min_lr': self.min_lr}


# ═══════════════════════════════════════════════════════════════
# LAYERS — DARI ARSITEKTUR LAMA (PROVEN)
# ═══════════════════════════════════════════════════════════════

class StochasticDepthBlock(Layer):
    def __init__(self, survival_prob=0.8, **kwargs):
        super().__init__(**kwargs)
        self.survival_prob = survival_prob

    def call(self, inputs, training=None):
        if not training:
            return inputs
        B = tf.shape(inputs)[0]
        r = self.survival_prob + tf.random.uniform([B,1,1,1], dtype=inputs.dtype)
        return inputs / tf.cast(self.survival_prob, inputs.dtype) * tf.floor(r)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'survival_prob': self.survival_prob})
        return cfg


class ImprovedLightAttentionGate(Layer):
    def __init__(self, filters, dropout_rate=0.05, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reg = l1_l2(1e-6, 1e-5)
        self.theta_x = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.phi_g   = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.psi     = Conv2D(1, 1, padding='same', kernel_regularizer=reg)
        self.bn      = BatchNormalization()
        self.dropout = Dropout(self.dropout_rate)
        super().build(input_shape)

    def call(self, inputs, training=None):
        enc, dec = inputs
        att = Add()([self.theta_x(enc), self.phi_g(dec)])
        att = Activation('relu')(att)
        att = Activation('sigmoid')(self.psi(att))
        att = self.dropout(att, training=training)
        out = Multiply()([enc, att])
        return self.bn(out, training=training)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters, 'dropout_rate': self.dropout_rate})
        return cfg


class ImprovedDualAttentionBlockV2(Layer):
    def __init__(self, filters, reduction=8, use_spatial=True,
                 dropout_rate=0.05, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.reduction = max(1, reduction)
        self.use_spatial = use_spatial
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reduced = max(4, self.filters // self.reduction)
        reg = l1_l2(1e-7, 1e-6)
        self.gap = GlobalAveragePooling2D()
        self.gmp = GlobalMaxPooling2D()
        self.combine_weight = self.add_weight(
            name='combine_weight', shape=(2,),
            initializer=tf.keras.initializers.constant(0.5), trainable=True)
        self.fc_shared = Dense(reduced, activation='relu', kernel_regularizer=reg)
        self.fc_out    = Dense(self.filters, activation='sigmoid', kernel_regularizer=reg)
        self.dropout   = Dropout(self.dropout_rate)
        if self.use_spatial:
            self.sp_conv1 = Conv2D(self.filters//4, 3, padding='same',
                                   activation='relu', kernel_regularizer=reg)
            self.sp_conv2 = Conv2D(1, 1, padding='same',
                                   activation='sigmoid', kernel_regularizer=reg)
            self.sp_bn    = BatchNormalization()
            self.sp_drop  = SpatialDropout2D(0.03)
        self.ref_conv = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.ref_bn   = BatchNormalization()
        super().build(input_shape)

    def call(self, x, training=None):
        w   = tf.nn.softmax(self.combine_weight)
        ch  = self.gap(x)*w[0] + self.gmp(x)*w[1]
        ch  = self.dropout(self.fc_shared(ch), training=training)
        ch  = Reshape((1,1,self.filters))(self.fc_out(ch))
        out = Multiply()([x, ch])
        if self.use_spatial:
            sp  = self.sp_bn(self.sp_conv1(out), training=training)
            sp  = self.sp_drop(self.sp_conv2(Activation('relu')(sp)), training=training)
            out = Multiply()([out, sp])
        ref = self.ref_bn(self.ref_conv(out), training=training)
        return Add()([x, ref * tf.sigmoid(ref)])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters':self.filters,'reduction':self.reduction,
                    'use_spatial':self.use_spatial,'dropout_rate':self.dropout_rate})
        return cfg


class ImprovedDualAttentionBlock(Layer):
    def __init__(self, filters, reduction=8, use_spatial=False,
                 dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.reduction = max(1, reduction)
        self.use_spatial = use_spatial
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reduced = max(1, self.filters // self.reduction)
        reg = l1_l2(1e-6, 1e-5)
        self.gap  = GlobalAveragePooling2D()
        self.gmp  = GlobalMaxPooling2D()
        self.fc1  = Dense(reduced, activation='relu', kernel_regularizer=reg)
        self.drop = Dropout(self.dropout_rate)
        self.fc2  = Dense(self.filters, activation='sigmoid', kernel_regularizer=reg)
        if self.use_spatial:
            self.sp_conv = Conv2D(1, 7, padding='same',
                                  activation='sigmoid', kernel_regularizer=reg)
            self.sp_drop = SpatialDropout2D(0.05)
        super().build(input_shape)

    def call(self, x, training=None):
        ch  = Add()([self.gap(x), self.gmp(x)])
        ch  = self.drop(self.fc1(ch), training=training)
        ch  = Reshape((1,1,self.filters))(self.fc2(ch))
        out = Multiply()([x, ch])
        if self.use_spatial:
            sp  = self.sp_drop(self.sp_conv(out), training=training)
            out = Multiply()([out, sp])
        return Add()([out, x])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters':self.filters,'reduction':self.reduction,
                    'use_spatial':self.use_spatial,'dropout_rate':self.dropout_rate})
        return cfg


class ImprovedCascadedAttentionBlock(Layer):
    def __init__(self, filters, dropout_rate=0.15, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reg = l1_l2(1e-6, 1e-5)
        self.sp_conv1 = Conv2D(max(1,self.filters//2), 1, padding='same', kernel_regularizer=reg)
        self.sp_conv2 = Conv2D(1, 7, padding='same', activation='sigmoid', kernel_regularizer=reg)
        self.sp_drop  = SpatialDropout2D(0.05)
        self.ch_gap   = GlobalAveragePooling2D()
        self.ch_gmp   = GlobalMaxPooling2D()
        self.ch_fc1   = Dense(max(1,self.filters//4), activation='relu', kernel_regularizer=reg)
        self.ch_drop  = Dropout(self.dropout_rate)
        self.ch_fc2   = Dense(self.filters, activation='sigmoid', kernel_regularizer=reg)
        self.px_conv1 = Conv2D(max(1,self.filters//4), 3, padding='same',
                                activation='relu', kernel_regularizer=reg)
        self.px_conv2 = Conv2D(1, 3, padding='same', activation='sigmoid', kernel_regularizer=reg)
        self.sc_pool  = AveragePooling2D(pool_size=(2,2))
        self.sc_conv  = Conv2D(self.filters, 1, padding='same',
                                activation='sigmoid', kernel_regularizer=reg)
        self.sc_up    = UpSampling2D(size=(2,2), interpolation='bilinear')
        self.noise    = GaussianNoise(0.005)
        super().build(input_shape)

    def call(self, x, training=None):
        xn = self.noise(x, training=training)
        sp = Activation('relu')(self.sp_conv1(xn))
        sp = self.sp_drop(self.sp_conv2(sp), training=training)
        x1 = Multiply()([x, sp])
        ch = Add()([self.ch_gap(x1), self.ch_gmp(x1)])
        ch = self.ch_drop(self.ch_fc1(ch), training=training)
        ch = Reshape((1,1,self.filters))(self.ch_fc2(ch))
        x2 = Multiply()([x1, ch])
        px = self.px_conv2(self.px_conv1(x2))
        x3 = Multiply()([x2, px])
        sc = self.sc_conv(self.sc_pool(x3))
        sc = self.sc_up(sc)
        x4 = Multiply()([x3, sc])
        return Activation('relu')(Add()([x4, x]))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters':self.filters,'dropout_rate':self.dropout_rate})
        return cfg


class ASPPLite(Layer):
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        reg = l1_l2(1e-6, 1e-5)
        self.b1 = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.n1 = BatchNormalization()
        self.b2 = SeparableConv2D(self.filters, 3, dilation_rate=2, padding='same',
                                   depthwise_regularizer=reg, pointwise_regularizer=reg)
        self.n2 = BatchNormalization()
        self.b3 = SeparableConv2D(self.filters, 3, dilation_rate=4, padding='same',
                                   depthwise_regularizer=reg, pointwise_regularizer=reg)
        self.n3 = BatchNormalization()
        self.b4 = SeparableConv2D(self.filters, 3, dilation_rate=6, padding='same',
                                   depthwise_regularizer=reg, pointwise_regularizer=reg)
        self.n4 = BatchNormalization()
        self.proj = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.np   = BatchNormalization()
        super().build(input_shape)

    def call(self, x, training=None):
        b1 = Activation('relu')(self.n1(self.b1(x), training=training))
        b2 = Activation('relu')(self.n2(self.b2(x), training=training))
        b3 = Activation('relu')(self.n3(self.b3(x), training=training))
        b4 = Activation('relu')(self.n4(self.b4(x), training=training))
        out = self.proj(Concatenate()([b1, b2, b3, b4]))
        return Activation('relu')(self.np(out, training=training))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters})
        return cfg


class SelfAttentionLayer(Layer):
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        inter = max(1, self.filters // 8)
        self.q = Conv2D(inter, 1, padding='same')
        self.k = Conv2D(inter, 1, padding='same')
        self.v = Conv2D(self.filters, 1, padding='same')
        self.gamma = self.add_weight(name='gamma', shape=(),
                                     initializer='zeros', trainable=True)
        super().build(input_shape)

    def call(self, x):
        B = tf.shape(x)[0]
        H = tf.shape(x)[1]
        W = tf.shape(x)[2]
        inter = max(1, self.filters // 8)
        q = tf.reshape(self.q(x), [B, H*W, inter])
        k = tf.reshape(self.k(x), [B, H*W, inter])
        v = tf.reshape(self.v(x), [B, H*W, self.filters])
        scores = tf.nn.softmax(tf.matmul(q, k, transpose_b=True), axis=-1)
        out = tf.reshape(tf.matmul(scores, v), [B, H, W, self.filters])
        return tf.cast(self.gamma, out.dtype) * out + x

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters})
        return cfg


class AdaptiveMultiScaleFusion(Layer):
    def __init__(self, filters, num_scales=3, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.num_scales = num_scales

    def build(self, input_shape):
        reg = l1_l2(1e-6, 1e-5)
        self.convs = []
        self.bns   = []
        for i in range(self.num_scales):
            d = min(2**i, 4)
            self.convs.append(SeparableConv2D(
                self.filters, 3, dilation_rate=d, padding='same',
                depthwise_regularizer=reg, pointwise_regularizer=reg))
            self.bns.append(BatchNormalization())
        self.w_gap  = GlobalAveragePooling2D()
        reduced = max(8, input_shape[-1] // 8)
        self.w_fc1  = Dense(reduced, activation='relu', kernel_regularizer=reg)
        self.w_fc2  = Dense(self.num_scales, activation='softmax', kernel_regularizer=reg)
        self.w_drop = Dropout(0.1)
        self.fuse   = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.fuse_bn = BatchNormalization()
        super().build(input_shape)

    def call(self, x, training=None):
        feats = [Activation('relu')(bn(conv(x), training=training))
                 for conv, bn in zip(self.convs, self.bns)]
        w = self.w_fc2(self.w_drop(self.w_fc1(self.w_gap(x)), training=training))
        out = None
        for i, f in enumerate(feats):
            wi = tf.cast(tf.reshape(w[:, i], [-1,1,1,1]), f.dtype)
            out = f * wi if out is None else out + f * wi
        return Activation('relu')(self.fuse_bn(self.fuse(out), training=training))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters, 'num_scales': self.num_scales})
        return cfg


class GlobalFilterLayer(Layer):
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        h, w, c = input_shape[1], input_shape[2], input_shape[3]
        reg = l1_l2(1e-6, 1e-5)
        self.cf   = self.add_weight(name='cf',  shape=(1,1,1,c), initializer='ones', trainable=True)
        self.sf_h = self.add_weight(name='sfh', shape=(1,h,1,1), initializer='ones', trainable=True)
        self.sf_w = self.add_weight(name='sfw', shape=(1,1,w,1), initializer='ones', trainable=True)
        self.conv = Conv2D(c, 1, padding='same', kernel_regularizer=reg)
        self.bn   = BatchNormalization()
        super().build(input_shape)

    def call(self, x, training=None):
        xf = x * tf.cast(self.cf, x.dtype)
        xf = xf * tf.cast(self.sf_h, x.dtype)
        xf = xf * tf.cast(self.sf_w, x.dtype)
        return Add()([self.bn(self.conv(xf), training=training), x])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters})
        return cfg


class PyramidAttentionFusion(Layer):
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        self.a1 = Conv2D(1, 1, padding='same', activation='sigmoid')
        self.a3 = Conv2D(1, 3, padding='same', activation='sigmoid')
        self.a5 = Conv2D(1, 5, padding='same', activation='sigmoid')
        self.fuse = Conv2D(self.filters, 1, padding='same', kernel_initializer='he_normal')
        self.bn   = BatchNormalization()
        super().build(input_shape)

    def call(self, x, training=None):
        o1 = Multiply()([x, self.a1(x)])
        o3 = Multiply()([x, self.a3(x)])
        o5 = Multiply()([x, self.a5(x)])
        out = self.fuse(Concatenate()([o1, o3, o5]))
        return Activation('relu')(self.bn(out, training=training))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters})
        return cfg


class BoundaryRefinementBlock(Layer):
    def __init__(self, filters, dropout_rate=0.05, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reg = l1_l2(1e-6, 1e-5)
        self.c1 = SeparableConv2D(self.filters, 3, padding='same',
                                   depthwise_regularizer=reg, pointwise_regularizer=reg)
        self.n1 = BatchNormalization()
        self.c2 = SeparableConv2D(self.filters, 3, padding='same',
                                   depthwise_regularizer=reg, pointwise_regularizer=reg)
        self.n2 = BatchNormalization()
        self.ec = Conv2D(1, 3, padding='same', activation='sigmoid', kernel_regularizer=reg)
        self.dr = SpatialDropout2D(self.dropout_rate)
        super().build(input_shape)

    def call(self, x, training=None):
        out = Activation('relu')(self.n1(self.c1(x), training=training))
        out = Activation('relu')(self.n2(self.c2(out), training=training))
        out = Multiply()([out, self.ec(out)])
        out = self.dr(out, training=training)
        return Add()([x, out])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters':self.filters,'dropout_rate':self.dropout_rate})
        return cfg


class UncertaintyAwareRefinement(Layer):
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        reg = l1_l2(1e-6, 1e-5)
        self.vc1 = Conv2D(self.filters, 3, padding='same', kernel_regularizer=reg)
        self.vc2 = Conv2D(1, 3, padding='same', activation='sigmoid', kernel_regularizer=reg)
        self.rc1 = Conv2D(self.filters, 3, padding='same', kernel_regularizer=reg)
        self.rn1 = BatchNormalization()
        self.rc2 = Conv2D(self.filters, 3, padding='same', kernel_regularizer=reg)
        self.rd  = SpatialDropout2D(0.1)
        super().build(input_shape)

    def call(self, x, training=None):
        unc = self.vc2(self.vc1(x))
        ref = Activation('relu')(self.rn1(self.rc1(x), training=training))
        ref = self.rd(self.rc2(ref), training=training)
        return x * (1 - unc) + ref * unc

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters})
        return cfg


class ImprovedEdgeAwareEnhancement(Layer):
    """Learnable edge detection di setiap decoder level — kunci HD/ASD rendah."""
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        reg = l1_l2(1e-7, 1e-6)
        c = input_shape[-1]
        self.ex = self.add_weight(name='ex', shape=(3,3,c,1),
                                   initializer=tf.keras.initializers.RandomNormal(0.01),
                                   trainable=True, regularizer=reg)
        self.ey = self.add_weight(name='ey', shape=(3,3,c,1),
                                   initializer=tf.keras.initializers.RandomNormal(0.01),
                                   trainable=True, regularizer=reg)
        self.ec1 = Conv2D(self.filters//2, 3, padding='same',
                           kernel_initializer='he_normal', kernel_regularizer=reg)
        self.en1 = BatchNormalization()
        self.ec2 = Conv2D(self.filters, 3, padding='same',
                           kernel_initializer='he_normal', kernel_regularizer=reg)
        self.en2 = BatchNormalization()
        self.ep  = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        # Fusion
        self.fg1 = Conv2D(self.filters//4, 3, padding='same',
                           activation='relu', kernel_regularizer=reg)
        self.fg2 = Conv2D(1, 1, padding='same', activation='sigmoid', kernel_regularizer=reg)
        self.fgap = GlobalAveragePooling2D()
        self.ffc  = Dense(self.filters, activation='sigmoid', kernel_regularizer=reg)
        # Residual proj if needed
        self.rp = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg) \
            if input_shape[-1] != self.filters else None
        super().build(input_shape)

    def call(self, x, training=None):
        ex = tf.cast(self.ex, x.dtype)
        ey = tf.cast(self.ey, x.dtype)
        gx = tf.nn.conv2d(x, ex, strides=[1,1,1,1], padding='SAME')
        gy = tf.nn.conv2d(x, ey, strides=[1,1,1,1], padding='SAME')
        edges = tf.sqrt(gx**2 + gy**2 + 1e-6)

        ef = Activation('relu')(self.en1(self.ec1(edges), training=training))
        ef_res = ef
        ef = self.en2(self.ec2(ef), training=training)
        ef = Add()([ef, self.ep(ef_res)])
        ef = Activation('relu')(ef)

        sg = self.fg2(self.fg1(x))
        cg = Reshape((1,1,self.filters))(self.ffc(self.fgap(x)))
        fw = tf.clip_by_value(sg * cg, 0.0, 1.0)

        xp = self.rp(x) if self.rp is not None else x
        return xp + ef * fw

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters})
        return cfg


# ═══════════════════════════════════════════════════════════════
# BARU DARI V5: SubPixelConv upsample
# ═══════════════════════════════════════════════════════════════

class SubPixelConv(Layer):
    """
    Pixel Shuffle ×2 — lebih tajam dari bilinear UpSampling.
    Mempertahankan detail boundary yang kritis untuk HD/ASD.
    """
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        reg = l1_l2(1e-7, 1e-6)
        self.conv = Conv2D(self.filters * 4, 3, padding='same',
                           kernel_regularizer=reg, kernel_initializer='he_normal')
        self.bn   = BatchNormalization()
        super().build(input_shape)

    def call(self, x, training=None):
        out = tf.cast(x, tf.float32)
        out = Activation('relu')(self.bn(self.conv(out), training=training))
        out = tf.nn.depth_to_space(out, block_size=2)
        return tf.cast(out, x.dtype)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters})
        return cfg


# ═══════════════════════════════════════════════════════════════
# MAIN MODEL — V6
# ═══════════════════════════════════════════════════════════════

class MandibularUNetV6:
    """
    V6: Arsitektur lama yang proven (64×64, 5-level, EdgeAware, Uncertainty,
    PyramidFusion, BoundaryRefinement) + upsample SubPixelConv dari V5
    + HDBoundaryLoss training.

    Struktur encoder (sama persis dengan arsitektur lama):
      e1: 64×64,  bf        depth=0
      e2: 32×32,  bf*2      depth=1
      e3: 16×16,  bf*4      depth=2
      e4: 8×8,    bf*8      depth=3
      b:  4×4,    bf*16     depth=4 + bottleneck

    Decoder dengan SubPixelConv + EdgeAware di setiap level:
      d4: 8×8    ← b  + e4
      d3: 16×16  ← d4 + e3
      d2: 32×32  ← d3 + e2
      d1: 64×64  ← d2 + e1

    Output: main_output + aux_d2 + aux_d3 + aux_d4 (deep supervision)
    """
    def __init__(self, input_shape=(64,64,1), base_filters=16,
                 l1_reg=1e-6, l2_reg=1e-5, dropout_rate=0.15,
                 deep_supervision=True):
        self.input_shape  = input_shape
        self.base_filters = base_filters
        self.l1_reg       = l1_reg
        self.l2_reg       = l2_reg
        self.dropout_rate = dropout_rate
        self.deep_supervision = deep_supervision

    def _reg(self):
        return l1_l2(l1=self.l1_reg, l2=self.l2_reg)

    def _res(self, x, f):
        reg = self._reg()
        sc  = x
        out = Conv2D(f, 3, padding='same',
                     kernel_initializer='he_normal', kernel_regularizer=reg)(x)
        out = BatchNormalization()(out)
        out = Activation('relu')(out)
        out = SpatialDropout2D(0.03)(out)
        out = Conv2D(f, 3, padding='same',
                     kernel_initializer='he_normal', kernel_regularizer=reg)(out)
        out = BatchNormalization()(out)
        if sc.shape[-1] != f:
            sc = Conv2D(f, 1, padding='same', kernel_regularizer=reg)(sc)
            sc = BatchNormalization()(sc)
        return Activation('relu')(Add()([out, sc]))

    def _encoder(self, x, f, depth):
        x = self._res(x, f)
        if depth <= 1:
            x = ImprovedDualAttentionBlock(f, use_spatial=False,
                                           dropout_rate=min(self.dropout_rate, 0.15))(x)
        else:
            x = ImprovedDualAttentionBlockV2(f, use_spatial=True,
                                             dropout_rate=min(self.dropout_rate, 0.15))(x)
        if depth >= 2:
            x = ImprovedCascadedAttentionBlock(f,
                                               dropout_rate=min(self.dropout_rate, 0.15))(x)
        if depth >= 3:
            sp = max(0.7, 0.95 - 0.05*depth)
            x  = StochasticDepthBlock(survival_prob=sp)(x)
        return x

    def _bottleneck(self, x, f):
        x = ASPPLite(f)(x)
        x = GlobalFilterLayer(f)(x)
        x = SelfAttentionLayer(f)(x)
        x = Dropout(0.1)(x)
        x = Activation('relu')(x)
        x = AdaptiveMultiScaleFusion(f, num_scales=3)(x)
        return x

    def _decoder(self, x, skip, f, depth):
        reg = self._reg()
        # SubPixelConv upsample (dari V5) — lebih tajam dari bilinear
        x = SubPixelConv(f)(x)
        x = Conv2D(f, 3, padding='same', kernel_regularizer=reg)(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        attended = ImprovedLightAttentionGate(f, dropout_rate=0.05)([skip, x])
        x = Concatenate()([x, attended])
        x = self._res(x, f)

        # EdgeAware di setiap decoder level — kunci HD/ASD rendah
        x = ImprovedEdgeAwareEnhancement(f)(x)

        if depth >= 1:
            x = ImprovedDualAttentionBlockV2(f, use_spatial=True,
                                             dropout_rate=min(self.dropout_rate, 0.15))(x)
        else:
            x = ImprovedDualAttentionBlock(f, use_spatial=False,
                                           dropout_rate=min(self.dropout_rate, 0.15))(x)

        # UncertaintyAwareRefinement di decoder terdalam (depth=0)
        if depth == 0:
            x = UncertaintyAwareRefinement(f)(x)

        return x

    def _sup_head(self, x, factor, name):
        out = Conv2D(1, 1, activation='sigmoid', padding='same', dtype='float32')(x)
        if factor > 1:
            out = UpSampling2D(size=(factor,factor), interpolation='bilinear')(out)
        return Activation('linear', dtype='float32', name=name)(out)

    def build_model(self):
        inputs = Input(shape=self.input_shape)
        bf     = self.base_filters

        # ── Encoder ──────────────────────────────────────────────
        e1 = self._encoder(inputs, bf,    depth=0)   # 64×64
        p1 = MaxPooling2D(2)(e1)
        e2 = self._encoder(p1,     bf*2,  depth=1)   # 32×32
        p2 = MaxPooling2D(2)(e2)
        e3 = self._encoder(p2,     bf*4,  depth=2)   # 16×16
        p3 = MaxPooling2D(2)(e3)
        e4 = self._encoder(p3,     bf*8,  depth=3)   # 8×8
        p4 = MaxPooling2D(2)(e4)

        # ── Bottleneck ───────────────────────────────────────────
        b  = self._encoder(p4,     bf*16, depth=4)   # 4×4
        b  = self._bottleneck(b, bf*16)

        # ── Decoder ──────────────────────────────────────────────
        d4 = self._decoder(b,  e4, bf*8,  depth=3)   # 8×8
        d3 = self._decoder(d4, e3, bf*4,  depth=2)   # 16×16
        d2 = self._decoder(d3, e2, bf*2,  depth=1)   # 32×32
        d1 = self._decoder(d2, e1, bf,    depth=0)   # 64×64

        # ── Output head ──────────────────────────────────────────
        d1 = PyramidAttentionFusion(bf)(d1)
        d1 = BoundaryRefinementBlock(bf, dropout_rate=0.02)(d1)
        d1 = SpatialDropout2D(0.05)(d1)

        main_output = Conv2D(1, 1, activation='sigmoid', padding='same',
                             dtype='float32', name='main_output')(d1)

        if self.deep_supervision:
            aux_d2 = self._sup_head(d2, 2,  'aux_d2')
            aux_d3 = self._sup_head(d3, 4,  'aux_d3')
            aux_d4 = self._sup_head(d4, 8,  'aux_d4')
            model  = Model(inputs=inputs,
                           outputs=[main_output, aux_d2, aux_d3, aux_d4],
                           name='MandibularUNet_V6')
        else:
            model = Model(inputs=inputs, outputs=main_output,
                          name='MandibularUNet_V6')
        return model


def build_mandibular_model_v6(
    input_shape=(64, 64, 1),
    base_filters=16,
    version='improved',
    deep_supervision=True
):
    """
    input_shape=(64,64,1)  ← SAMA dengan arsitektur lama yang proven
    base_filters=16        ← lebih besar dari lama (8), VRAM masih aman
    """
    configs = {
        'improved': dict(l1_reg=1e-6, l2_reg=1e-5, dropout_rate=0.15),
        'balanced': dict(l1_reg=5e-6, l2_reg=5e-5, dropout_rate=0.20),
    }
    cfg = configs.get(version, configs['improved'])
    return MandibularUNetV6(
        input_shape=input_shape,
        base_filters=base_filters,
        deep_supervision=deep_supervision,
        **cfg
    ).build_model()


# # ═══════════════════════════════════════════════════════════════
# # TRAINING SCRIPT (paste ke notebook)
# # ═══════════════════════════════════════════════════════════════
# TRAINING_SCRIPT = '''
# # ── Training V6 ──────────────────────────────────────────────
# import tensorflow as tf
# import numpy as np
# from Models.MRSANet_V6 import (
#     build_mandibular_model_v6, HDBoundaryLoss,
#     SliceConsistencyLoss, WarmupCosineDecay
# )
# import metrics as mt

# EXPERIMENT_NAME = "EXP_164_V6_SEGREP_64x64"
# TOTAL_EPOCHS    = 100
# INPUT_SHAPE     = (64, 64, 1)   # SAMA dengan arsitektur lama
# BASE_FILTERS    = 16            # Naikkan dari 8 ke 16

# tf.config.run_functions_eagerly(True)
# tf.config.optimizer.set_jit(False)

# # ── Build ──
# base_model = build_mandibular_model_v6(
#     input_shape=INPUT_SHAPE, base_filters=BASE_FILTERS,
#     version="improved", deep_supervision=True)

# dummy = tf.zeros([2, *INPUT_SHAPE])
# _ = base_model(dummy, training=False)
# del dummy

# # ── Loss ──
# hd_loss = HDBoundaryLoss(boundary_weight=5.0)

# def bce_tversky(y_true, y_pred):
#     return mt.bce_tversky_ignore_empty_weight_v2(y_true, y_pred)

# def main_loss(y_true, y_pred):
#     return bce_tversky(y_true, y_pred) + 0.4 * hd_loss(y_true, y_pred)

# def make_nan_safe(fn):
#     def safe(y_true, y_pred):
#         loss = fn(y_true, y_pred)
#         return tf.where(tf.math.is_nan(loss), tf.zeros_like(loss), loss)
#     safe.__name__ = getattr(fn, "__name__", fn.__class__.__name__)
#     return safe

# # ── LR Schedule ──
# steps_per_epoch = len(training_generator)
# lr_schedule = WarmupCosineDecay(
#     initial_lr=2e-4,
#     warmup_steps=5 * steps_per_epoch,
#     total_steps=TOTAL_EPOCHS * steps_per_epoch,
#     min_lr=5e-7
# )
# optimizer = tf.keras.optimizers.AdamW(
#     learning_rate=lr_schedule, weight_decay=1e-4)

# # ── Compile ──
# base_model.compile(
#     optimizer=optimizer,
#     loss={
#         "main_output": make_nan_safe(main_loss),
#         "aux_d2":      make_nan_safe(bce_tversky),
#         "aux_d3":      make_nan_safe(bce_tversky),
#         "aux_d4":      make_nan_safe(bce_tversky),
#     },
#     loss_weights={
#         "main_output": 1.0,
#         "aux_d2":      0.3,
#         "aux_d3":      0.1,
#         "aux_d4":      0.05,
#     },
#     metrics={
#         "main_output": [
#             mt.dice_fg_only,
#             mt.make_hd95_metric(0.5, (1.0, 1.0)),
#             mt.make_asd_metric(0.5, (1.0, 1.0)),
#         ]
#     },
#     jit_compile=False,
# )

# # ── Consistency Callback ──
# class SliceConsistencyCallback(tf.keras.callbacks.Callback):
#     def __init__(self, generator, weight=0.1, lr=5e-6, every=3):
#         super().__init__()
#         self.gen   = generator
#         self.loss  = SliceConsistencyLoss(consistency_weight=weight)
#         self.opt   = tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
#         self.every = every
#         self._step = 0

#     def on_train_batch_end(self, batch, logs=None):
#         self._step += 1
#         if self._step % self.every != 0: return
#         try:
#             xb, yb = self.gen[batch % len(self.gen)]
#         except: return
#         x  = tf.cast(xb, tf.float32)
#         y  = yb["main_output"] if isinstance(yb, dict) else tf.cast(yb, tf.float32)
#         if x.shape[0] is None or int(x.shape[0]) < 2: return
#         tv = [v for v in self.model.trainable_variables
#               if v.shape.rank is not None and v.shape.rank > 0]
#         with tf.GradientTape() as tape:
#             outs = self.model(x, training=True)
#             pred = tf.cast(outs[0] if isinstance(outs,(list,tuple)) else outs, tf.float32)
#             loss = self.loss(y, pred)
#         grads = tape.gradient(loss, tv)
#         valid = [(g,v) for g,v in zip(grads,tv) if g is not None]
#         if valid: self.opt.apply_gradients(valid)

# # ── DataGenerator: TIDAK perlu SDM output (lebih simpel dari V5) ──
# # y_dict = {
# #     "main_output": Y,
# #     "aux_d2":      Y,
# #     "aux_d3":      Y,
# #     "aux_d4":      Y,
# # }

# # ── Fit ──
# from tensorflow.keras.callbacks import ReduceLROnPlateau, CSVLogger

# # Tidak pakai WarmupCosineDecay bersamaan dengan ReduceLROnPlateau!
# # Pilih salah satu. Kalau pakai WarmupCosineDecay, hapus ReduceLROnPlateau.

# history = base_model.fit(
#     training_generator,
#     validation_data=valid_generator,
#     epochs=TOTAL_EPOCHS,
#     steps_per_epoch=len(training_generator),
#     callbacks=[
#         SliceConsistencyCallback(training_generator, weight=0.1, lr=5e-6, every=3),
#         CSVLogger("training_v6.csv", append=True),
#     ]
# )
# '''


# # ═══════════════════════════════════════════════════════════════
# # TEST
# # ═══════════════════════════════════════════════════════════════
# if __name__ == '__main__':
#     import os
#     os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

#     gpus = tf.config.list_physical_devices('GPU')
#     if gpus:
#         for g in gpus:
#             tf.config.experimental.set_memory_growth(g, True)

#     model = build_mandibular_model_v6(
#         input_shape=(64, 64, 1), base_filters=16,
#         version='improved', deep_supervision=True)

#     print(f"Params: {model.count_params():,}")
#     print("Outputs:", [o.name for o in model.outputs])

#     dummy = tf.zeros((4, 64, 64, 1))
#     out   = model(dummy, training=False)
#     print("Output shapes:", [o.shape for o in out])

#     # Test losses
#     y_true = tf.cast(tf.random.uniform((4,64,64,1)) > 0.7, tf.float32)
#     y_pred = tf.sigmoid(tf.random.normal((4,64,64,1)))
#     hd = HDBoundaryLoss()(y_true, y_pred)
#     sc = SliceConsistencyLoss()(y_true, y_pred)
#     print(f"HDBoundaryLoss: {hd.numpy():.4f}")
#     print(f"SliceConsistencyLoss: {sc.numpy():.4f}")
#     print("\nV6 Build OK")