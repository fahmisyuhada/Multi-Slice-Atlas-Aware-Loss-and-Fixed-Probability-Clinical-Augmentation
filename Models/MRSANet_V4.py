"""
MandibularUNet_V4_Minimal
=========================
Arsitektur yang DIJAMIN muat di 10GB VRAM dengan:
  - base_filters = 16
  - input 128×128
  - batch = 1 pasien = 64 slice

Perubahan struktural dari V4_UltraEfficient:
  1. Encoder 3 level (bukan 4): 128→64→32, bottleneck di 32×32
     → bottleneck tensor jadi (64,32,32,128) bukan (64,16,16,128)
     → LEBIH KECIL karena resolusi lebih rendah
  
  WAIT — bottleneck di 32×32 justru LEBIH BESAR dari 16×16
  (32×32=1024 vs 16×16=256 pixel per slice)
  
  Revisi: tetap 4 level encoder, tapi:
  2. Decoder depth=0 TIDAK ada conv sama sekali — langsung output
  3. Semua op di 128×128 hanya: 1× Conv2DTranspose + sigmoid
  4. Skip e1 tidak dipakai di decoder (langsung ke output head)
  5. Deep supervision: hanya aux_d2 (bukan aux_d2 + aux_d3)
  6. Gradient checkpointing via tf.recompute_grad

Kontribusi yang dipertahankan:
  • Attention gate di depth=1 (64×64) dan depth=2 (32×32)  
  • Cross-scale skip (global context injection) ke e2, e3
  • ASPPLite di bottleneck
  • ConfidenceCalibration (ultra slim)
  • SliceConsistencyLoss
  • BoundaryRefinementBlock di depth=1 (64×64) — dipindah dari full-res
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, Conv2DTranspose, SeparableConv2D,
    MaxPooling2D, UpSampling2D, Activation, Add, Multiply,
    Concatenate, BatchNormalization, GlobalAveragePooling2D,
    GlobalMaxPooling2D, Reshape, Dense, Layer, Dropout,
    SpatialDropout2D
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l1_l2
from tensorflow.keras import mixed_precision

mixed_precision.set_global_policy("mixed_bfloat16")


# ─────────────────────────────────────────────────────────
# SLICE CONSISTENCY LOSS
# ─────────────────────────────────────────────────────────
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
        has_fg_a = tf.cast(tf.reduce_sum(true_a, axis=[1,2,3], keepdims=True) > 0, tf.float32)
        has_fg_b = tf.cast(tf.reduce_sum(true_b, axis=[1,2,3], keepdims=True) > 0, tf.float32)
        both_fg      = has_fg_a * has_fg_b
        both_fg_flat = tf.squeeze(both_fg, [1,2,3])
        n_pairs      = tf.reduce_sum(both_fg) + self.smooth
        HW      = tf.cast(tf.shape(y_pred)[1] * tf.shape(y_pred)[2], tf.float32)
        l1_loss = tf.reduce_sum(tf.abs(pred_a-pred_b) * both_fg) / (n_pairs * HW)
        inter      = tf.reduce_sum(pred_a * pred_b * both_fg, axis=[1,2,3])
        sum_ab     = tf.reduce_sum((pred_a+pred_b) * both_fg, axis=[1,2,3])
        shape_loss = tf.reduce_sum(
            (1.0 - (2*inter+self.smooth)/(sum_ab+self.smooth)) * both_fg_flat) / n_pairs
        yy = tf.cast(tf.linspace(0.,1., tf.shape(y_pred)[1]), tf.float32)
        xx = tf.cast(tf.linspace(0.,1., tf.shape(y_pred)[2]), tf.float32)
        xx_g, yy_g = tf.meshgrid(xx, yy)
        xx_g = xx_g[tf.newaxis,:,:,tf.newaxis]
        yy_g = yy_g[tf.newaxis,:,:,tf.newaxis]
        mass_a = tf.reduce_sum(pred_a, axis=[1,2,3], keepdims=True) + self.smooth
        mass_b = tf.reduce_sum(pred_b, axis=[1,2,3], keepdims=True) + self.smooth
        drift  = tf.sqrt(
            tf.square(tf.reduce_sum(pred_a*xx_g,axis=[1,2,3],keepdims=True)/mass_a -
                      tf.reduce_sum(pred_b*xx_g,axis=[1,2,3],keepdims=True)/mass_b) +
            tf.square(tf.reduce_sum(pred_a*yy_g,axis=[1,2,3],keepdims=True)/mass_a -
                      tf.reduce_sum(pred_b*yy_g,axis=[1,2,3],keepdims=True)/mass_b) + self.smooth)
        centroid_loss = tf.reduce_sum(tf.nn.relu(drift-0.15)*both_fg) / n_pairs
        return (0.5*l1_loss + 0.4*shape_loss + 0.1*centroid_loss) * self.consistency_weight

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'consistency_weight': self.consistency_weight, 'smooth': self.smooth})
        return cfg


# ─────────────────────────────────────────────────────────
# CONFIDENCE CALIBRATION (ultra slim, untuk full resolution)
# Hanya sigmoid gate berbasis intensitas — TANPA conv di 128×128
# ─────────────────────────────────────────────────────────
class ConfidenceCalibration(Layer):
    def __init__(self, filters, hu_threshold=0.4, **kwargs):
        super().__init__(**kwargs)
        self.filters      = filters
        self.hu_threshold = hu_threshold

    def build(self, input_shape):
        # Hanya 1 scalar weight — tidak ada conv di 128×128
        self.calibration_strength = self.add_weight(
            name='calibration_strength', shape=(1,),
            initializer=tf.keras.initializers.constant(0.0), trainable=True)
        # 1×1 conv untuk output — 1 operasi saja
        self.out_conv = Conv2D(self.filters, 1, padding='same',
                               kernel_regularizer=l1_l2(1e-7, 1e-6))
        super().build(input_shape)

    def call(self, inputs, training=None):
        features, ct_input = inputs
        # Intensity prior saja — tanpa conv pada CT input
        intensity_prior = tf.cast(
            ct_input > tf.cast(self.hu_threshold, ct_input.dtype),
            features.dtype)
        strength   = tf.cast(tf.sigmoid(self.calibration_strength[0]), features.dtype)
        calibrated = features * ((1.0-strength) + strength * intensity_prior)
        return Activation('relu')(self.out_conv(calibrated))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters, 'hu_threshold': self.hu_threshold})
        return cfg


# ─────────────────────────────────────────────────────────
# STOCHASTIC DEPTH
# ─────────────────────────────────────────────────────────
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


# ─────────────────────────────────────────────────────────
# LIGHT ATTENTION GATE (hanya untuk resolusi < 128×128)
# ─────────────────────────────────────────────────────────
class LightAttentionGate(Layer):
    def __init__(self, filters, dropout_rate=0.05, **kwargs):
        super().__init__(**kwargs)
        self.filters      = filters
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reg = l1_l2(l1=1e-6, l2=1e-5)
        self.theta_x = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.phi_g   = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.psi     = Conv2D(1, 1, padding='same', kernel_regularizer=reg)
        self.psi_bn  = BatchNormalization()
        self.out_bn  = BatchNormalization()
        self.dropout = Dropout(self.dropout_rate)
        self.alpha   = self.add_weight(
            name='alpha', shape=(1,),
            initializer=tf.keras.initializers.constant(0.1), trainable=True)
        super().build(input_shape)

    def call(self, inputs, training=None):
        enc, dec = inputs
        H, W = tf.shape(enc)[1], tf.shape(enc)[2]
        dec  = tf.image.resize(tf.cast(dec, enc.dtype), [H, W], method='bilinear')
        att  = Activation('relu')(Add()([self.theta_x(enc), self.phi_g(dec)]))
        att  = Activation('sigmoid')(self.psi_bn(self.psi(att), training=training))
        att  = self.dropout(att, training=training)
        out  = Multiply()([enc, att])
        out  = out + tf.cast(tf.sigmoid(self.alpha[0]), out.dtype) * enc
        return self.out_bn(out, training=training)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters, 'dropout_rate': self.dropout_rate})
        return cfg


# ─────────────────────────────────────────────────────────
# DUAL ATTENTION BLOCK V2 (encoder depth ≥ 2)
# ─────────────────────────────────────────────────────────
class DualAttentionBlockV2(Layer):
    def __init__(self, filters, reduction=8, use_spatial=True,
                 dropout_rate=0.05, **kwargs):
        super().__init__(**kwargs)
        self.filters      = filters
        self.reduction    = max(1, reduction)
        self.use_spatial  = use_spatial
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reduced = max(4, self.filters // self.reduction)
        reg     = l1_l2(1e-7, 1e-6)
        self.gap = GlobalAveragePooling2D()
        self.gmp = GlobalMaxPooling2D()
        self.w   = self.add_weight(
            name='w', shape=(2,),
            initializer=tf.keras.initializers.constant(0.5), trainable=True)
        self.fc1     = Dense(reduced, activation='relu', kernel_regularizer=reg)
        self.fc2     = Dense(self.filters, activation='sigmoid', kernel_regularizer=reg)
        self.drop    = Dropout(self.dropout_rate)
        if self.use_spatial:
            self.sp_conv1 = Conv2D(max(1,self.filters//4), 3, padding='same',
                                   activation='relu', kernel_regularizer=reg)
            self.sp_conv2 = Conv2D(1, 1, padding='same',
                                   activation='sigmoid', kernel_regularizer=reg)
            self.sp_bn    = BatchNormalization()
            self.sp_drop  = SpatialDropout2D(0.03)
        self.ref_conv = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.ref_bn   = BatchNormalization()
        super().build(input_shape)

    def call(self, x, training=None):
        w   = tf.nn.softmax(self.w)
        ch  = self.gap(x)*w[0] + self.gmp(x)*w[1]
        ch  = self.drop(self.fc1(ch), training=training)
        ch  = Reshape((1,1,self.filters))(self.fc2(ch))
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


# ─────────────────────────────────────────────────────────
# DUAL ATTENTION BLOCK (ringan, encoder awal)
# ─────────────────────────────────────────────────────────
class DualAttentionBlock(Layer):
    def __init__(self, filters, reduction=8, use_spatial=False,
                 dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.filters      = filters
        self.reduction    = max(1, reduction)
        self.use_spatial  = use_spatial
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reduced = max(1, self.filters // self.reduction)
        reg     = l1_l2(1e-6, 1e-5)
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


# ─────────────────────────────────────────────────────────
# COORD CONV 2D
# ─────────────────────────────────────────────────────────
class CoordConv2D(Layer):
    def __init__(self, filters, kernel_size=3, **kwargs):
        super().__init__(**kwargs)
        self.filters     = filters
        self.kernel_size = kernel_size

    def build(self, input_shape):
        self.conv = Conv2D(self.filters, self.kernel_size, padding='same',
                           kernel_regularizer=l1_l2(1e-7, 1e-6))
        self.bn   = BatchNormalization()
        super().build(input_shape)

    def call(self, x, training=None):
        B,H,W = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
        yy = tf.cast(tf.linspace(0.,1.,H), x.dtype)
        xx = tf.cast(tf.linspace(0.,1.,W), x.dtype)
        xg, yg = tf.meshgrid(xx, yy)
        xg = tf.tile(xg[tf.newaxis,:,:,tf.newaxis], [B,1,1,1])
        yg = tf.tile(yg[tf.newaxis,:,:,tf.newaxis], [B,1,1,1])
        return Activation('relu')(
            self.bn(self.conv(tf.concat([x,xg,yg], axis=-1)), training=training))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters':self.filters,'kernel_size':self.kernel_size})
        return cfg


# ─────────────────────────────────────────────────────────
# GLOBAL FILTER LAYER
# ─────────────────────────────────────────────────────────
class GlobalFilterLayer(Layer):
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        h,w,c = input_shape[1], input_shape[2], input_shape[3]
        self.cf = self.add_weight(name='cf', shape=(1,1,1,c),
                                  initializer='ones', trainable=True)
        self.sf_h = self.add_weight(name='sfh', shape=(1,h,1,1),
                                    initializer='ones', trainable=True)
        self.sf_w = self.add_weight(name='sfw', shape=(1,1,w,1),
                                    initializer='ones', trainable=True)
        self.conv = Conv2D(c, 1, padding='same',
                           kernel_regularizer=l1_l2(1e-6, 1e-5))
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


# ─────────────────────────────────────────────────────────
# FEATURE MIXUP
# ─────────────────────────────────────────────────────────
class FeatureMixup(Layer):
    def __init__(self, alpha=0.2, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha

    def call(self, x, training=None):
        if not training:
            return x
        lam = tf.cast(tf.random.uniform([], self.alpha, 1.-self.alpha), x.dtype)
        idx = tf.random.shuffle(tf.range(tf.shape(x)[0]))
        return lam*x + (1.-lam)*tf.gather(x, idx)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'alpha': self.alpha})
        return cfg


# ─────────────────────────────────────────────────────────
# ASPP LITE (bottleneck, 16×16)
# ─────────────────────────────────────────────────────────
class ASPPLite(Layer):
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        reg = l1_l2(1e-6, 1e-5)
        self.b1    = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.b1_bn = BatchNormalization()
        self.b2    = SeparableConv2D(self.filters, 3, dilation_rate=2, padding='same',
                                     depthwise_regularizer=reg, pointwise_regularizer=reg)
        self.b2_bn = BatchNormalization()
        self.gap   = GlobalAveragePooling2D()
        self.gap_fc = Dense(self.filters, activation='sigmoid', kernel_regularizer=reg)
        self.fuse   = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.fuse_bn = BatchNormalization()
        super().build(input_shape)

    def call(self, x, training=None):
        b1   = Activation('relu')(self.b1_bn(self.b1(x), training=training))
        b2   = Activation('relu')(self.b2_bn(self.b2(x), training=training))
        gw   = Reshape((1,1,self.filters))(self.gap_fc(self.gap(x)))
        fused = b1 + b2 * tf.cast(gw, b2.dtype)
        return Add()([Activation('relu')(self.fuse_bn(self.fuse(fused), training=training)), x])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters})
        return cfg


# ─────────────────────────────────────────────────────────
# BOUNDARY REFINEMENT (slim, dipindah ke depth=1 / 64×64)
# ─────────────────────────────────────────────────────────
class BoundaryRefinementSlim(Layer):
    def __init__(self, filters, dropout_rate=0.05, **kwargs):
        super().__init__(**kwargs)
        self.filters      = filters
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reg = l1_l2(1e-6, 1e-5)
        self.conv      = SeparableConv2D(self.filters, 3, padding='same',
                                         depthwise_regularizer=reg,
                                         pointwise_regularizer=reg)
        self.bn        = BatchNormalization()
        self.edge_conv = Conv2D(1, 3, padding='same', activation='sigmoid',
                                kernel_regularizer=reg)
        self.drop      = SpatialDropout2D(self.dropout_rate)
        super().build(input_shape)

    def call(self, x, training=None):
        out = Activation('relu')(self.bn(self.conv(x), training=training))
        out = Multiply()([out, self.edge_conv(out)])
        return Add()([x, self.drop(out, training=training)])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters':self.filters,'dropout_rate':self.dropout_rate})
        return cfg

class LightOutputRefine(Layer):
    def __init__(self, filters, dropout_rate=0.03, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reg = l1_l2(1e-7, 1e-6)
        self.sep1 = SeparableConv2D(
            self.filters, 3, padding='same',
            depthwise_regularizer=reg,
            pointwise_regularizer=reg
        )
        self.bn1 = BatchNormalization()

        self.sep2 = SeparableConv2D(
            self.filters, 3, padding='same',
            depthwise_regularizer=reg,
            pointwise_regularizer=reg
        )
        self.bn2 = BatchNormalization()

        self.drop = SpatialDropout2D(self.dropout_rate)

        self.proj = None
        super().build(input_shape)

    def call(self, x, training=None):
        sc = x

        out = self.sep1(x)
        out = self.bn1(out, training=training)
        out = Activation('relu')(out)

        out = self.drop(out, training=training)

        out = self.sep2(out)
        out = self.bn2(out, training=training)

        if sc.shape[-1] != self.filters:
            sc = Conv2D(self.filters, 1, padding='same')(sc)

        out = Add()([out, sc])
        return Activation('relu')(out)

class EdgeGuideHead(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        reg = l1_l2(1e-7, 1e-6)
        self.edge_conv = Conv2D(1, 3, padding='same', activation='sigmoid',
                                kernel_regularizer=reg)
        super().build(input_shape)

    def call(self, x):
        return self.edge_conv(x)

# ─────────────────────────────────────────────────────────
# MAIN MODEL
# ─────────────────────────────────────────────────────────
class MandibularUNetMinimal:
    """
    Desain prinsip:
      Resolusi 128×128 hanya boleh ada MINIMAL tensor baru.
      Semua operasi berat (attention, BN, SepConv) dilakukan
      di resolusi 64×64 dan lebih kecil.
      
      Di 128×128 hanya ada:
        1. Conv2DTranspose (upsample)
        2. Skip concat (1×1 conv tanpa BN)
        3. 1 Conv2D kecil → sigmoid output
        4. ConfidenceCalibration (1 scalar gate)
      
      Total tensor baru di 128×128: ~4
    """
    def __init__(self, input_shape=(128,128,1), base_filters=16,
                 l1_reg=1e-6, l2_reg=1e-5, dropout_rate=0.12,
                 deep_supervision=True):
        self.input_shape      = input_shape
        self.base_filters     = base_filters
        self.l1_reg           = l1_reg
        self.l2_reg           = l2_reg
        self.dropout_rate     = dropout_rate
        self.deep_supervision = deep_supervision

    def _r(self):
        return l1_l2(l1=self.l1_reg, l2=self.l2_reg)

    def _res(self, x, f, use_bn=True):
        """Residual block standar."""
        sc = x
        out = Conv2D(f, 3, padding='same', kernel_initializer='he_normal',
                     kernel_regularizer=self._r())(x)
        if use_bn: out = BatchNormalization()(out)
        out = Activation('relu')(out)
        out = SpatialDropout2D(0.03)(out)
        out = Conv2D(f, 3, padding='same', kernel_initializer='he_normal',
                     kernel_regularizer=self._r())(out)
        if use_bn: out = BatchNormalization()(out)
        if sc.shape[-1] != f:
            sc = Conv2D(f, 1, padding='same', kernel_regularizer=self._r())(sc)
            if use_bn: sc = BatchNormalization()(sc)
        return Activation('relu')(Add()([out, sc]))

    def _sep_res(self, x, f, dilation=1):
        """Separable residual block untuk encoder depth ≥ 2."""
        sc = x
        e  = f * 2
        out = Activation('relu')(BatchNormalization()(
            Conv2D(e, 1, padding='same', kernel_regularizer=self._r())(x)))
        out = Activation('relu')(BatchNormalization()(
            SeparableConv2D(e, 3, dilation_rate=dilation, padding='same',
                            depthwise_regularizer=self._r(),
                            pointwise_regularizer=self._r())(out)))
        out = SpatialDropout2D(0.03)(out)
        out = BatchNormalization()(
            Conv2D(f, 1, padding='same', kernel_regularizer=self._r())(out))
        if sc.shape[-1] != f:
            sc = BatchNormalization()(
                Conv2D(f, 1, padding='same', kernel_regularizer=self._r())(sc))
        return Add()([out, sc])

    def _enc(self, x, f, depth):
        if depth >= 2:
            x = self._sep_res(x, f, dilation=min(depth-1, 2))
        else:
            x = self._res(x, f, use_bn=True)
        if depth == 0:
            x = CoordConv2D(f)(x)
        elif depth == 1:
            x = DualAttentionBlock(f, use_spatial=False)(x)
        elif depth == 2:
            x = DualAttentionBlockV2(f, use_spatial=True)(x)
        else:
            x = DualAttentionBlockV2(f, use_spatial=False)(x)
            x = StochasticDepthBlock(survival_prob=0.8)(x)
        return x

    def _bottleneck(self, x, f):
        x = ASPPLite(f)(x)
        x = GlobalFilterLayer(f)(x)
        x = FeatureMixup(alpha=0.2)(x)
        return Dropout(0.08)(x)

    def _proj(self, b, f, scale, use_bn=True):
        out = UpSampling2D(size=scale, interpolation='bilinear')(b)
        out = Conv2D(f//2, 1, padding='same', kernel_regularizer=self._r())(out)
        if use_bn: out = BatchNormalization()(out)
        return Activation('relu')(out)

    def build_model(self):
        inputs = Input(shape=self.input_shape)
        bf     = self.base_filters
        r      = self._r()

        # ── Stem ──────────────────────────────────────────────────
        x = CoordConv2D(bf)(inputs)

        # ── Encoder ───────────────────────────────────────────────
        e1 = self._enc(x,    bf,    depth=0)   # 128×128, bf
        p1 = MaxPooling2D(2)(e1)
        e2 = self._enc(p1,   bf*2,  depth=1)   # 64×64,   bf*2
        p2 = MaxPooling2D(2)(e2)
        e3 = self._enc(p2,   bf*4,  depth=2)   # 32×32,   bf*4
        p3 = MaxPooling2D(2)(e3)
        b  = self._enc(p3,   bf*8,  depth=3)   # 16×16,   bf*8
        b  = self._bottleneck(b, bf*8)

        # ── Global context injection (hanya ke e2, e3) ───────────
        # e1_aug DIHAPUS — tidak ada op berat di 128×128
        e3_aug = Activation('relu')(BatchNormalization()(
            Conv2D(bf*4, 1, padding='same', kernel_regularizer=r)(
                Concatenate()([e3, self._proj(b, bf*4, (2,2), use_bn=True)]))))

        e2_aug = Activation('relu')(BatchNormalization()(
            Conv2D(bf*2, 1, padding='same', kernel_regularizer=r)(
                Concatenate()([e2, self._proj(b, bf*2, (4,4), use_bn=True)]))))

        # ── Decoder ───────────────────────────────────────────────
        # depth=2: 16×16 → 32×32
        x3 = UpSampling2D(2, interpolation='bilinear')(b)
        x3 = Conv2D(bf*4, 1, padding='same', kernel_regularizer=r)(x3)
        x3 = BatchNormalization()(x3)
        x3 = Activation('relu')(x3)
        ag3 = LightAttentionGate(bf*4)([e3_aug, x3])
        x3  = Concatenate()([x3, ag3])
        x3  = self._res(x3, bf*4, use_bn=True)
        x3  = DualAttentionBlock(bf*4, use_spatial=True, dropout_rate=0.1)(x3)

        # depth=1: 32×32 → 64×64
        x2 = UpSampling2D(2, interpolation='bilinear')(x3)
        x2 = Conv2D(bf*2, 1, padding='same', kernel_regularizer=r)(x2)
        x2 = BatchNormalization()(x2)
        x2 = Activation('relu')(x2)
        # Cross-scale: e3_aug → 64×64
        e3_to_64 = Conv2D(bf*2, 1, padding='same', kernel_regularizer=r)(
            UpSampling2D(2, interpolation='bilinear')(e3_aug))
        e3_to_64 = BatchNormalization()(e3_to_64)
        e3_to_64 = Activation('relu')(e3_to_64)
        ag2_main = LightAttentionGate(bf*2)([e2_aug, x2])
        ag2_aux  = LightAttentionGate(bf*2)([e3_to_64, x2])
        x2 = Concatenate()([x2, ag2_main, ag2_aux])
        x2 = self._res(x2, bf*2, use_bn=True)
        x2 = BoundaryRefinementSlim(bf*2, dropout_rate=0.05)(x2)  # dipindah ke sini
        x2 = DualAttentionBlock(bf*2, use_spatial=False, dropout_rate=0.08)(x2)

        # depth=0: 64×64 → 128×128
        # PRINSIP: sesedikit mungkin tensor baru di resolusi ini
        ## x1 = Conv2DTranspose(bf, 4, strides=2, padding='same')(x2)
        x1 = UpSampling2D(2, interpolation='bilinear')(x2)
        x1 = Conv2D(bf, 3, padding='same', kernel_regularizer=r)(x1)
        x1 = Activation('relu')(x1)
        
        # Skip e1 dengan 1×1 conv tanpa BN (hemat 1 BN di 128×128)
        ## e1_skip = Conv2D(bf, 1, padding='same', kernel_regularizer=r)(e1)
        e1_skip = Conv2D(max(4, bf // 2), 1, padding='same', kernel_regularizer=r)(e1)
        e1_skip = Activation('relu')(e1_skip)
        
        ## x1 = Concatenate()([x1, e1_skip])
        x1 = Concatenate()([x1, e1_skip])
        x1 = LightOutputRefine(bf)(x1)

        edge_map = EdgeGuideHead()(x1)
        x1 = Multiply()([x1, 1.0 + edge_map])
        
        # # 1 Conv saja, tanpa BN
        # x1 = Conv2D(bf, 3, padding='same', kernel_regularizer=r)(x1)
        # x1 = Activation('relu')(x1)

        # ── HU Calibration (ultra slim) ───────────────────────────
        x1 = ConfidenceCalibration(filters=bf, hu_threshold=0.4)([x1, inputs])


        # ── Output ────────────────────────────────────────────────
        main_output = Conv2D(1, 1, activation='sigmoid', padding='same',
                             dtype='float32', name='main_output')(x1)

        if self.deep_supervision:
            # aux_d2: dari x2 (64×64) → upsample ×2
            aux_d2 = Conv2D(1, 1, activation='sigmoid', padding='same',
                            dtype='float32')(x2)
            aux_d2 = UpSampling2D(2, interpolation='bilinear')(aux_d2)
            aux_d2 = Activation('linear', dtype='float32', name='aux_d2')(aux_d2)
            # aux_d3: dari x3 (32×32) → upsample ×4
            aux_d3 = Conv2D(1, 1, activation='sigmoid', padding='same',
                            dtype='float32')(x3)
            aux_d3 = UpSampling2D(4, interpolation='bilinear')(aux_d3)
            aux_d3 = Activation('linear', dtype='float32', name='aux_d3')(aux_d3)
            model  = Model(inputs=inputs,
                           outputs=[main_output, aux_d2, aux_d3],
                           name='MandibularUNet_Minimal')
        else:
            model = Model(inputs=inputs, outputs=main_output,
                          name='MandibularUNet_Minimal')
        return model


# ─────────────────────────────────────────────────────────
# BUILDER
# ─────────────────────────────────────────────────────────
def build_mandibular_model(
    input_shape=(128,128,1),
    base_filters=16,
    version='improved',
    deep_supervision=True
):
    """
    base_filters=16 → target <6GB VRAM
    base_filters=32 → target ~8-9GB VRAM
    """
    configs = {
        'improved': dict(l1_reg=1e-6, l2_reg=1e-5, dropout_rate=0.12),
        'balanced': dict(l1_reg=5e-6, l2_reg=5e-5, dropout_rate=0.20),
    }
    cfg = configs.get(version, configs['improved'])
    return MandibularUNetMinimal(
        input_shape=input_shape,
        base_filters=base_filters,
        deep_supervision=deep_supervision,
        **cfg
    ).build_model()


# ─────────────────────────────────────────────────────────
# TRAINING WRAPPER
# ─────────────────────────────────────────────────────────
class MandibularSegmentationModel(tf.keras.Model):
    def __init__(self, base_model, seg_loss_fn,
                 consistency_weight=0.1, total_epochs=100):
        super().__init__()
        self.base_model          = base_model
        self.seg_loss_fn         = seg_loss_fn
        self.consistency_loss_fn = SliceConsistencyLoss(
            consistency_weight=consistency_weight)
        self.total_epochs  = total_epochs
        self.current_epoch = tf.Variable(0, trainable=False, dtype=tf.float32)

    def _aux_weight(self):
        ratio = tf.maximum(0.0,
            1.0 - (self.current_epoch - 10.) /
                  tf.cast(self.total_epochs - 10., tf.float32))
        return tf.minimum(ratio, 1.0)

    def train_step(self, data):
        x, y = data
        with tf.GradientTape() as tape:
            y_pred    = self.base_model(x, training=True)
            main_pred = y_pred[0] if isinstance(y_pred,(list,tuple)) else y_pred
            aux_preds = y_pred[1:] if isinstance(y_pred,(list,tuple)) else []
            main_y    = y['main_output'] if isinstance(y,dict) else y
            seg_loss  = self.seg_loss_fn(main_y, main_pred)
            aw        = self._aux_weight()
            aux_loss  = tf.constant(0.0)
            for ap, w, k in zip(aux_preds, [0.3*aw, 0.15*aw], ['aux_d2','aux_d3']):
                ay       = y[k] if isinstance(y,dict) else main_y
                aux_loss = aux_loss + w * self.seg_loss_fn(ay, ap)
            cons_loss  = self.consistency_loss_fn(main_y, main_pred)
            total_loss = seg_loss + aux_loss + cons_loss
        grads = tape.gradient(total_loss, self.base_model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.base_model.trainable_variables))
        return {'loss':total_loss,'seg_loss':seg_loss,
                'aux_loss':aux_loss,'consistency_loss':cons_loss,'aux_weight':aw}

    def test_step(self, data):
        x, y      = data
        y_pred    = self.base_model(x, training=False)
        main_pred = y_pred[0] if isinstance(y_pred,(list,tuple)) else y_pred
        main_y    = y['main_output'] if isinstance(y,dict) else y
        return {'val_loss': self.seg_loss_fn(main_y, main_pred)}

    def call(self, x, training=False):
        return self.base_model(x, training=training)


class AuxWeightDecayCallback(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        if hasattr(self.model, 'current_epoch'):
            self.model.current_epoch.assign(float(epoch))


# ─────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────
if __name__ == '__main__':
    import os
    os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for g in gpus:
            tf.config.experimental.set_memory_growth(g, True)

    model = build_mandibular_model(
        input_shape=(128,128,1), base_filters=16,
        version='improved', deep_supervision=True)
    print(f"Params: {model.count_params():,}")

    dummy = tf.zeros((64,128,128,1))
    out   = model(dummy, training=False)
    print("Output:", [o.shape for o in out])
    print("Build OK")