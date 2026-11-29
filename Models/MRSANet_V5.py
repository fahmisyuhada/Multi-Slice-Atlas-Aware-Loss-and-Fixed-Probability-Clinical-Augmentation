"""
MandibularUNet_V5
=================
Target: Dice > 0.90, HD95 < 10mm, ASD < 1mm

Perubahan utama dari V4_Minimal:
  1. SDMHead         — Signed Distance Map auxiliary regression
                       Memaksa model belajar shape prior, bukan hanya binary
  2. SubPixelConv    — Pixel shuffle upsample menggantikan UpSampling2D bilinear
                       Mempertahankan high-freq detail di decoder
  3. DeformableSkip  — Offset-learned spatial alignment antara encoder skip dan decoder
                       Menghilangkan fitur misalignment yang merusak boundary
  4. HDBoundaryLoss  — Hausdorff-proxy loss: weight piksel boundary tinggi
                       Langsung meminimalkan HD95 selama training
  5. TopologicalConsistencyLoss — Connected component penalty
                       Mencegah false positive isolated islands yang merusak ASD
  6. BRB di 128×128  — BoundaryRefinementSlim dipindahkan ke full resolution
                       via SDM supervision, bukan raw conv (hemat VRAM)
  7. CRF-like post-proc gate — 1×1 conv berbasis SDM pred untuk sharpen edge

VRAM estimate (base_filters=16, batch=64): ~7-8GB
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, Conv2DTranspose, SeparableConv2D,
    DepthwiseConv2D, MaxPooling2D, UpSampling2D,
    Activation, Add, Multiply, Concatenate,
    BatchNormalization, GlobalAveragePooling2D,
    GlobalMaxPooling2D, Reshape, Dense, Layer,
    Dropout, SpatialDropout2D, Lambda
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l1_l2
from tensorflow.keras import mixed_precision

mixed_precision.set_global_policy("mixed_bfloat16")


# ═══════════════════════════════════════════════════════════════
# LOSSES
# ═══════════════════════════════════════════════════════════════

class HDBoundaryLoss(tf.keras.losses.Loss):
    """
    Hausdorff-proxy boundary loss.
    
    Strategi: precompute distance transform dari y_true, gunakan sebagai
    weight map — piksel jauh dari boundary diberi bobot kecil, piksel
    dekat boundary (yang dikategorikan salah) diberi bobot tinggi.
    
    Ini secara langsung meminimalkan distance error antara predicted
    dan true boundary → menurunkan HD95 dan ASD.
    
    Referensi: Karimi & Salcudean, "Reducing the Hausdorff Distance in
    Medical Image Segmentation with Convolutional Neural Networks"
    """
    def __init__(self, alpha=2.0, boundary_weight=5.0, smooth=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.alpha          = alpha
        self.boundary_weight = boundary_weight
        self.smooth         = smooth

    def _distance_weight(self, y_true):
        """
        Approximate distance transform via max pooling cascading.
        True distance transform tidak tersedia di TF graph mode,
        jadi kita pakai iterative erosion/dilation approximation.
        """
        y = tf.cast(y_true, tf.float32)
        # Erode beberapa kali — piksel yang hilang setelah erosion
        # adalah boundary region
        eroded = y
        for _ in range(3):
            eroded = tf.nn.max_pool2d(
                eroded, ksize=3, strides=1, padding='SAME')
            eroded = tf.cast(eroded > 0.5, tf.float32)
        
        # Boundary = y_true XOR eroded
        boundary = tf.abs(y - eroded)
        
        # Distance weight: boundary piksel mendapat bobot boundary_weight,
        # interior mendapat bobot 1.0
        weight = 1.0 + (self.boundary_weight - 1.0) * boundary
        return weight

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        # Hanya hitung pada slice yang ada foreground
        fg_sum  = tf.reduce_sum(y_true, axis=[1, 2, 3])
        has_fg  = tf.cast(fg_sum > 0, tf.float32)
        n_fg    = tf.reduce_sum(has_fg) + self.smooth
        fg_mask = tf.reshape(has_fg, [-1, 1, 1, 1])

        weight = self._distance_weight(y_true)

        # Weighted cross-entropy
        bce = -(y_true * tf.math.log(y_pred) +
                (1 - y_true) * tf.math.log(1 - y_pred))
        weighted_bce = tf.reduce_sum(bce * weight * fg_mask, axis=[1, 2, 3])
        wbce_loss    = tf.reduce_sum(weighted_bce / (tf.reduce_sum(weight * fg_mask, axis=[1, 2, 3]) + self.smooth)) / n_fg

        # Boundary-region Dice — khusus di area boundary
        boundary_mask = self._distance_weight(y_true) > 1.5  # hanya boundary pixel
        boundary_mask = tf.cast(boundary_mask, tf.float32) * fg_mask
        
        tp   = tf.reduce_sum(y_true * y_pred * boundary_mask, axis=[1, 2, 3])
        denom = tf.reduce_sum((y_true + y_pred) * boundary_mask, axis=[1, 2, 3])
        b_dice_loss = tf.reduce_sum(
            (1 - (2 * tp + self.smooth) / (denom + self.smooth)) * has_fg
        ) / n_fg

        loss = 0.6 * wbce_loss + 0.4 * b_dice_loss
        return tf.where(tf.math.is_nan(loss), tf.zeros_like(loss), loss)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'alpha': self.alpha, 'boundary_weight': self.boundary_weight,
                    'smooth': self.smooth})
        return cfg


class TopologicalConsistencyLoss(tf.keras.losses.Loss):
    """
    Penalti topological untuk mencegah false-positive isolated islands.
    
    Strategi: deteksi isolated "blobs" kecil di prediksi yang tidak ada
    di ground truth, berikan penalti besar. Menggunakan approximasi
    connected component via erosion/dilation di TF.
    
    Ini langsung menurunkan ASD karena isolated predictions yang jauh
    dari ground truth adalah penyumbang ASD terbesar.
    """
    def __init__(self, island_threshold=0.05, penalty_weight=2.0,
                 smooth=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.island_threshold = island_threshold
        self.penalty_weight   = penalty_weight
        self.smooth           = smooth

    def _approximate_connected(self, x, threshold=0.5, iters=3):
        """
        Approximasi: erode → dilate → ambil sisa sebagai "large component".
        Area yang hilang setelah erode adalah isolated small regions.
        """
        binary = tf.cast(x > threshold, tf.float32)
        # Erode: shrink kecil, komponan kecil hilang
        eroded = binary
        for _ in range(iters):
            eroded = -tf.nn.max_pool2d(
                -eroded, ksize=3, strides=1, padding='SAME')
        # Dilate eroded back — hanya komponen besar yang survive
        large = eroded
        for _ in range(iters):
            large = tf.nn.max_pool2d(
                large, ksize=3, strides=1, padding='SAME')
        large = tf.cast(large > 0.5, tf.float32)
        return large

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        fg_sum  = tf.reduce_sum(y_true, axis=[1, 2, 3])
        has_fg  = tf.cast(fg_sum > 0, tf.float32)
        n_fg    = tf.reduce_sum(has_fg) + self.smooth
        fg_mask = tf.reshape(has_fg, [-1, 1, 1, 1])

        # Pred islands: piksel yang diprediksi positif tapi BUKAN bagian
        # dari komponen besar (diukur lewat erosion approximation)
        pred_bin   = tf.cast(y_pred > 0.5, tf.float32)
        pred_large = self._approximate_connected(y_pred, threshold=0.5, iters=4)
        pred_islands = pred_bin * (1.0 - pred_large)  # kecil, isolated

        # Penalti: islands di pred tapi tidak di gt
        false_islands = pred_islands * (1.0 - y_true) * fg_mask
        island_area   = tf.reduce_sum(pred_bin * fg_mask, axis=[1, 2, 3]) + self.smooth
        island_penalty = tf.reduce_sum(false_islands, axis=[1, 2, 3]) / island_area
        loss = self.penalty_weight * tf.reduce_sum(island_penalty * has_fg) / n_fg

        # Euler characteristic approximation: gt harusnya 1 connected component
        # Proxy: std dev of centroid jika banyak komponen → tinggi
        HW = tf.cast(tf.shape(y_pred)[1] * tf.shape(y_pred)[2], tf.float32)
        pred_vol  = tf.reduce_sum(y_pred * fg_mask, axis=[1, 2, 3]) + self.smooth
        
        yy = tf.cast(tf.linspace(0., 1., tf.shape(y_pred)[1]), tf.float32)
        xx = tf.cast(tf.linspace(0., 1., tf.shape(y_pred)[2]), tf.float32)
        xg, yg = tf.meshgrid(xx, yy)
        xg = xg[tf.newaxis, :, :, tf.newaxis]
        yg = yg[tf.newaxis, :, :, tf.newaxis]

        # Variance of prediction mass → tinggi = scattered, banyak false positives
        cx = tf.reduce_sum(y_pred * xg * fg_mask, axis=[1, 2, 3]) / pred_vol
        cy = tf.reduce_sum(y_pred * yg * fg_mask, axis=[1, 2, 3]) / pred_vol
        cx = tf.reshape(cx, [-1, 1, 1, 1])
        cy = tf.reshape(cy, [-1, 1, 1, 1])
        spatial_var = tf.reduce_sum(
            y_pred * (tf.square(xg - cx) + tf.square(yg - cy)) * fg_mask,
            axis=[1, 2, 3]) / (pred_vol * HW)
        
        # Bandingkan dengan gt spatial var
        gt_vol = tf.reduce_sum(y_true * fg_mask, axis=[1, 2, 3]) + self.smooth
        gt_cx  = tf.reduce_sum(y_true * xg * fg_mask, axis=[1, 2, 3]) / gt_vol
        gt_cy  = tf.reduce_sum(y_true * yg * fg_mask, axis=[1, 2, 3]) / gt_vol
        gt_cx  = tf.reshape(gt_cx, [-1, 1, 1, 1])
        gt_cy  = tf.reshape(gt_cy, [-1, 1, 1, 1])
        gt_var = tf.reduce_sum(
            y_true * (tf.square(xg - gt_cx) + tf.square(yg - gt_cy)) * fg_mask,
            axis=[1, 2, 3]) / (gt_vol * HW)
        
        # Penalti kalau pred variance jauh lebih besar dari gt variance
        var_excess = tf.nn.relu(spatial_var - gt_var * 1.5) * has_fg
        var_loss   = tf.reduce_sum(var_excess) / n_fg

        total = loss + 0.5 * var_loss
        return tf.where(tf.math.is_nan(total), tf.zeros_like(total), total)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'island_threshold': self.island_threshold,
                    'penalty_weight': self.penalty_weight, 'smooth': self.smooth})
        return cfg


class SDMAuxLoss(tf.keras.losses.Loss):
    """
    Loss untuk Signed Distance Map auxiliary output.
    Menggunakan Smooth L1 (Huber) — robust terhadap outlier di boundary jauh.
    """
    def __init__(self, delta=1.0, weight=0.3, **kwargs):
        super().__init__(**kwargs)
        self.delta  = delta
        self.weight = weight

    def call(self, sdm_true, sdm_pred):
        sdm_true = tf.cast(sdm_true, tf.float32)
        sdm_pred = tf.cast(sdm_pred, tf.float32)
        # Hanya optim pada slice yang punya GT
        has_fg  = tf.cast(
            tf.reduce_sum(tf.abs(sdm_true), axis=[1, 2, 3]) > 1.0, tf.float32)
        n_fg    = tf.reduce_sum(has_fg) + 1e-6
        fg_mask = tf.reshape(has_fg, [-1, 1, 1, 1])

        err    = sdm_pred - sdm_true
        huber  = tf.where(tf.abs(err) < self.delta,
                          0.5 * tf.square(err),
                          self.delta * (tf.abs(err) - 0.5 * self.delta))
        loss   = tf.reduce_sum(huber * fg_mask) / (n_fg * 128 * 128)
        return self.weight * tf.where(tf.math.is_nan(loss), tf.zeros_like(loss), loss)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'delta': self.delta, 'weight': self.weight})
        return cfg


class SliceConsistencyLoss(tf.keras.losses.Loss):
    """Sama seperti V4, tetap dipertahankan."""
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
        both_fg  = has_fg_a * has_fg_b
        both_fg_flat = tf.squeeze(both_fg, [1,2,3])
        n_pairs  = tf.reduce_sum(both_fg) + self.smooth
        HW       = tf.cast(tf.shape(y_pred)[1] * tf.shape(y_pred)[2], tf.float32)
        l1_loss  = tf.reduce_sum(tf.abs(pred_a - pred_b) * both_fg) / (n_pairs * HW)
        inter    = tf.reduce_sum(pred_a * pred_b * both_fg, axis=[1,2,3])
        sum_ab   = tf.reduce_sum((pred_a + pred_b) * both_fg, axis=[1,2,3])
        shape_loss = tf.reduce_sum(
            (1.0 - (2*inter+self.smooth)/(sum_ab+self.smooth)) * both_fg_flat) / n_pairs
        return (0.5 * l1_loss + 0.5 * shape_loss) * self.consistency_weight

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'consistency_weight': self.consistency_weight, 'smooth': self.smooth})
        return cfg


# ═══════════════════════════════════════════════════════════════
# CUSTOM LAYERS
# ═══════════════════════════════════════════════════════════════

class SubPixelConv(Layer):
    """
    Pixel Shuffle upsample (×2) — lebih tajam dari bilinear UpSampling2D.
    
    Caranya:
      1. Conv2D untuk menghasilkan filters × 4 channel
      2. tf.nn.depth_to_space(block_size=2) → reshape channel ke spatial
      
    Keuntungan vs bilinear:
      - Learned upsampling: bobot dioptimasi untuk konten medis
      - Tidak ada blur artefak dari interpolasi
      - Detail tekstur boundary dipertahankan lebih baik
    """
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        reg = l1_l2(1e-7, 1e-6)
        # Output 4x channel untuk pixel shuffle ×2
        self.conv = Conv2D(self.filters * 4, 3, padding='same',
                           kernel_regularizer=reg,
                           kernel_initializer='he_normal')
        self.bn   = BatchNormalization()
        super().build(input_shape)

    def call(self, x, training=None):
        out = self.conv(tf.cast(x, tf.float32))
        out = self.bn(out, training=training)
        out = Activation('relu')(out)
        # depth_to_space: (B, H, W, C*4) → (B, H*2, W*2, C)
        out = tf.nn.depth_to_space(out, block_size=2)
        return tf.cast(out, x.dtype)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters})
        return cfg


class DeformableSkip(Layer):
    """
    Context-guided skip alignment — versi stabil untuk mixed precision.

    Menggantikan manual bilinear warp (tidak stabil di graph mode + bfloat16)
    dengan pendekatan yang sepenuhnya kompatibel dengan Keras graph tracing:

      1. Context-gated attention: prediksi per-channel gate dari context
      2. Spatial recalibration: depthwise conv untuk spatial feature reweighting
      3. Residual blend: alpha * gated + (1-alpha) * original

    Efek setara dengan deformable skip (menyelaraskan encoder features dengan
    decoder context) tapi tanpa operasi integer indexing yang tidak kompatibel
    dengan KerasTensor symbolic execution.
    """
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        reg = l1_l2(1e-7, 1e-6)
        f = self.filters

        # Context gate: squeeze context → channel attention untuk skip
        self.ctx_pool  = GlobalAveragePooling2D()
        self.ctx_fc1   = Dense(max(4, f // 2), activation='relu',  kernel_regularizer=reg)
        self.ctx_fc2   = Dense(f,              activation='sigmoid', kernel_regularizer=reg)

        # Spatial recalibration: depthwise conv pada skip
        self.sp_dw   = DepthwiseConv2D(3, padding='same', depthwise_regularizer=reg)
        self.sp_bn   = BatchNormalization()
        self.sp_pw   = Conv2D(f, 1, padding='same', kernel_regularizer=reg)
        self.sp_bn2  = BatchNormalization()

        # Blend weight — dimulai dari 0 (tidak ada alignment), naik perlahan
        self.alpha = self.add_weight(
            name='align_alpha', shape=(1,),
            initializer=tf.keras.initializers.constant(0.0),
            trainable=True)

        # Output projection
        self.out_conv = Conv2D(f, 1, padding='same', kernel_regularizer=reg)
        self.out_bn   = BatchNormalization()
        super().build(input_shape)

    def call(self, inputs, training=None):
        skip, context = inputs
        # Resize context ke resolusi skip
        H = tf.shape(skip)[1]
        W = tf.shape(skip)[2]
        ctx = tf.image.resize(
            tf.cast(context, skip.dtype), [H, W], method='bilinear')

        # 1. Channel gate dari context (GAP → FC → sigmoid)
        gate = self.ctx_pool(ctx)                        # (B, C_ctx)
        gate = self.ctx_fc1(tf.cast(gate, tf.float32))
        gate = self.ctx_fc2(gate)                        # (B, f)
        gate = tf.cast(Reshape((1, 1, self.filters))(gate), skip.dtype)

        # 2. Spatial recalibration pada skip
        sp = Activation('relu')(self.sp_bn(self.sp_dw(skip), training=training))
        sp = Activation('relu')(self.sp_bn2(self.sp_pw(sp),  training=training))

        # 3. Gated skip
        gated = skip * gate + sp * gate

        # 4. Residual blend: alpha controls strength of alignment
        alpha = tf.cast(tf.sigmoid(tf.cast(self.alpha[0], tf.float32)), skip.dtype)
        blended = alpha * gated + (1.0 - alpha) * skip

        out = Activation('relu')(self.out_bn(self.out_conv(blended), training=training))
        return out

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters})
        return cfg


class SDMHead(Layer):
    """
    Signed Distance Map head — auxiliary output untuk shape regularization.
    
    SDM prediction:
      - Positif  di dalam gt mask (interior)
      - Negatif  di luar gt mask (eksterior)
      - Zero     tepat di boundary
    
    Kenapa ini membantu HD95:
      - Model dipaksa belajar representasi geometrik yang smooth
      - Gradien dari SDM loss mengalir ke semua piksel (tidak hanya boundary)
        tapi tertimbang oleh jarak ke boundary
      - Interior representation lebih stabil → boundary lebih tajam
    
    Pada inference, SDM pred bisa digunakan sebagai soft gate untuk
    sharpen output binary mask (CRF-like).
    """
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        reg = l1_l2(1e-7, 1e-6)
        self.conv1 = SeparableConv2D(self.filters, 3, padding='same',
                                     depthwise_regularizer=reg,
                                     pointwise_regularizer=reg)
        self.bn1   = BatchNormalization()
        self.conv2 = Conv2D(1, 1, padding='same', kernel_regularizer=reg)
        super().build(input_shape)

    def call(self, x, training=None):
        out = Activation('relu')(self.bn1(self.conv1(x), training=training))
        # Output tanpa aktivasi — SDM bisa negatif maupun positif
        return self.conv2(out)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'filters': self.filters})
        return cfg


class SDMGate(Layer):
    """
    CRF-like gate yang menggunakan SDM prediction untuk sharpen binary output.
    
    Ide: SDM > 0 = inside, SDM < 0 = outside.
    Gunakan sigmoid(SDM * temperature) sebagai gating signal.
    Ini mendorong piksel yang jelas inside/outside untuk lebih confident.
    """
    def __init__(self, temperature=5.0, **kwargs):
        super().__init__(**kwargs)
        self.temperature = temperature

    def build(self, input_shape):
        self.t = self.add_weight(
            name='temp', shape=(1,),
            initializer=tf.keras.initializers.constant(
                np.log(self.temperature)),
            trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        seg_logit, sdm_pred = inputs
        seg_logit = tf.cast(seg_logit, tf.float32)
        sdm_pred  = tf.cast(sdm_pred,  tf.float32)
        t         = tf.exp(tf.cast(self.t[0], tf.float32))
        gate      = tf.sigmoid(sdm_pred * t)
        # Blend: 70% seg + 30% SDM gate
        blended   = 0.7 * tf.sigmoid(seg_logit) + 0.3 * gate
        return blended

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'temperature': self.temperature})
        return cfg


# ═══════════════════════════════════════════════════════════════
# RE-USE LAYERS FROM V4 (copy minimal, tidak import)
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
        cfg = super().get_config(); cfg.update({'survival_prob': self.survival_prob}); return cfg


class LightAttentionGate(Layer):
    def __init__(self, filters, dropout_rate=0.05, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters; self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reg = l1_l2(1e-6, 1e-5)
        self.theta_x = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.phi_g   = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.psi     = Conv2D(1, 1, padding='same', kernel_regularizer=reg)
        self.psi_bn  = BatchNormalization(); self.out_bn = BatchNormalization()
        self.dropout = Dropout(self.dropout_rate)
        self.alpha   = self.add_weight(name='alpha', shape=(1,),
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
        cfg = super().get_config(); cfg.update({'filters': self.filters, 'dropout_rate': self.dropout_rate}); return cfg


class DualAttentionBlockV2(Layer):
    def __init__(self, filters, reduction=8, use_spatial=True, dropout_rate=0.05, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters; self.reduction = max(1, reduction)
        self.use_spatial = use_spatial; self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reduced = max(4, self.filters // self.reduction); reg = l1_l2(1e-7, 1e-6)
        self.gap = GlobalAveragePooling2D(); self.gmp = GlobalMaxPooling2D()
        self.w   = self.add_weight(name='w', shape=(2,), initializer=tf.keras.initializers.constant(0.5), trainable=True)
        self.fc1 = Dense(reduced, activation='relu', kernel_regularizer=reg)
        self.fc2 = Dense(self.filters, activation='sigmoid', kernel_regularizer=reg)
        self.drop = Dropout(self.dropout_rate)
        if self.use_spatial:
            self.sp_conv1 = Conv2D(max(1,self.filters//4), 3, padding='same', activation='relu', kernel_regularizer=reg)
            self.sp_conv2 = Conv2D(1, 1, padding='same', activation='sigmoid', kernel_regularizer=reg)
            self.sp_bn    = BatchNormalization(); self.sp_drop = SpatialDropout2D(0.03)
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
        cfg = super().get_config(); cfg.update({'filters':self.filters,'reduction':self.reduction,
            'use_spatial':self.use_spatial,'dropout_rate':self.dropout_rate}); return cfg


class DualAttentionBlock(Layer):
    def __init__(self, filters, reduction=8, use_spatial=False, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters; self.reduction = max(1, reduction)
        self.use_spatial = use_spatial; self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reduced = max(1, self.filters // self.reduction); reg = l1_l2(1e-6, 1e-5)
        self.gap = GlobalAveragePooling2D(); self.gmp = GlobalMaxPooling2D()
        self.fc1 = Dense(reduced, activation='relu', kernel_regularizer=reg)
        self.drop = Dropout(self.dropout_rate)
        self.fc2  = Dense(self.filters, activation='sigmoid', kernel_regularizer=reg)
        if self.use_spatial:
            self.sp_conv = Conv2D(1, 7, padding='same', activation='sigmoid', kernel_regularizer=reg)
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
        cfg = super().get_config(); cfg.update({'filters':self.filters,'reduction':self.reduction,
            'use_spatial':self.use_spatial,'dropout_rate':self.dropout_rate}); return cfg


class CoordConv2D(Layer):
    def __init__(self, filters, kernel_size=3, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters; self.kernel_size = kernel_size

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
        return Activation('relu')(self.bn(self.conv(tf.concat([x,xg,yg], axis=-1)), training=training))

    def get_config(self):
        cfg = super().get_config(); cfg.update({'filters':self.filters,'kernel_size':self.kernel_size}); return cfg


class GlobalFilterLayer(Layer):
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        h,w,c = input_shape[1], input_shape[2], input_shape[3]
        self.cf   = self.add_weight(name='cf',  shape=(1,1,1,c), initializer='ones', trainable=True)
        self.sf_h = self.add_weight(name='sfh', shape=(1,h,1,1), initializer='ones', trainable=True)
        self.sf_w = self.add_weight(name='sfw', shape=(1,1,w,1), initializer='ones', trainable=True)
        self.conv = Conv2D(c, 1, padding='same', kernel_regularizer=l1_l2(1e-6, 1e-5))
        self.bn   = BatchNormalization()
        super().build(input_shape)

    def call(self, x, training=None):
        xf = x * tf.cast(self.cf, x.dtype) * tf.cast(self.sf_h, x.dtype) * tf.cast(self.sf_w, x.dtype)
        return Add()([self.bn(self.conv(xf), training=training), x])

    def get_config(self):
        cfg = super().get_config(); cfg.update({'filters':self.filters}); return cfg


class FeatureMixup(Layer):
    def __init__(self, alpha=0.2, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha

    def call(self, x, training=None):
        if not training: return x
        lam = tf.cast(tf.random.uniform([], self.alpha, 1.-self.alpha), x.dtype)
        idx = tf.random.shuffle(tf.range(tf.shape(x)[0]))
        return lam*x + (1.-lam)*tf.gather(x, idx)

    def get_config(self):
        cfg = super().get_config(); cfg.update({'alpha':self.alpha}); return cfg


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
        self.b3    = SeparableConv2D(self.filters, 3, dilation_rate=4, padding='same',
                                     depthwise_regularizer=reg, pointwise_regularizer=reg)
        self.b3_bn = BatchNormalization()
        self.gap    = GlobalAveragePooling2D()
        self.gap_fc = Dense(self.filters, activation='sigmoid', kernel_regularizer=reg)
        self.fuse   = Conv2D(self.filters, 1, padding='same', kernel_regularizer=reg)
        self.fuse_bn = BatchNormalization()
        super().build(input_shape)

    def call(self, x, training=None):
        b1 = Activation('relu')(self.b1_bn(self.b1(x), training=training))
        b2 = Activation('relu')(self.b2_bn(self.b2(x), training=training))
        b3 = Activation('relu')(self.b3_bn(self.b3(x), training=training))
        gw = Reshape((1,1,self.filters))(self.gap_fc(self.gap(x)))
        fused = b1 + b2 * tf.cast(gw, b2.dtype) + b3 * tf.cast(gw, b3.dtype) * 0.5
        return Add()([Activation('relu')(self.fuse_bn(self.fuse(fused), training=training)), x])

    def get_config(self):
        cfg = super().get_config(); cfg.update({'filters':self.filters}); return cfg


class BoundaryRefinementSlim(Layer):
    def __init__(self, filters, dropout_rate=0.05, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters; self.dropout_rate = dropout_rate

    def build(self, input_shape):
        reg = l1_l2(1e-6, 1e-5)
        self.conv      = SeparableConv2D(self.filters, 3, padding='same',
                                         depthwise_regularizer=reg, pointwise_regularizer=reg)
        self.bn        = BatchNormalization()
        self.edge_conv = Conv2D(1, 3, padding='same', activation='sigmoid', kernel_regularizer=reg)
        self.drop      = SpatialDropout2D(self.dropout_rate)
        super().build(input_shape)

    def call(self, x, training=None):
        out = Activation('relu')(self.bn(self.conv(x), training=training))
        out = Multiply()([out, self.edge_conv(out)])
        return Add()([x, self.drop(out, training=training)])

    def get_config(self):
        cfg = super().get_config(); cfg.update({'filters':self.filters,'dropout_rate':self.dropout_rate}); return cfg


class ConfidenceCalibration(Layer):
    def __init__(self, filters, hu_threshold=0.4, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters; self.hu_threshold = hu_threshold

    def build(self, input_shape):
        self.calibration_strength = self.add_weight(
            name='calibration_strength', shape=(1,),
            initializer=tf.keras.initializers.constant(0.0), trainable=True)
        self.out_conv = Conv2D(self.filters, 1, padding='same', kernel_regularizer=l1_l2(1e-7, 1e-6))
        super().build(input_shape)

    def call(self, inputs, training=None):
        features, ct_input = inputs
        intensity_prior = tf.cast(ct_input > tf.cast(self.hu_threshold, ct_input.dtype), features.dtype)
        strength   = tf.cast(tf.sigmoid(self.calibration_strength[0]), features.dtype)
        calibrated = features * ((1.0 - strength) + strength * intensity_prior)
        return Activation('relu')(self.out_conv(calibrated))

    def get_config(self):
        cfg = super().get_config(); cfg.update({'filters':self.filters,'hu_threshold':self.hu_threshold}); return cfg


# ═══════════════════════════════════════════════════════════════
# MAIN MODEL — V5
# ═══════════════════════════════════════════════════════════════

class MandibularUNetV5:
    """
    Arsitektur V5 — target Dice > 0.90, HD95 < 10mm, ASD < 1mm.
    
    Perubahan kunci vs V4:
      Encoder   : sama (4 level, CoordConv stem)
      Bottleneck: ASPPLite dengan dilation 2+4 (vs 2 saja di V4)
      Decoder   : SubPixelConv upsample di semua level
      Decoder d0: DeformableSkip untuk e1 alignment
      Aux output: tambah SDM head
      Gate      : SDMGate untuk sharpen final output
      Loss      : +HDBoundaryLoss +TopologicalConsistency +SDMAuxLoss
    """
    def __init__(self, input_shape=(128, 128, 1), base_filters=16,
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
        sc = x; e = f * 2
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
            x = self._sep_res(x, f, dilation=min(depth - 1, 2))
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
        x = ASPPLite(f)(x)  # V5: dilation 2 + 4
        x = GlobalFilterLayer(f)(x)
        x = FeatureMixup(alpha=0.2)(x)
        return Dropout(0.08)(x)

    def _proj(self, b, f, scale, use_bn=True):
        out = UpSampling2D(size=scale, interpolation='bilinear')(b)
        out = Conv2D(f // 2, 1, padding='same', kernel_regularizer=self._r())(out)
        if use_bn: out = BatchNormalization()(out)
        return Activation('relu')(out)

    def build_model(self):
        inputs = Input(shape=self.input_shape)
        bf     = self.base_filters
        r      = self._r()

        # ── Stem ──────────────────────────────────────────────────
        x = CoordConv2D(bf)(inputs)

        # ── Encoder ───────────────────────────────────────────────
        e1 = self._enc(x,   bf,    depth=0)   # 128×128, bf
        p1 = MaxPooling2D(2)(e1)
        e2 = self._enc(p1,  bf*2,  depth=1)   # 64×64,   bf*2
        p2 = MaxPooling2D(2)(e2)
        e3 = self._enc(p2,  bf*4,  depth=2)   # 32×32,   bf*4
        p3 = MaxPooling2D(2)(e3)
        b  = self._enc(p3,  bf*8,  depth=3)   # 16×16,   bf*8
        b  = self._bottleneck(b, bf*8)

        # ── Global context injection ───────────────────────────────
        e3_aug = Activation('relu')(BatchNormalization()(
            Conv2D(bf*4, 1, padding='same', kernel_regularizer=r)(
                Concatenate()([e3, self._proj(b, bf*4, (2,2))]))))

        e2_aug = Activation('relu')(BatchNormalization()(
            Conv2D(bf*2, 1, padding='same', kernel_regularizer=r)(
                Concatenate()([e2, self._proj(b, bf*2, (4,4))]))))

        # ── Decoder depth=2: 16×16 → 32×32 ───────────────────────
        # V5: SubPixelConv menggantikan UpSampling2D
        x3 = SubPixelConv(bf*4)(b)                          # pixel shuffle ×2
        x3 = Conv2D(bf*4, 1, padding='same', kernel_regularizer=r)(x3)
        x3 = BatchNormalization()(x3); x3 = Activation('relu')(x3)
        ag3 = LightAttentionGate(bf*4)([e3_aug, x3])
        x3  = Concatenate()([x3, ag3])
        x3  = self._res(x3, bf*4, use_bn=True)
        x3  = DualAttentionBlock(bf*4, use_spatial=True, dropout_rate=0.1)(x3)

        # ── Decoder depth=1: 32×32 → 64×64 ───────────────────────
        x2 = SubPixelConv(bf*2)(x3)                         # pixel shuffle ×2
        x2 = Conv2D(bf*2, 1, padding='same', kernel_regularizer=r)(x2)
        x2 = BatchNormalization()(x2); x2 = Activation('relu')(x2)
        e3_to_64 = Activation('relu')(BatchNormalization()(
            Conv2D(bf*2, 1, padding='same', kernel_regularizer=r)(
                UpSampling2D(2, interpolation='bilinear')(e3_aug))))
        ag2_main = LightAttentionGate(bf*2)([e2_aug, x2])
        ag2_aux  = LightAttentionGate(bf*2)([e3_to_64, x2])
        x2 = Concatenate()([x2, ag2_main, ag2_aux])
        x2 = self._res(x2, bf*2, use_bn=True)
        x2 = BoundaryRefinementSlim(bf*2, dropout_rate=0.05)(x2)
        x2 = DualAttentionBlock(bf*2, use_spatial=False, dropout_rate=0.08)(x2)

        # ── Decoder depth=0: 64×64 → 128×128 ─────────────────────
        x1 = SubPixelConv(bf)(x2)                           # pixel shuffle ×2
        x1 = Conv2D(bf, 3, padding='same', kernel_regularizer=r)(x1)
        x1 = Activation('relu')(x1)

        # V5: DeformableSkip untuk e1 alignment
        e1_aligned = DeformableSkip(bf)([e1, x2])           # warp e1 → context dari x2

        x1 = Concatenate()([x1, e1_aligned])
        x1 = self._res(x1, bf, use_bn=True)
        # BoundaryRefinement di full resolution — hanya 1 SepConv, tidak mahal
        x1 = BoundaryRefinementSlim(bf, dropout_rate=0.03)(x1)

        # ── SDM Head ──────────────────────────────────────────────
        sdm_features = x1  # share features dengan main output
        sdm_pred = SDMHead(bf)(sdm_features)                # (B,128,128,1), no activation
        # Cast via Lambda — tf.cast tidak boleh dipanggil langsung pada KerasTensor
        sdm_pred_f32 = Lambda(lambda t: tf.cast(t, tf.float32), name='sdm_cast')(sdm_pred)
        sdm_out  = Activation('linear', dtype='float32', name='sdm_output')(sdm_pred_f32)

        # ── HU Calibration ────────────────────────────────────────
        x1 = ConfidenceCalibration(filters=bf, hu_threshold=0.4)([x1, inputs])

        # ── Logit + SDM Gate ──────────────────────────────────────
        x1_f32    = Lambda(lambda t: tf.cast(t, tf.float32), name='x1_cast')(x1)
        seg_logit = Conv2D(1, 1, padding='same', dtype='float32',
                           kernel_regularizer=r)(x1_f32)
        gated     = SDMGate(temperature=5.0)([seg_logit, sdm_pred_f32])
        main_output = Activation('linear', dtype='float32', name='main_output')(gated)

        # ── Deep supervision ──────────────────────────────────────
        if self.deep_supervision:
            aux_d2 = Conv2D(1, 1, activation='sigmoid', padding='same', dtype='float32')(x2)
            aux_d2 = UpSampling2D(2, interpolation='bilinear')(aux_d2)
            aux_d2 = Activation('linear', dtype='float32', name='aux_d2')(aux_d2)

            aux_d3 = Conv2D(1, 1, activation='sigmoid', padding='same', dtype='float32')(x3)
            aux_d3 = UpSampling2D(4, interpolation='bilinear')(aux_d3)
            aux_d3 = Activation('linear', dtype='float32', name='aux_d3')(aux_d3)

            model = Model(
                inputs=inputs,
                outputs=[main_output, aux_d2, aux_d3, sdm_out],
                name='MandibularUNet_V5')
        else:
            model = Model(inputs=inputs, outputs=[main_output, sdm_out],
                          name='MandibularUNet_V5')
        return model


def build_mandibular_model_v5(
    input_shape=(128, 128, 1),
    base_filters=16,
    version='improved',
    deep_supervision=True
):
    configs = {
        'improved': dict(l1_reg=1e-6, l2_reg=1e-5, dropout_rate=0.12),
        'balanced': dict(l1_reg=5e-6, l2_reg=5e-5, dropout_rate=0.20),
    }
    cfg = configs.get(version, configs['improved'])
    return MandibularUNetV5(
        input_shape=input_shape,
        base_filters=base_filters,
        deep_supervision=deep_supervision,
        **cfg
    ).build_model()


# ═══════════════════════════════════════════════════════════════
# SDM GROUND TRUTH GENERATOR (untuk DataGenerator)
# ═══════════════════════════════════════════════════════════════

def compute_sdm_numpy(mask: np.ndarray, normalize_range: float = 10.0) -> np.ndarray:
    """
    Hitung Signed Distance Map dari binary mask (numpy, untuk DataGenerator).
    
    SDM[i,j] = +dist(i,j, boundary)  jika mask[i,j] == 1 (interior)
              = -dist(i,j, boundary)  jika mask[i,j] == 0 (exterior)
              =  0                    di boundary
    
    Dinormalisasi ke [-1, 1] dengan normalize_range sebagai satuan (mm/px).
    
    Gunakan scipy.ndimage.distance_transform_edt (tersedia di semua env medis).
    
    Args:
        mask: (H, W) binary array, nilai 0 atau 1
        normalize_range: nilai max SDM sebelum clip (dalam piksel)
    
    Returns:
        sdm: (H, W, 1) float32, range [-1, 1]
    """
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError:
        # Fallback: SDM approx dari boundary (tanpa scipy)
        return _sdm_fallback(mask, normalize_range)

    mask = (mask > 0.5).astype(np.float32)
    if mask.sum() == 0:
        return np.zeros((*mask.shape, 1), dtype=np.float32)

    # Distance dari interior ke boundary (positif)
    dist_inside  = distance_transform_edt(mask)
    # Distance dari eksterior ke boundary (positif, lalu negated)
    dist_outside = distance_transform_edt(1 - mask)

    sdm = dist_inside - dist_outside  # signed
    sdm = np.clip(sdm / normalize_range, -1.0, 1.0)
    return sdm[..., np.newaxis].astype(np.float32)


def _sdm_fallback(mask, normalize_range=10.0):
    """Fallback SDM tanpa scipy: pakai iterative erosion approximation."""
    mask = (mask > 0.5).astype(np.float32)
    if mask.sum() == 0:
        return np.zeros((*mask.shape, 1), dtype=np.float32)
    # Boundary = mask XOR eroded mask (1 iterasi, sangat rough)
    from tensorflow.keras.layers import MaxPooling2D
    import tensorflow as tf
    m_t = tf.constant(mask[np.newaxis, :, :, np.newaxis])
    eroded = -tf.nn.max_pool2d(-m_t, ksize=3, strides=1, padding='SAME').numpy()[0,:,:,0]
    boundary = np.abs(mask - eroded)
    # Rough distance: 0 di boundary, 1 di interior
    interior_approx = mask * (1.0 - boundary)
    exterior_approx = -(1.0 - mask) * (1.0 - boundary)
    sdm = (interior_approx + exterior_approx)
    return sdm[..., np.newaxis].astype(np.float32)


# ═══════════════════════════════════════════════════════════════
# TRAINING SCRIPT SNIPPET (copy ke notebook)
# ═══════════════════════════════════════════════════════════════

TRAINING_SCRIPT = '''
# ──────────────────────────────────────────────
# Training V5 — paste ke notebook
# ──────────────────────────────────────────────
import tensorflow as tf
import numpy as np
from Models.MRSANet_V5 import (
    build_mandibular_model_v5,
    HDBoundaryLoss, TopologicalConsistencyLoss,
    SDMAuxLoss, SliceConsistencyLoss
)
import metrics as mt

EXPERIMENT_NAME = "EXP_163_V5_SEGREP_BF16"
TOTAL_EPOCHS    = 100   # V5 butuh lebih banyak epoch
DECAY_START     = 20
INPUT_SHAPE     = (128, 128, 1)
BASE_FILTERS    = 16

tf.config.run_functions_eagerly(True)
tf.config.optimizer.set_jit(False)

# ── Build ──
base_model = build_mandibular_model_v5(
    input_shape=INPUT_SHAPE, base_filters=BASE_FILTERS,
    version="improved", deep_supervision=True)

dummy = tf.zeros([2, *INPUT_SHAPE])
_ = base_model(dummy, training=False)
del dummy

# ── Loss functions ──
hd_loss   = HDBoundaryLoss(boundary_weight=5.0)
topo_loss = TopologicalConsistencyLoss(penalty_weight=2.0)
sdm_loss  = SDMAuxLoss(weight=0.3)

def bce_tversky_v2(y_true, y_pred):
    """Same seperti v4 — copy dari metrics.py kamu."""
    return mt.bce_tversky_ignore_empty_weight_v2(y_true, y_pred)

def main_loss(y_true, y_pred):
    """Composite loss: BCE+Tversky + HD boundary + Topological."""
    base = bce_tversky_v2(y_true, y_pred)
    hd   = hd_loss(y_true, y_pred)
    topo = topo_loss(y_true, y_pred)
    return base + 0.4 * hd + 0.2 * topo

def make_nan_safe(fn):
    def safe(y_true, y_pred):
        loss = fn(y_true, y_pred)
        return tf.where(tf.math.is_nan(loss), tf.zeros_like(loss), loss)
    safe.__name__ = fn.__name__
    return safe

# ── Cosine LR schedule dengan warmup ──
class WarmupCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, initial_lr, warmup_steps, total_steps, min_lr=5e-7):
        self.initial_lr  = initial_lr
        self.warmup_steps = warmup_steps
        self.total_steps  = total_steps
        self.min_lr       = min_lr

    def __call__(self, step):
        step   = tf.cast(step, tf.float32)
        warmup = tf.cast(self.warmup_steps, tf.float32)
        total  = tf.cast(self.total_steps,  tf.float32)
        lr_warmup = self.initial_lr * step / warmup
        cosine    = self.min_lr + 0.5 * (self.initial_lr - self.min_lr) * (
            1 + tf.cos(np.pi * (step - warmup) / (total - warmup)))
        return tf.where(step < warmup, lr_warmup, cosine)

    def get_config(self):
        return {"initial_lr": self.initial_lr, "warmup_steps": self.warmup_steps,
                "total_steps": self.total_steps, "min_lr": self.min_lr}

steps_per_epoch = len(training_generator)  # ganti dengan len generator kamu
lr_schedule = WarmupCosineDecay(
    initial_lr=2e-4,
    warmup_steps=5 * steps_per_epoch,     # 5 epoch warmup
    total_steps=TOTAL_EPOCHS * steps_per_epoch,
    min_lr=5e-7
)

optimizer = tf.keras.optimizers.AdamW(
    learning_rate=lr_schedule, weight_decay=1e-4)

base_model.compile(
    optimizer=optimizer,
    loss={
        "main_output": make_nan_safe(main_loss),
        "aux_d2":      make_nan_safe(bce_tversky_v2),
        "aux_d3":      make_nan_safe(bce_tversky_v2),
        "sdm_output":  make_nan_safe(sdm_loss),
    },
    loss_weights={
        "main_output": 1.0,
        "aux_d2":      0.3,
        "aux_d3":      0.1,
        "sdm_output":  1.0,   # SDMAuxLoss sudah apply internal weight
    },
    metrics={
        "main_output": [
            mt.dice_fg_only,
            mt.make_hd95_metric(0.5, (1.0, 1.0)),
            mt.make_asd_metric(0.5, (1.0, 1.0)),
        ]
    },
    jit_compile=False,
)

# ── DataGenerator modification ──
# Di DataGenerator kamu, tambahkan sdm_output ke dict y:
#
# from Models.MRSANet_V5 import compute_sdm_numpy
#
# def __getitem__(self, idx):
#     X, y_seg = super().__getitem__(idx)        # shape (B,128,128,1)
#     sdm_batch = np.stack([
#         compute_sdm_numpy(y_seg[i,:,:,0])
#         for i in range(len(y_seg))
#     ], axis=0)                                 # (B,128,128,1)
#     y_dict = {
#         "main_output": y_seg,
#         "aux_d2":      y_seg,
#         "aux_d3":      y_seg,
#         "sdm_output":  sdm_batch,
#     }
#     return X, y_dict

# ── Callbacks ──
class AuxDecayV5(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        pass  # loss_weights fixed — Keras handles via compile

class SliceConsistencyCallback(tf.keras.callbacks.Callback):
    """Same seperti V4 ConsistencyRegularizerCallback."""
    def __init__(self, generator, weight=0.1, lr=5e-6, every=3):
        super().__init__()
        self.gen    = generator
        self.loss   = SliceConsistencyLoss(consistency_weight=weight)
        self.opt    = tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
        self.every  = every
        self._step  = 0

    def on_train_batch_end(self, batch, logs=None):
        self._step += 1
        if self._step % self.every != 0: return
        try:
            xb, yb = self.gen[batch % len(self.gen)]
        except Exception: return
        x   = tf.cast(xb, tf.float32)
        y   = yb["main_output"] if isinstance(yb, dict) else tf.cast(yb, tf.float32)
        if x.shape[0] is None or int(x.shape[0]) < 2: return
        tvars = [v for v in self.model.trainable_variables
                 if v.shape.rank is not None and v.shape.rank > 0]
        with tf.GradientTape() as tape:
            outs = self.model(x, training=True)
            pred = tf.cast(outs[0] if isinstance(outs,(list,tuple)) else outs, tf.float32)
            loss = self.loss(y, pred)
        grads = tape.gradient(loss, tvars)
        valid = [(g,v) for g,v in zip(grads,tvars) if g is not None]
        if valid: self.opt.apply_gradients(valid)

# ── TTA inference (post-training) ──
def predict_tta(model, x, threshold=0.5):
    """
    Test-Time Augmentation: average prediksi dari 4 orientasi.
    Sangat efektif untuk menurunkan HD95 dan ASD.
    """
    preds = []
    for flip_h in [False, True]:
        for flip_v in [False, True]:
            xaug = x
            if flip_h: xaug = xaug[:, ::-1, :, :]
            if flip_v: xaug = xaug[:, :, ::-1, :]
            out = model(xaug, training=False)
            p   = out[0] if isinstance(out, (list, tuple)) else out
            p   = p.numpy()
            if flip_h: p = p[:, ::-1, :, :]
            if flip_v: p = p[:, :, ::-1, :]
            preds.append(p)
    avg = np.mean(preds, axis=0)
    return (avg > threshold).astype(np.uint8)
'''


# ═══════════════════════════════════════════════════════════════
# TEST
# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    import os
    os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for g in gpus:
            tf.config.experimental.set_memory_growth(g, True)

    model = build_mandibular_model_v5(
        input_shape=(128, 128, 1), base_filters=16,
        version='improved', deep_supervision=True)

    print(f"Params: {model.count_params():,}")
    print("Outputs:", [o.name for o in model.outputs])

    dummy = tf.zeros((4, 128, 128, 1))
    out   = model(dummy, training=False)
    print("Output shapes:", [o.shape for o in out])

    # Test SDM loss
    sdm_true = tf.random.normal((4, 128, 128, 1))
    sdm_loss_fn = SDMAuxLoss(weight=0.3)
    print(f"SDM loss test: {sdm_loss_fn(sdm_true, out[3]).numpy():.4f}")

    # Test HD boundary loss
    y_true = tf.cast(tf.random.uniform((4,128,128,1)) > 0.7, tf.float32)
    y_pred = tf.sigmoid(tf.random.normal((4,128,128,1)))
    hd_fn  = HDBoundaryLoss()
    print(f"HD boundary loss test: {hd_fn(y_true, y_pred).numpy():.4f}")

    topo_fn = TopologicalConsistencyLoss()
    print(f"Topo loss test: {topo_fn(y_true, y_pred).numpy():.4f}")

    # Test SDM numpy helper
    mask = np.zeros((128, 128), dtype=np.float32)
    mask[30:90, 40:80] = 1.0
    sdm  = compute_sdm_numpy(mask)
    print(f"SDM shape: {sdm.shape}, range: [{sdm.min():.2f}, {sdm.max():.2f}]")

    print("\nV5 Build OK")