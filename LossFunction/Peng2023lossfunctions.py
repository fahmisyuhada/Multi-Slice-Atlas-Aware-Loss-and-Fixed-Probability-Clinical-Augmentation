"""
Implementasi Loss Functions dari:
Peng et al. (2023) - "Improved accuracy of auto-segmentation of organs
at risk in radiotherapy plan.ning for nasopharyngeal carcinoma based on
fully convolutional neural network deep learning"
Oral Oncology 136 (2023) 106261

Framework : TensorFlow / Keras
Data      : 2D (B, H, W, C) — multi-class atau binary (C=1)

Loss yang diimplementasikan:
    1. organ_specific_weight  — OSW: Wc = Log10(Nmax/Nc)  (Modification 3)
    2. bil_loss               — Body-Inside Loss            (Modification 3)
    3. make_bil_loss          — factory untuk model.compile
    4. MultiLossWrapper       — Intermediate supervision    (Modification 4)
    5. AdaptiveBILTverskyLoss — BIL + Tversky + Focal + Ignore-Empty
                                ← NOVELTY yang menggabungkan Peng + Lei + Anda

Hasil mandibula (Table 2, Peng et al.):
    U-Net + SCE : DSC 93.8%
    OrganNet+BIL: DSC 95.0%, ASD 0.21mm (vs STAPLE)
"""

import tensorflow as tf
import numpy as np
from typing import Optional, List, Dict


# ═════════════════════════════════════════════════════════════════
# 1. ORGAN-SPECIFIC WEIGHT (OSW)
#    Wc = Log10(Nmax / Nc)
# ═════════════════════════════════════════════════════════════════

def compute_organ_specific_weights(
    pixel_counts: Dict[str, int],
    background_weight: float = 0.5,
) -> Dict[str, float]:
    """
    Hitung Organ-Specific Weight (OSW) dari pixel count tiap organ.

    Wc = Log10(N_max / Nc)

    Semakin kecil organ → Nc kecil → Wc besar → loss lebih besar
    Organ terbesar → Wc = Log10(1) = 0 → di-clip ke 1.0 sesuai paper

    Args:
        pixel_counts      : dict {nama_organ: jumlah_piksel}
        background_weight : bobot background inside body (default 0.5)

    Returns:
        dict {nama_organ: weight}

    Contoh (dari paper, dataset NPC):
        pixel_counts = {
            'mandible_L'  : 12586,   # terbesar
            'mandible_R'  : 12563,
            'parotid_L'   : 9818,
            'parotid_R'   : 9823,
            'lens_L'      : 68,      # terkecil
            'lens_R'      : 69,
        }
    """
    n_max = max(pixel_counts.values())
    weights = {}

    for organ, nc in pixel_counts.items():
        if nc <= 0:
            weights[organ] = float(np.log10(n_max))
        else:
            w = np.log10(n_max / nc)
            # Paper: organ terbesar (w=0) → set ke 1.0
            weights[organ] = max(1.0, float(w))

    weights['background'] = background_weight
    return weights


def compute_osw_from_batch(
    y_true:            tf.Tensor,
    background_weight: float = 0.5,
    smooth:            float = 1.0,
) -> tf.Tensor:
    """
    Hitung OSW secara otomatis dari distribusi piksel dalam batch.

    Berguna ketika pixel_counts tidak tersedia secara statis.
    OSW dihitung dinamis per batch — lebih fleksibel.

    Args:
        y_true            : (B, H, W, C) — ground truth one-hot
        background_weight : bobot background inside body
        smooth            : numerical stability

    Returns:
        weights : (C,) — weight per class
    """
    y_true = tf.cast(y_true, tf.float32)

    # Hitung frekuensi piksel per kelas (sum over B, H, W)
    axes    = list(range(len(y_true.shape) - 1))    # [0,1,2]
    nc      = tf.reduce_sum(y_true, axis=axes)       # (C,)
    nc      = tf.maximum(nc, smooth)

    n_max   = tf.reduce_max(nc)

    # Wc = Log10(Nmax / Nc)
    wc      = tf.math.log(n_max / nc) / tf.math.log(10.0)  # (C,)
    wc      = tf.maximum(wc, 1.0)     # organ terbesar → 1.0

    return wc


# ═════════════════════════════════════════════════════════════════
# 2. BODY-INSIDE LOSS (BIL)  ← PROPOSED Peng et al.
#    Modification 3 dari paper
# ═════════════════════════════════════════════════════════════════

def bil_loss(
    y_true:            tf.Tensor,
    y_pred:            tf.Tensor,
    body_mask:         Optional[tf.Tensor] = None,
    class_weights:     Optional[tf.Tensor] = None,
    background_weight: float = 0.5,
    smooth:            float = 1e-7,
    dynamic_weights:   bool  = True,
) -> tf.Tensor:
    """
    Body-Inside Loss (BIL) — Modification 3, Peng et al. 2023.

    L_BIL = -(1/N_inside) * Σ_n Σ_c wc * yc_n * log(pc_n)

    Perbedaan dari SCE biasa:
        1. Hanya piksel di dalam tubuh yang dihitung (N_inside)
        2. Setiap kelas diberi bobot OSW: Wc = Log10(Nmax/Nc)
        3. Background inside body → fixed weight 0.5

    Args:
        y_true            : (B, H, W, C) — one-hot ground truth
                            Untuk binary (C=1): (B, H, W, 1)
        y_pred            : same shape — predicted probabilities
        body_mask         : (B, H, W, 1) — 1 di dalam tubuh, 0 di luar
                            Jika None, semua piksel dianggap inside body
        class_weights     : (C,) — precomputed weights
                            Jika None, dihitung dinamis dari batch
        background_weight : bobot background inside body (default 0.5)
        smooth            : numerical stability
        dynamic_weights   : True = hitung OSW per batch (fleksibel)
                            False = gunakan class_weights yang diberikan

    Returns:
        Scalar BIL value.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    n_classes = y_true.shape[-1] or tf.shape(y_pred)[-1]

    # ── Body mask ──────────────────────────────────────────────
    if body_mask is not None:
        mask = tf.cast(body_mask, tf.float32)           # (B,H,W,1)
    else:
        # Tanpa body mask: semua piksel dianggap inside body
        mask = tf.ones_like(y_true[..., :1])            # (B,H,W,1)

    n_inside = tf.reduce_sum(mask) + smooth              # scalar

    # ── Organ-specific weights ─────────────────────────────────
    if dynamic_weights or class_weights is None:
        wc = compute_osw_from_batch(y_true, background_weight, smooth)
    else:
        wc = tf.cast(class_weights, tf.float32)

    # Reshape untuk broadcasting: (1,1,1,C)
    wc_shape = [1] * (len(y_true.shape) - 1) + [-1]
    wc_bc    = tf.reshape(wc, wc_shape)                  # (1,1,1,C)

    # ── Binary case: tambahkan background channel ──────────────
    if n_classes == 1:
        # Expand ke 2 channel: [background, foreground]
        y_pred_exp = tf.concat([1.0 - y_pred, y_pred], axis=-1)
        y_true_exp = tf.concat([1.0 - y_true, y_true], axis=-1)
        # Background weight: 0.5, foreground weight: dari OSW
        bg_w  = tf.constant([[background_weight]], dtype=tf.float32)
        fg_w  = tf.reshape(wc, [1, 1])
        wc_bc = tf.reshape(
            tf.concat([bg_w, fg_w], axis=-1),
            [1, 1, 1, 2]
        )
    else:
        y_pred_exp = y_pred
        y_true_exp = y_true

    # ── BIL computation ────────────────────────────────────────
    # Per-pixel weighted CE: wc * yc * log(pc)
    weighted_ce = wc_bc * y_true_exp * tf.math.log(y_pred_exp)   # (B,H,W,C)

    # Sum over class dimension
    per_pixel = -tf.reduce_sum(weighted_ce, axis=-1, keepdims=True) # (B,H,W,1)

    # Apply body mask
    masked = per_pixel * mask                             # (B,H,W,1)

    return tf.math.divide_no_nan(tf.reduce_sum(masked), n_inside)


def make_bil_loss(
    background_weight: float = 0.5,
    dynamic_weights:   bool  = True,
    class_weights:     Optional[List[float]] = None,
):
    """
    Factory function — siap pakai di model.compile(loss=...).

    Contoh:
        loss_fn = make_bil_loss(background_weight=0.5)
        model.compile(optimizer=optimizer, loss=loss_fn, metrics=[...])
    """
    cw = tf.constant(class_weights, dtype=tf.float32) if class_weights else None

    def loss_fn(y_true, y_pred):
        return bil_loss(
            y_true, y_pred,
            body_mask=None,
            class_weights=cw,
            background_weight=background_weight,
            dynamic_weights=dynamic_weights,
        )
    loss_fn.__name__ = f'bil_bgw{background_weight}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 3. MULTI-LOSSES (INTERMEDIATE SUPERVISION)
#    Modification 4 — membutuhkan akses ke intermediate feature maps
# ═════════════════════════════════════════════════════════════════

def compute_multiloss(
    y_true:           tf.Tensor,
    primary_pred:     tf.Tensor,
    aux_preds:        List[tf.Tensor],
    base_loss_fn,
    aux_weights:      Optional[List[float]] = None,
) -> tf.Tensor:
    """
    Multi-losses dengan intermediate supervision (Modification 4).

    L_total = L_primary + Σ(i=1..4) wi * L_aux-i

    wi berkurang ½ setiap layer: default = [0.5, 0.25, 0.125, 0.0625]

    Args:
        y_true       : (B, H, W, C) — ground truth
        primary_pred : (B, H, W, C) — prediksi dari output utama
        aux_preds    : list of (B, H', W', C) — prediksi intermediate
                       Di-resize ke ukuran y_true jika berbeda
        base_loss_fn : fungsi loss dasar (misal bil_loss atau ce_loss)
        aux_weights  : bobot per auxiliary output
                       Default: [0.5, 0.25, 0.125, 0.0625]

    Returns:
        Scalar total multi-loss.
    """
    y_true = tf.cast(y_true, tf.float32)

    # Default weights: turun ½ per layer
    if aux_weights is None:
        aux_weights = [0.5 ** (i + 1) for i in range(len(aux_preds))]

    # Primary loss
    total = base_loss_fn(y_true, primary_pred)

    # Auxiliary losses
    target_h = tf.shape(y_true)[1]
    target_w = tf.shape(y_true)[2]

    for pred_aux, w in zip(aux_preds, aux_weights):
        pred_aux = tf.cast(pred_aux, tf.float32)

        # Resize auxiliary prediction ke ukuran target jika perlu
        pred_h = tf.shape(pred_aux)[1]
        pred_w = tf.shape(pred_aux)[2]

        need_resize = tf.logical_or(
            tf.not_equal(pred_h, target_h),
            tf.not_equal(pred_w, target_w)
        )

        pred_resized = tf.cond(
            need_resize,
            lambda: tf.image.resize(pred_aux, [target_h, target_w],
                                     method='bilinear'),
            lambda: pred_aux
        )

        aux_loss = base_loss_fn(y_true, pred_resized)
        total    = total + w * aux_loss

    return total


# ═════════════════════════════════════════════════════════════════
# 4. MODEL WRAPPER DENGAN MULTI-LOSSES
#    Untuk menggunakan intermediate supervision dengan UNet Anda
# ═════════════════════════════════════════════════════════════════

@tf.keras.utils.register_keras_serializable()
class ModelWithBILMultiLoss(tf.keras.Model):
    """
    Wrapper model dengan BIL + Intermediate Supervision (Multi-losses).

    Cara kerja:
        1. UNet menghasilkan prediksi utama + 4 auxiliary outputs
        2. BIL dihitung untuk primary + semua auxiliary
        3. Total loss = BIL_primary + Σ wi * BIL_aux-i

    PENTING: Model base Anda harus mengembalikan list output:
        [primary_output, aux1, aux2, aux3, aux4]

    Jika UNet Anda hanya punya satu output, gunakan make_bil_loss
    (factory) yang lebih sederhana — langsung di model.compile.

    Args:
        base_model         : model UNet yang mengembalikan multiple outputs
        n_aux_outputs      : jumlah auxiliary output (default 4)
        background_weight  : OSW background (default 0.5)
        aux_weight_decay   : faktor pengurangan bobot per layer (default 0.5)
    """

    def __init__(
        self,
        base_model:        tf.keras.Model,
        n_aux_outputs:     int   = 4,
        background_weight: float = 0.5,
        aux_weight_decay:  float = 0.5,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.base_model        = base_model
        self.n_aux_outputs     = n_aux_outputs
        self.background_weight = background_weight
        self.aux_weights       = [
            aux_weight_decay ** (i + 1) for i in range(n_aux_outputs)
        ]

    def call(self, inputs, training=False):
        outputs = self.base_model(inputs, training=training)
        if isinstance(outputs, (list, tuple)):
            return outputs[0]   # primary output untuk inference
        return outputs

    def _compute_loss(self, y_true, model_outputs):
        if isinstance(model_outputs, (list, tuple)):
            primary_pred = model_outputs[0]
            aux_preds    = list(model_outputs[1:self.n_aux_outputs + 1])
        else:
            primary_pred = model_outputs
            aux_preds    = []

        # BIL sebagai base loss function
        base_fn = lambda yt, yp: bil_loss(
            yt, yp,
            background_weight=self.background_weight,
            dynamic_weights=True,
        )

        return compute_multiloss(
            y_true, primary_pred, aux_preds,
            base_loss_fn=base_fn,
            aux_weights=self.aux_weights,
        )

    def train_step(self, data):
        x, y_true = data
        with tf.GradientTape() as tape:
            model_outputs = self.base_model(x, training=True)
            loss          = self._compute_loss(y_true, model_outputs)

        grads = tape.gradient(loss, self.base_model.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grads, self.base_model.trainable_variables)
        )
        self.compiled_metrics.update_state(y_true, self(x, training=False))
        results         = {m.name: m.result() for m in self.metrics}
        results['loss'] = loss
        return results

    def test_step(self, data):
        x, y_true = data
        model_outputs = self.base_model(x, training=False)
        loss          = self._compute_loss(y_true, model_outputs)
        y_pred        = model_outputs[0] if isinstance(
            model_outputs, (list, tuple)) else model_outputs
        self.compiled_metrics.update_state(y_true, y_pred)
        results         = {m.name: m.result() for m in self.metrics}
        results['loss'] = loss
        return results

    def get_config(self):
        return {
            **super().get_config(),
            'base_model'       : tf.keras.layers.serialize(self.base_model),
            'n_aux_outputs'    : self.n_aux_outputs,
            'background_weight': self.background_weight,
            'aux_weight_decay' : self.aux_weights[0] if self.aux_weights else 0.5,
        }

    @classmethod
    def from_config(cls, config):
        base_model = tf.keras.layers.deserialize(config.pop('base_model'))
        return cls(base_model=base_model, **config)


# ═════════════════════════════════════════════════════════════════
# 5. ADAPTIVE BIL-TVERSKY — NOVELTY GABUNGAN
#    Menggabungkan: BIL (Peng) + ATH (Lei) + Focal + Ignore-Empty (Anda)
#    Menutup semua gap dari keempat paper sekaligus
# ═════════════════════════════════════════════════════════════════

def adaptive_bil_tversky_focal(
    y_true:            tf.Tensor,
    y_pred:            tf.Tensor,
    t_alpha:           float = 0.3,    # Tversky FP weight
    t_beta:            float = 0.7,    # Tversky FN weight
    ath_alpha:         float = 0.5,    # ATH attention parameter
    focal_gamma:       float = 2.0,    # Focal focusing parameter
    focal_alpha_fg:    float = 0.25,   # Focal fg balancing
    background_weight: float = 0.5,    # BIL background weight
    w_bil:             float = 0.3,    # BIL weight
    w_tversky:         float = 0.4,    # Tversky weight
    w_focal:           float = 0.3,    # Focal weight
    smooth:            float = 1e-6,
) -> tf.Tensor:
    """
    Adaptive BIL-Tversky-Focal Loss ← NOVELTY GABUNGAN.

    Menggabungkan kekuatan dari 4 paper:
        ✓ BIL (Peng et al. 2023)   — organ-size weighting
        ✓ ATH (Lei et al. 2021)    — hard-voxel attention
        ✓ Tversky (Pankert 2023)   — FN sensitivity untuk mandibula
        ✓ Focal (loss Anda)        — hard-example mining
        ✓ Ignore-empty (loss Anda) — stabilitas pada empty slices

    Formula:
        L = w_bil·BIL + w_tversky·ATH-Tversky + w_focal·Focal

    Args:
        y_true         : (B, H, W, 1) binary ground truth
        y_pred         : (B, H, W, 1) predicted probabilities
        t_alpha        : Tversky FP penalty weight
        t_beta         : Tversky FN penalty weight (β>α → sensitif FN)
        ath_alpha      : ATH attention parameter
        focal_gamma    : Focal loss focusing exponent
        focal_alpha_fg : Focal loss foreground balancing factor
        background_weight: BIL background weight
        w_bil          : weight untuk BIL component
        w_tversky      : weight untuk Tversky component
        w_focal        : weight untuk Focal component
        smooth         : numerical stability
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    # ── Ignore empty slices ───────────────────────────────────
    has_fg   = tf.cast(
        tf.reduce_sum(y_true, axis=[1, 2, 3]) > 0, tf.float32
    )                                                   # (B,)
    has_fg_b = tf.reshape(has_fg, [-1, 1, 1, 1])
    n_valid  = tf.reduce_sum(has_fg) + smooth

    # ── 1. BIL (Peng et al.) ─────────────────────────────────
    # OSW dinamis dari batch
    wc = compute_osw_from_batch(y_true, background_weight, smooth)
    # Untuk binary, wc scalar
    fg_weight = tf.reduce_mean(wc)

    # BIL per pixel
    bil_per_px = -(
        fg_weight * y_true * tf.math.log(y_pred) +
        background_weight * (1.0-y_true) * tf.math.log(1.0-y_pred)
    )
    bil_masked = bil_per_px * has_fg_b
    l_bil = tf.math.divide_no_nan(
        tf.reduce_sum(bil_masked),
        n_valid * tf.cast(tf.reduce_prod(tf.shape(y_true)[1:]), tf.float32)
    )

    # ── 2. ATH-Tversky (Lei et al. + Pankert) ─────────────────
    # ATH weighting
    w_ath    = tf.exp((y_pred - y_true) / ath_alpha)
    y_pred_w = tf.clip_by_value(y_pred * w_ath, smooth, 1.0 - smooth)

    axes = [1, 2, 3]
    tp   = tf.reduce_sum(y_true * y_pred_w,          axis=axes)
    fp   = tf.reduce_sum((1.0-y_true) * y_pred_w,   axis=axes)
    fn   = tf.reduce_sum(y_true * (1.0-y_pred_w),   axis=axes)

    tversky_idx = (tp + smooth) / (tp + t_alpha*fp + t_beta*fn + smooth)
    tversky_idx = tversky_idx * has_fg
    l_tversky   = 1.0 - tf.math.divide_no_nan(
        tf.reduce_sum(tversky_idx), n_valid
    )

    # ── 3. Focal Loss per pixel ───────────────────────────────
    focal_w  = tf.where(
        tf.cast(y_true, tf.bool),
        focal_alpha_fg    * tf.pow(1.0 - y_pred, focal_gamma),
        (1.0-focal_alpha_fg) * tf.pow(y_pred,     focal_gamma)
    )
    bce_px   = -(
        y_true * tf.math.log(y_pred) +
        (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    )
    focal_px = focal_w * bce_px * has_fg_b
    l_focal  = tf.math.divide_no_nan(
        tf.reduce_sum(focal_px),
        n_valid * tf.cast(tf.reduce_prod(tf.shape(y_true)[1:]), tf.float32)
    )

    # ── Combine ───────────────────────────────────────────────
    return w_bil * l_bil + w_tversky * l_tversky + w_focal * l_focal


def make_adaptive_bil_tversky_loss(
    t_alpha:           float = 0.3,
    t_beta:            float = 0.7,
    ath_alpha:         float = 0.5,
    focal_gamma:       float = 2.0,
    background_weight: float = 0.5,
    w_bil:             float = 0.3,
    w_tversky:         float = 0.4,
    w_focal:           float = 0.3,
):
    """Factory function — siap pakai di model.compile(loss=...)."""
    def loss_fn(y_true, y_pred):
        return adaptive_bil_tversky_focal(
            y_true, y_pred,
            t_alpha=t_alpha, t_beta=t_beta,
            ath_alpha=ath_alpha, focal_gamma=focal_gamma,
            background_weight=background_weight,
            w_bil=w_bil, w_tversky=w_tversky, w_focal=w_focal,
        )
    loss_fn.__name__ = (
        f'bil_ath_tvk_ta{t_alpha}_tb{t_beta}_'
        f'aa{ath_alpha}_gamma{focal_gamma}'
    )
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# CARA PAKAI — sesuai pola model Anda
# ═════════════════════════════════════════════════════════════════
"""
from Models.UNET2D_512 import UNET2D
import peng2023_loss_functions as pg
import Metrics as mt

IMG_SIZE = 128
spacing  = (1.0, 1.0)

# ────────────────────────────────────────────
# OPSI 1: BIL saja — langsung di model.compile
# ────────────────────────────────────────────
model = UNET2D((IMG_SIZE, IMG_SIZE, 1), ker_init='he_normal', dropout=0.3)
model.compile(
    optimizer   = optimizer,
    loss        = pg.make_bil_loss(background_weight=0.5),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ────────────────────────────────────────────
# OPSI 2: BIL + Multi-losses (butuh model multi-output)
# Jika UNet Anda mengembalikan [primary, aux1, aux2, aux3, aux4]
# ────────────────────────────────────────────
# base_model  = UNET2D_MultiOutput(...)
# model       = pg.ModelWithBILMultiLoss(base_model, n_aux_outputs=4)
# model.compile(optimizer=optimizer, metrics=[...])

# ────────────────────────────────────────────
# OPSI 3: Adaptive BIL-Tversky-Focal ← PROPOSED Anda
# Menggabungkan BIL + ATH + Tversky + Focal + Ignore-Empty
# ────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = pg.make_adaptive_bil_tversky_loss(
                      t_alpha=0.3, t_beta=0.7,
                      ath_alpha=0.5, focal_gamma=2.0,
                      background_weight=0.5,
                      w_bil=0.3, w_tversky=0.4, w_focal=0.3,
                  ),
    jit_compile = False,
    metrics     = [mt.dice_fg_only, ...]
)
"""


# # ═════════════════════════════════════════════════════════════════
# # QUICK TEST
# # ═════════════════════════════════════════════════════════════════

# if __name__ == '__main__':
#     tf.random.set_seed(42)

#     print("=" * 60)
#     print("  Peng et al. (2023) — Loss Function Test")
#     print("  Data: 2D binary (B=4, H=128, W=128, C=1)")
#     print("=" * 60)

#     B, H, W, C = 4, 128, 128, 1
#     y_true = tf.cast(tf.random.uniform((B,H,W,C)) > 0.8, tf.float32)
#     y_pred = tf.sigmoid(tf.random.normal((B,H,W,C)))

#     print(f"  y_true shape : {y_true.shape}")
#     print(f"  FG ratio     : {tf.reduce_mean(y_true).numpy():.3f}")
#     print("-" * 60)

#     # OSW
#     wc = compute_osw_from_batch(y_true)
#     print(f"  OSW (dynamic): {wc.numpy()}")

#     # OSW statis (contoh dari paper)
#     pixel_counts = {
#         'mandible_L': 12586, 'mandible_R': 12563,
#         'parotid_L' : 9818,  'parotid_R' : 9823,
#         'lens_L'    : 68,    'lens_R'    : 69,
#     }
#     osw_static = compute_organ_specific_weights(pixel_counts)
#     print(f"  OSW (static) : {osw_static}")

#     print("-" * 60)

#     results = {
#         'BIL (dynamic OSW)'      : bil_loss(y_true, y_pred),
#         'BIL (static, bgw=0.5)'  : bil_loss(y_true, y_pred,
#                                              background_weight=0.5),
#         'Multi-loss (BIL + aux)' : compute_multiloss(
#             y_true, y_pred,
#             aux_preds=[y_pred, y_pred],   # dummy aux
#             base_loss_fn=lambda yt,yp: bil_loss(yt, yp),
#             aux_weights=[0.5, 0.25]
#         ),
#         'Adaptive BIL-Tvk-Focal' : adaptive_bil_tversky_focal(y_true, y_pred),
#     }

#     for name, val in results.items():
#         print(f"  {name:<28}: {val.numpy():.6f}")

#     print("-" * 60)

#     # Factory functions
#     fn1 = make_bil_loss()
#     fn2 = make_adaptive_bil_tversky_loss()
#     print(f"  Factory BIL              : {fn1(y_true,y_pred).numpy():.6f}")
#     print(f"  Factory Adaptive BIL-Tvk : {fn2(y_true,y_pred).numpy():.6f}")
#     print(f"  Loss name 1: {fn1.__name__}")
#     print(f"  Loss name 2: {fn2.__name__}")

#     print("=" * 60)
#     print("  Semua loss Peng et al. 2023 berhasil dihitung.")
#     print("=" * 60)