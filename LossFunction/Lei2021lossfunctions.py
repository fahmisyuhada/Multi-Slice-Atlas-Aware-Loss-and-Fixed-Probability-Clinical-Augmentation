"""
Implementasi Loss Functions dari:
Lei et al. (2021) - "Automatic Segmentation of Organs-at-Risk from
Head-and-Neck CT using Separable Convolutional Neural Network with
Hard-Region-Weighted Loss" - arXiv:2102.01897

Framework : TensorFlow / Keras
Data      : 2D binary (B, H, W, 1) ← sesuai data mandibula Anda
            Multi-class juga didukung (B, H, W, C)

Loss yang diimplementasikan:
    1. exponential_log_dsc_loss  — LDSC (Eq. 3, 4)
    2. exponential_log_ce_loss   — LCross (Eq. 5)
    3. lexp_loss                 — LExp = ωDSC·LDSC + ωCross·LCross (Eq. 2)
    4. ath_weight                — ATH weighting function (Eq. 7, 8)
    5. ath_lexp_loss             — ATH−LExp (proposed Lei et al.) ← UTAMA
    6. ath_tversky_loss          — ATH−Tversky ← NOVELTY untuk Anda
    7. ath_bce_tversky_loss      — ATH−BCE−Tversky ← EXTENDED NOVELTY

Hasil pada mandibula (Table 1, Lei et al.):
    Dice loss   : DSC 85.9%, HD95 3.71mm
    LExp        : DSC 89.3%, HD95 3.16mm
    ATH-LExp    : DSC 91.1%, HD95 2.81mm  ← proposed paper
"""

import tensorflow as tf
from typing import Optional


# ═════════════════════════════════════════════════════════════════
# 1. ATH WEIGHTING FUNCTION  (Eq. 7, 8)
#    Inti novelty Lei et al. — bisa dikombinasikan dengan loss apapun
# ═════════════════════════════════════════════════════════════════

def ath_weight(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    alpha:  float = 0.5,
) -> tf.Tensor:
    """
    Attention to Hard Voxels (ATH) weighting function (Eq. 7).

    wc(x) = exp((pc(x) - gc(x)) / alpha)

    Cara kerja:
        gc=1, pc kecil (miss foreground) → pc-gc < 0 → wc < 1
            → p^w = pc*wc < pc → prediksi "terlihat lebih salah"
            → gradient lebih besar → model dipaksa fokus ke sini

        gc=0, pc besar (false positive) → pc-gc > 0 → wc > 1
            → p^w = pc*wc > pc → prediksi "terlihat lebih salah"
            → gradient lebih besar → model dipaksa koreksi ini

    Args:
        y_true : (B, H, W, C) — ground truth
        y_pred : (B, H, W, C) — predicted probabilities
        alpha  : attention parameter > 0
                 kecil → ATH lebih agresif (fokus ke hard voxel)
                 besar → ATH lebih lemah (mendekati tanpa ATH)
                 paper menggunakan α=0.5 dan α=1.0

    Returns:
        y_pred_weighted : (B, H, W, C) — weighted prediction p^w
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # wc(x) = exp((pc - gc) / alpha)
    w = tf.exp((y_pred - y_true) / alpha)       # (B, H, W, C)

    # p^w_c(x) = pc(x) * wc(x)
    y_pred_weighted = y_pred * w                 # (B, H, W, C)

    # Clip agar tetap valid (tidak melebihi [eps, 1-eps])
    y_pred_weighted = tf.clip_by_value(y_pred_weighted, 1e-7, 1.0 - 1e-7)

    return y_pred_weighted


# ═════════════════════════════════════════════════════════════════
# 2. EXPONENTIAL LOGARITHMIC DSC LOSS  (Eq. 3, 4)
# ═════════════════════════════════════════════════════════════════

def exponential_log_dsc_loss(
    y_true:    tf.Tensor,
    y_pred:    tf.Tensor,
    gamma_dsc: float = 1.0,
    smooth:    float = 1.0,     # ε=1 sesuai paper (additive smoothing)
) -> tf.Tensor:
    """
    Exponential Logarithmic DSC Loss (Eq. 3, 4).

    LDSC = E[(-ln(DSCc))^γDSC]

    DSCc = (2·Σ gc·pc + ε) / (Σ(gc + pc) + ε)

    Berbeda dari Dice loss biasa:
        - Dice biasa     : 1 - DSC
        - Exp-log Dice   : E[(-ln(DSC))^γ]
        - γ > 1 → lebih menekankan kelas dengan DSC rendah (sulit)
        - γ = 1 → standar (tidak ada penekanan ekstra)

    Args:
        y_true    : (B, H, W, C)
        y_pred    : (B, H, W, C) — bisa berupa p^w (ATH-weighted)
        gamma_dsc : focusing parameter (default 1.0 sesuai paper)
        smooth    : ε additive smoothing (default 1.0 sesuai paper)

    Returns:
        Scalar LDSC value.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # Sum over spatial dimensions, keep batch & class
    axes = list(range(1, len(y_true.shape) - 1))   # spatial: [1,2] untuk 2D

    numerator   = 2.0 * tf.reduce_sum(y_true * y_pred, axis=axes) + smooth
    denominator = tf.reduce_sum(y_true + y_pred,        axis=axes) + smooth

    dsc_c = numerator / denominator                 # (B, C)
    dsc_c = tf.clip_by_value(dsc_c, 1e-7, 1.0)

    # (-ln(DSCc))^γ — penalti lebih besar untuk DSC rendah
    loss_c = tf.pow(-tf.math.log(dsc_c), gamma_dsc)  # (B, C)

    return tf.reduce_mean(loss_c)


# ═════════════════════════════════════════════════════════════════
# 3. EXPONENTIAL LOGARITHMIC CE LOSS  (Eq. 5)
# ═════════════════════════════════════════════════════════════════

def exponential_log_ce_loss(
    y_true:      tf.Tensor,
    y_pred:      tf.Tensor,
    class_freqs: Optional[tf.Tensor] = None,
    gamma_cross: float = 1.0,
) -> tf.Tensor:
    """
    Exponential Logarithmic Cross-Entropy Loss (Eq. 5).

    LCross = E{wc · (-ln(pc(x)))^γCross}

    wc = (Σk fk / fc)^0.5 — class-level frequency weight
         menekan kelas yang sering muncul (background dominan)

    Args:
        y_true       : (B, H, W, C)
        y_pred       : (B, H, W, C)
        class_freqs  : (C,) — frekuensi setiap kelas (opsional)
                       jika None, semua kelas dianggap equal weight
        gamma_cross  : focusing parameter (default 1.0)

    Returns:
        Scalar LCross value.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    n_classes = y_true.shape[-1] or tf.shape(y_pred)[-1]

    # Class-level weight wc = (Σk fk / fc)^0.5
    if class_freqs is not None:
        freqs    = tf.cast(class_freqs, tf.float32)
        sum_freq = tf.reduce_sum(freqs)
        wc       = tf.sqrt(sum_freq / (freqs + 1e-7))   # (C,)
        # Normalize agar rata-rata weight = 1
        wc       = wc / tf.reduce_mean(wc)
    else:
        # Hitung frekuensi dari batch saat ini
        axes  = list(range(len(y_true.shape) - 1))      # [0,1,2] untuk 2D
        freqs = tf.reduce_mean(y_true, axis=axes)        # (C,)
        freqs = tf.maximum(freqs, 1e-7)
        sum_f = tf.reduce_sum(freqs)
        wc    = tf.sqrt(sum_f / freqs)
        wc    = wc / tf.reduce_mean(wc)

    # Reshape wc untuk broadcasting: (1, 1, 1, C)
    wc = tf.reshape(wc, [1] * (len(y_true.shape) - 1) + [-1])

    # (-ln(pc))^γ per voxel per class
    log_loss = tf.pow(-tf.math.log(y_pred), gamma_cross)  # (B, H, W, C)

    # Weighted hanya untuk foreground voxels
    weighted = wc * log_loss * y_true                      # (B, H, W, C)

    return tf.reduce_mean(tf.reduce_sum(weighted, axis=-1))


# ═════════════════════════════════════════════════════════════════
# 4. LEXP LOSS  (Eq. 2) — kombinasi tanpa ATH (baseline paper)
# ═════════════════════════════════════════════════════════════════

def lexp_loss(
    y_true:      tf.Tensor,
    y_pred:      tf.Tensor,
    w_dsc:       float = 1.0,
    w_cross:     float = 1.0,
    gamma_dsc:   float = 1.0,
    gamma_cross: float = 1.0,
    class_freqs: Optional[tf.Tensor] = None,
    smooth:      float = 1.0,
) -> tf.Tensor:
    """
    Exponential Logarithmic Loss (Eq. 2) — baseline tanpa ATH.

    LExp = ωDSC · LDSC + ωCross · LCross

    Args:
        y_true      : (B, H, W, C) atau (B, H, W, 1)
        y_pred      : same shape
        w_dsc       : ωDSC (default 1.0 sesuai paper)
        w_cross     : ωCross (default 1.0 sesuai paper)
        gamma_dsc   : γDSC (default 1.0)
        gamma_cross : γCross (default 1.0)
        class_freqs : (C,) opsional
        smooth      : ε (default 1.0)
    """
    l_dsc   = exponential_log_dsc_loss(y_true, y_pred,
                                        gamma_dsc=gamma_dsc, smooth=smooth)
    l_cross = exponential_log_ce_loss(y_true, y_pred,
                                       class_freqs=class_freqs,
                                       gamma_cross=gamma_cross)
    return w_dsc * l_dsc + w_cross * l_cross


# ═════════════════════════════════════════════════════════════════
# 5. ATH − LEXP  (PROPOSED Lei et al.) ← LOSS UTAMA PAPER
# ═════════════════════════════════════════════════════════════════

def ath_lexp_loss(
    y_true:      tf.Tensor,
    y_pred:      tf.Tensor,
    alpha:       float = 0.5,   # α ATH (paper pakai 0.5 dan 1.0)
    w_dsc:       float = 1.0,
    w_cross:     float = 1.0,
    gamma_dsc:   float = 1.0,
    gamma_cross: float = 1.0,
    class_freqs: Optional[tf.Tensor] = None,
    smooth:      float = 1.0,
) -> tf.Tensor:
    """
    ATH − LExp: Attention to Hard Voxels + Exponential Log Loss (Eq. 2–8).

    LOSS UTAMA yang diusulkan Lei et al. 2021.

    ATH hanya diaplikasikan ke LDSC (bukan LCross), sesuai paper:
        p^w = pc * exp((pc - gc) / α)
        L_ATH-LExp = ωDSC · LDSC(p^w) + ωCross · LCross(pc)

    Hasil pada mandibula (StructSeg 2019):
        α=0.5: DSC 91.1%, HD95 2.81mm
        α=1.0: DSC 91.7%, HD95 2.70mm  (Mandible R)

    Args:
        y_true      : (B, H, W, C) atau (B, H, W, 1)
        y_pred      : same shape
        alpha       : ATH attention parameter (0.5 atau 1.0 sesuai paper)
        w_dsc       : ωDSC
        w_cross     : ωCross
        gamma_dsc   : γDSC
        gamma_cross : γCross
        class_freqs : (C,) opsional
        smooth      : ε
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # ATH weighting: hanya untuk LDSC
    y_pred_weighted = ath_weight(y_true, y_pred, alpha=alpha)

    # LDSC dengan weighted prediction
    l_dsc = exponential_log_dsc_loss(
        y_true, y_pred_weighted,
        gamma_dsc=gamma_dsc, smooth=smooth
    )

    # LCross dengan prediksi asli (tanpa ATH — sesuai paper)
    l_cross = exponential_log_ce_loss(
        y_true, y_pred,
        class_freqs=class_freqs,
        gamma_cross=gamma_cross
    )

    return w_dsc * l_dsc + w_cross * l_cross


def make_ath_lexp_loss(alpha: float = 0.5, w_dsc: float = 1.0,
                        w_cross: float = 1.0):
    """Factory function — siap pakai di model.compile(loss=...)."""
    def loss_fn(y_true, y_pred):
        return ath_lexp_loss(y_true, y_pred, alpha=alpha,
                             w_dsc=w_dsc, w_cross=w_cross)
    loss_fn.__name__ = f'ath_lexp_a{alpha}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 6. ATH − TVERSKY  ← NOVELTY UNTUK PENELITIAN ANDA
#    Kombinasi ATH (Lei et al.) + Tversky (loss Anda)
#    Belum pernah dieksplorasi dalam literatur
# ═════════════════════════════════════════════════════════════════

def ath_tversky_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    alpha:  float = 0.5,    # ATH parameter
    t_alpha: float = 0.3,   # Tversky FP weight
    t_beta:  float = 0.7,   # Tversky FN weight (β > α → sensitif FN)
    smooth:  float = 1e-6,
) -> tf.Tensor:
    """
    ATH − Tversky Loss ← NOVELTY Anda.

    Mengintegrasikan ATH weighting dari Lei et al. ke dalam
    Tversky loss yang sudah ada di loss function Anda.

    ATH memaksa model fokus ke hard voxels (boundary, false neg/pos),
    sementara Tversky dengan β > α memastikan sensitivitas tinggi
    terhadap false negative — kombinasi ideal untuk mandibula.

    L_ATH-Tversky = 1 - T(p^w, g)

    dimana:
        p^w = pc · exp((pc - gc) / α)   ← ATH
        T(p^w, g) = (ΣTP + ε) / (ΣTP + t_α·ΣFP + t_β·ΣFN + ε)

    Args:
        y_true  : (B, H, W, 1) binary
        y_pred  : (B, H, W, 1) probabilities
        alpha   : ATH parameter (0.5 = paper default)
        t_alpha : Tversky FP weight (0.3 = loss Anda)
        t_beta  : Tversky FN weight (0.7 = loss Anda)
        smooth  : numerical stability
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # Step 1: Terapkan ATH weighting ke prediksi
    y_pred_w = ath_weight(y_true, y_pred, alpha=alpha)

    # Step 2: Hitung Tversky dengan weighted prediction
    axes = list(range(1, len(y_true.shape)))    # spatial + channel

    tp = tf.reduce_sum(y_true * y_pred_w,              axis=axes)
    fp = tf.reduce_sum((1.0 - y_true) * y_pred_w,     axis=axes)
    fn = tf.reduce_sum(y_true * (1.0 - y_pred_w),     axis=axes)

    tversky_idx = (tp + smooth) / (tp + t_alpha*fp + t_beta*fn + smooth)

    return tf.reduce_mean(1.0 - tversky_idx)


# ═════════════════════════════════════════════════════════════════
# 7. ATH − BCE − TVERSKY  ← EXTENDED NOVELTY
#    Menggabungkan loss function Anda dengan ATH
#    Ini adalah versi upgrade dari bce_tversky_ignore_empty_weight
# ═════════════════════════════════════════════════════════════════

def ath_bce_tversky_ignore_empty(
    y_true:       tf.Tensor,
    y_pred:       tf.Tensor,
    alpha:        float = 0.5,    # ATH parameter
    t_alpha:      float = 0.3,    # Tversky FP weight
    t_beta:       float = 0.7,    # Tversky FN weight
    focal_alpha:  float = 0.25,   # Focal loss alpha
    focal_gamma:  float = 2.0,    # Focal loss gamma
    bce_weight:   float = 0.4,    # bobot BCE
    tversky_weight: float = 0.4,  # bobot Tversky
    focal_weight: float = 0.2,    # bobot Focal
    smooth:       float = 1e-6,
) -> tf.Tensor:
    """
    ATH − BCE − Tversky + Focal + Ignore Empty ← PROPOSED LOSS ANDA.

    Ini adalah upgrade dari bce_tversky_ignore_empty_weight dengan
    menambahkan ATH weighting dari Lei et al. 2021.

    Keunggulan dibanding paper lain:
        vs Li et al. 2025   : single model, tidak butuh ensemble
        vs Chen et al. 2024 : tidak butuh CEM, no arsitektur tambahan
        vs Lei et al. 2021  : ATH dikombinasikan dengan Tversky+Focal
                              bukan LExp, lebih cocok untuk binary

    Komponen:
        1. BCE              — pixel-wise, ignore empty slices
        2. ATH-Tversky      — region overlap + hard voxel focus
        3. Focal per-pixel  — hard example mining

    Args:
        y_true        : (B, H, W, 1) binary ground truth
        y_pred        : (B, H, W, 1) predicted probabilities
        alpha         : ATH attention parameter
        t_alpha       : Tversky false positive weight
        t_beta        : Tversky false negative weight
        focal_alpha   : focal loss balancing factor
        focal_gamma   : focal loss focusing parameter
        bce_weight    : weight untuk BCE component
        tversky_weight: weight untuk Tversky component
        focal_weight  : weight untuk Focal component
        smooth        : numerical stability
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # ── Ignore empty slices mechanism ──────────────────────────
    # has_fg: 1 jika slice punya foreground, 0 jika pure background
    has_fg   = tf.cast(
        tf.reduce_sum(y_true, axis=[1, 2, 3]) > 0, tf.float32
    )                                               # (B,)
    has_fg_b = tf.reshape(has_fg, [-1, 1, 1, 1])   # (B,1,1,1)
    n_valid  = tf.reduce_sum(has_fg) + smooth

    # ── 1. BCE Loss (ignore empty) ──────────────────────────────
    bce_per_pixel = -(
        y_true * tf.math.log(y_pred) +
        (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    )                                               # (B, H, W, 1)
    bce_masked = bce_per_pixel * has_fg_b           # zero out empty slices
    l_bce = tf.math.divide_no_nan(
        tf.reduce_sum(bce_masked), n_valid * tf.cast(
            tf.reduce_prod(tf.shape(y_true)[1:]), tf.float32
        )
    )

    # ── 2. ATH-Tversky Loss (ignore empty) ─────────────────────
    # ATH weighting
    y_pred_w = ath_weight(y_true, y_pred, alpha=alpha)

    axes = [1, 2, 3]
    tp = tf.reduce_sum(y_true * y_pred_w,          axis=axes)  # (B,)
    fp = tf.reduce_sum((1.0-y_true) * y_pred_w,   axis=axes)  # (B,)
    fn = tf.reduce_sum(y_true * (1.0-y_pred_w),   axis=axes)  # (B,)

    tversky_idx = (tp + smooth) / (tp + t_alpha*fp + t_beta*fn + smooth)
    tversky_idx = tversky_idx * has_fg              # ignore empty

    l_tversky = 1.0 - tf.math.divide_no_nan(
        tf.reduce_sum(tversky_idx), n_valid
    )

    # ── 3. Focal Loss per-pixel ─────────────────────────────────
    # Dihitung per-pixel SEBELUM reduction (fix dari versi sebelumnya)
    focal_weight_map = tf.where(
        tf.cast(y_true, tf.bool),
        focal_alpha * tf.pow(1.0 - y_pred, focal_gamma),
        (1.0 - focal_alpha) * tf.pow(y_pred, focal_gamma)
    )
    focal_per_pixel = focal_weight_map * bce_per_pixel   # (B, H, W, 1)
    focal_masked    = focal_per_pixel * has_fg_b
    l_focal = tf.math.divide_no_nan(
        tf.reduce_sum(focal_masked), n_valid * tf.cast(
            tf.reduce_prod(tf.shape(y_true)[1:]), tf.float32
        )
    )

    # ── Combine ─────────────────────────────────────────────────
    total = bce_weight * l_bce + tversky_weight * l_tversky + focal_weight * l_focal

    return total


def make_ath_bce_tversky_loss(
    alpha:        float = 0.5,
    t_alpha:      float = 0.3,
    t_beta:       float = 0.7,
    focal_alpha:  float = 0.25,
    focal_gamma:  float = 2.0,
    bce_weight:   float = 0.4,
    tversky_weight: float = 0.4,
    focal_weight: float = 0.2,
):
    """
    Factory function — siap pakai di model.compile(loss=...).

    Contoh:
        loss_fn = make_ath_bce_tversky_loss(alpha=0.5)
        model.compile(optimizer=optimizer, loss=loss_fn, metrics=[...])
    """
    def loss_fn(y_true, y_pred):
        return ath_bce_tversky_ignore_empty(
            y_true, y_pred,
            alpha=alpha,
            t_alpha=t_alpha, t_beta=t_beta,
            focal_alpha=focal_alpha, focal_gamma=focal_gamma,
            bce_weight=bce_weight,
            tversky_weight=tversky_weight,
            focal_weight=focal_weight,
        )
    loss_fn.__name__ = f'ath_bce_tvk_a{alpha}_ta{t_alpha}_tb{t_beta}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 8. ADAPTIVE ATH — NOVELTY TAMBAHAN
#    α berubah secara adaptif berdasarkan Dice score saat ini
#    Menutup gap Lei et al. (α fixed) sekaligus
# ═════════════════════════════════════════════════════════════════

def adaptive_ath_bce_tversky(
    y_true:       tf.Tensor,
    y_pred:       tf.Tensor,
    alpha_min:    float = 0.3,    # α minimum (ATH paling agresif)
    alpha_max:    float = 1.5,    # α maximum (ATH paling lemah)
    t_alpha:      float = 0.3,
    t_beta:       float = 0.7,
    focal_alpha:  float = 0.25,
    focal_gamma:  float = 2.0,
    bce_weight:   float = 0.4,
    tversky_weight: float = 0.4,
    focal_weight: float = 0.2,
    smooth:       float = 1e-6,
) -> tf.Tensor:
    """
    Adaptive ATH − BCE − Tversky ← EXTENDED NOVELTY.

    α dihitung secara adaptif dari Dice score batch saat ini:
        dice_current = mean DSC dari batch
        α = alpha_min + (alpha_max - alpha_min) * dice_current

    Interpretasi:
        - Awal training: dice rendah → α kecil → ATH agresif
          → model dipaksa fokus ke semua hard voxel
        - Akhir training: dice tinggi → α besar → ATH lemah
          → model sudah bagus, ATH tidak terlalu dominan

    Ini menutup Gap 1 Lei et al.: "α fixed, tidak adaptif per epoch"

    Args:
        y_true     : (B, H, W, 1)
        y_pred     : (B, H, W, 1)
        alpha_min  : α minimum saat Dice=0
        alpha_max  : α maximum saat Dice=1
        (lainnya sama dengan ath_bce_tversky_ignore_empty)
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # Hitung Dice saat ini dari batch — sebagai proxy "kemudahan"
    axes = [1, 2, 3]
    tp_current  = tf.reduce_sum(y_true * y_pred, axis=axes)
    den_current = tf.reduce_sum(y_true + y_pred, axis=axes)
    dice_current = tf.reduce_mean(
        (2.0 * tp_current + smooth) / (den_current + smooth)
    )

    # Adaptive α: linear interpolation berdasarkan Dice
    alpha_adaptive = alpha_min + (alpha_max - alpha_min) * dice_current
    alpha_adaptive = tf.clip_by_value(alpha_adaptive, alpha_min, alpha_max)

    # Gunakan ATH-BCE-Tversky dengan α adaptif
    return ath_bce_tversky_ignore_empty(
        y_true, y_pred,
        alpha=alpha_adaptive,
        t_alpha=t_alpha, t_beta=t_beta,
        focal_alpha=focal_alpha, focal_gamma=focal_gamma,
        bce_weight=bce_weight,
        tversky_weight=tversky_weight,
        focal_weight=focal_weight,
        smooth=smooth,
    )


def make_adaptive_ath_loss(
    alpha_min: float = 0.3,
    alpha_max: float = 1.5,
    t_alpha:   float = 0.3,
    t_beta:    float = 0.7,
):
    """Factory function untuk adaptive ATH loss."""
    def loss_fn(y_true, y_pred):
        return adaptive_ath_bce_tversky(
            y_true, y_pred,
            alpha_min=alpha_min, alpha_max=alpha_max,
            t_alpha=t_alpha, t_beta=t_beta,
        )
    loss_fn.__name__ = f'adaptive_ath_amin{alpha_min}_amax{alpha_max}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# CARA PAKAI — sesuai pola model Anda
# ═════════════════════════════════════════════════════════════════
"""
from Models.UNET2D_512 import UNET2D
import lei2021_loss_functions as lei
import Metrics as mt

IMG_SIZE = 128
spacing  = (1.0, 1.0)

# ──────────────────────────────────────────
# OPSI 1: ATH-LExp (persis Lei et al. 2021)
# ──────────────────────────────────────────
model = UNET2D((IMG_SIZE, IMG_SIZE, 1), ker_init='he_normal', dropout=0.3)
model.compile(
    optimizer   = optimizer,
    loss        = lei.make_ath_lexp_loss(alpha=0.5),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────
# OPSI 2: ATH-Tversky (novelty dasar)
# ──────────────────────────────────────────
ath_tvk = lambda yt, yp: lei.ath_tversky_loss(
    yt, yp, alpha=0.5, t_alpha=0.3, t_beta=0.7
)
ath_tvk.__name__ = 'ath_tversky'

model.compile(
    optimizer   = optimizer,
    loss        = ath_tvk,
    jit_compile = False,
    metrics     = [mt.dice_fg_only, ...]
)

# ──────────────────────────────────────────
# OPSI 3: ATH-BCE-Tversky (proposed Anda)
# ──────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = lei.make_ath_bce_tversky_loss(
                      alpha=0.5,          # ATH parameter
                      t_alpha=0.3,        # Tversky FP weight
                      t_beta=0.7,         # Tversky FN weight
                      bce_weight=0.4,
                      tversky_weight=0.4,
                      focal_weight=0.2,
                  ),
    jit_compile = False,
    metrics     = [mt.dice_fg_only, ...]
)

# ──────────────────────────────────────────
# OPSI 4: Adaptive ATH (novelty terkuat)
# ──────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = lei.make_adaptive_ath_loss(
                      alpha_min=0.3,
                      alpha_max=1.5,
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
#     print("  Lei et al. (2021) — Loss Function Test")
#     print("  Data: 2D binary (B=4, H=128, W=128, C=1)")
#     print("=" * 60)

#     B, H, W, C = 4, 128, 128, 1

#     y_true = tf.cast(
#         tf.random.uniform((B, H, W, C)) > 0.8, tf.float32
#     )
#     y_pred = tf.sigmoid(tf.random.normal((B, H, W, C)))

#     print(f"  y_true shape  : {y_true.shape}")
#     print(f"  y_pred shape  : {y_pred.shape}")
#     print(f"  FG ratio      : {tf.reduce_mean(y_true).numpy():.3f}")
#     print("-" * 60)

#     # Test semua loss
#     tests = {
#         'ATH weight (α=0.5)' : ath_weight(y_true, y_pred, alpha=0.5),
#         'Exp-log DSC'         : exponential_log_dsc_loss(y_true, y_pred),
#         'Exp-log CE'          : exponential_log_ce_loss(y_true, y_pred),
#         'LExp'                : lexp_loss(y_true, y_pred),
#         'ATH-LExp (α=0.5)'   : ath_lexp_loss(y_true, y_pred, alpha=0.5),
#         'ATH-LExp (α=1.0)'   : ath_lexp_loss(y_true, y_pred, alpha=1.0),
#         'ATH-Tversky'         : ath_tversky_loss(y_true, y_pred),
#         'ATH-BCE-Tversky'     : ath_bce_tversky_ignore_empty(y_true, y_pred),
#         'Adaptive ATH'        : adaptive_ath_bce_tversky(y_true, y_pred),
#     }

#     for name, val in tests.items():
#         if len(val.shape) == 0:     # scalar
#             print(f"  {name:<25} : {val.numpy():.6f}")
#         else:                        # tensor (ATH weight)
#             print(f"  {name:<25} : shape={val.shape}, "
#                   f"mean={tf.reduce_mean(val).numpy():.4f}")

#     print("-" * 60)

#     # Test factory functions
#     loss_fn1 = make_ath_lexp_loss(alpha=0.5)
#     loss_fn2 = make_ath_bce_tversky_loss(alpha=0.5)
#     loss_fn3 = make_adaptive_ath_loss()

#     print(f"  Factory ATH-LExp      : {loss_fn1(y_true, y_pred).numpy():.6f}")
#     print(f"  Factory ATH-BCE-Tvk   : {loss_fn2(y_true, y_pred).numpy():.6f}")
#     print(f"  Factory Adaptive ATH  : {loss_fn3(y_true, y_pred).numpy():.6f}")

#     print("=" * 60)
#     print("  Semua loss Lei et al. 2021 berhasil dihitung.")
#     print("=" * 60)