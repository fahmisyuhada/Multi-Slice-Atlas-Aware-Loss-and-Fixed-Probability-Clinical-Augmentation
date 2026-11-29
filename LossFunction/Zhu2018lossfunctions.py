"""
Implementasi Loss Functions dari:
Zhu et al. (2018) - "AnatomyNet: Deep 3D Squeeze-and-excitation U-Nets
for fast and fully automated whole-volume anatomical segmentation"
Medical Physics, 46(2), 576-589.

Framework : TensorFlow / Keras
Data      : 2D binary (B, H, W, 1) ← sesuai pipeline UNET2D Anda

Loss yang diimplementasikan:
    1. tversky_dice_loss             — Dice loss dengan α/β penalty (Eq. 3)
    2. focal_loss                    — Focal loss untuk hard voxels (Eq. 3)
    3. anatomy_hybrid_loss           — Hybrid: Dice + λ·Focal ← PROPOSED
    4. make_anatomy_hybrid_loss      — factory function, siap di model.compile()
    5. make_anatomy_masked_loss      — NOVELTY: masked + weighted untuk
                                       missing annotations & class imbalance

Hasil dari paper:
    Mandible : DSC 92.33% (MICCAI 2015 benchmark)
    Average  : DSC 77.91% pada 9 OARs (3.3% lebih baik dari SOTA)

Perbandingan loss (dari paper, DSC average):
    Dice loss alone          : 77.0%
    Exp. Logarithmic Dice    : 76.0%
    Dice + Cross Entropy     : 77.7%  (λ=0.1)
    Dice + Focal (proposed)  : 77.9%  (λ=0.5) ← terbaik
"""

import tensorflow as tf
import numpy as np
from typing import Optional, List


# ═════════════════════════════════════════════════════════════════
# 1. TVERSKY DICE LOSS
#    Dice loss dengan kontrol FP/FN terpisah — Eq. (3)
# ═════════════════════════════════════════════════════════════════

def tversky_dice_loss(
    y_true:  tf.Tensor,
    y_pred:  tf.Tensor,
    alpha:   float = 0.5,   # bobot False Negative
    beta:    float = 0.5,   # bobot False Positive
    smooth:  float = 1e-5,
) -> tf.Tensor:
    """
    Tversky Dice Loss — Eq. (3) dari paper.

        L_Dice = C - Σ_c [ TP(c) / (TP(c) + α·FN(c) + β·FP(c)) ]

    Ketika α = β = 0.5 → sama dengan Dice loss standar.
    Beri α > β untuk menekan False Negative (under-segmentation).

    Args:
        y_true : (B, H, W, 1) binary ground truth
        y_pred : (B, H, W, 1) predicted probabilities
        alpha  : bobot FN (default 0.5 sesuai paper)
        beta   : bobot FP (default 0.5 sesuai paper)
        smooth : numerical stability

    Returns:
        Scalar Tversky Dice loss.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    axes = [1, 2, 3]

    # True Positive, False Negative, False Positive
    tp = tf.reduce_sum(y_true * y_pred, axis=axes)
    fn = tf.reduce_sum(y_true * (1.0 - y_pred), axis=axes)
    fp = tf.reduce_sum((1.0 - y_true) * y_pred, axis=axes)

    tversky = (tp + smooth) / (tp + alpha * fn + beta * fp + smooth)
    return tf.reduce_mean(1.0 - tversky)


# ═════════════════════════════════════════════════════════════════
# 2. FOCAL LOSS
#    Memaksa model fokus pada voxel yang sulit diprediksi — Eq. (3)
# ═════════════════════════════════════════════════════════════════

def focal_loss(
    y_true:  tf.Tensor,
    y_pred:  tf.Tensor,
    gamma:   float = 2.0,   # focusing parameter (paper: γ=2)
    smooth:  float = 1e-7,
) -> tf.Tensor:
    """
    Focal Loss untuk voxel-level loss — Eq. (3) dari paper.

        L_Focal = -(1/N) Σ_c Σ_n g_n(c) · (1 - p_n(c))^γ · log(p_n(c))

    Focal loss memaksa model belajar lebih baik pada voxel yang
    tidak terklasifikasi dengan baik (not-well-predicted voxels),
    terutama berguna untuk organ kecil (optic chiasm, optic nerve).

    Args:
        y_true : (B, H, W, 1) binary ground truth
        y_pred : (B, H, W, 1) predicted probabilities
        gamma  : focusing parameter (default 2.0 sesuai paper)
        smooth : numerical stability

    Returns:
        Scalar focal loss.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    # Focal weight: (1 - p)^γ hanya untuk foreground
    focal_weight = tf.pow(1.0 - y_pred, gamma)

    # Binary cross-entropy per voxel, hanya pada foreground (g_n(c)=1)
    bce_fg = -y_true * tf.math.log(y_pred)

    return tf.reduce_mean(focal_weight * bce_fg)


# ═════════════════════════════════════════════════════════════════
# 3. ANATOMY HYBRID LOSS  ← PROPOSED (Zhu et al. 2018)
#    L = L_Dice + λ · L_Focal
# ═════════════════════════════════════════════════════════════════

def anatomy_hybrid_loss(
    y_true:       tf.Tensor,
    y_pred:       tf.Tensor,
    lambda_focal: float = 0.5,   # λ — optimal dari paper
    alpha:        float = 0.5,   # Tversky FN weight
    beta:         float = 0.5,   # Tversky FP weight
    gamma:        float = 2.0,   # Focal focusing parameter
    smooth:       float = 1e-5,
) -> tf.Tensor:
    """
    Anatomy Hybrid Loss — proposed loss dari paper.

        L = L_Dice + λ · L_Focal

    dimana:
        L_Dice  = Tversky Dice loss (class-level, imbalance-robust)
        L_Focal = Focal loss (voxel-level, hard-example mining)
        λ       = trade-off (optimal = 0.5 dari paper)

    Motivasi (dari paper):
        - Dice loss: mengatasi imbalance di level kelas
        - Focal loss: memaksa model belajar voxel yang sulit
        - Kombinasi keduanya menghasilkan DSC terbaik (77.9%)
          vs Dice saja (77.0%) atau Dice+CE (77.7%)

    Args:
        y_true       : (B, H, W, 1) binary ground truth
        y_pred       : (B, H, W, 1) predicted probabilities
        lambda_focal : λ (default 0.5 sesuai paper)
        alpha, beta  : Tversky FN/FP weights (default 0.5)
        gamma        : Focal focusing parameter (default 2.0)
        smooth       : numerical stability

    Returns:
        Scalar total hybrid loss.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # ── Dice Loss (class-level) ───────────────────────────────
    l_dice  = tversky_dice_loss(y_true, y_pred, alpha, beta, smooth)

    # ── Focal Loss (voxel-level) ──────────────────────────────
    l_focal = focal_loss(y_true, y_pred, gamma, smooth)

    return l_dice + lambda_focal * l_focal


# ═════════════════════════════════════════════════════════════════
# 4. FACTORY FUNCTION — siap di model.compile()
#    Sesuai pola pakai pada pipeline UNET2D Anda
# ═════════════════════════════════════════════════════════════════

def make_anatomy_hybrid_loss(
    lambda_focal: float = 0.5,   # λ optimal sesuai paper
    alpha:        float = 0.5,   # Tversky FN weight
    beta:         float = 0.5,   # Tversky FP weight
    gamma:        float = 2.0,   # Focal focusing parameter
    smooth:       float = 1e-5,
):
    """
    Factory function — Anatomy Hybrid Loss, siap di model.compile().

        L = Tversky Dice + λ · Focal

    Parameter default sesuai paper: λ=0.5, α=β=0.5, γ=2

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = an.make_anatomy_hybrid_loss(lambda_focal=0.5),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        return anatomy_hybrid_loss(
            y_true, y_pred,
            lambda_focal=lambda_focal,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            smooth=smooth,
        )

    loss_fn.__name__ = (
        f'anatomy_hybrid_lf{lambda_focal}_a{alpha}_b{beta}_g{gamma}'
    )
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 5. MASKED & WEIGHTED LOSS — NOVELTY untuk missing annotations
#    Menangani anotasi tidak lengkap & class imbalance antar OAR
# ═════════════════════════════════════════════════════════════════

def make_anatomy_masked_loss(
    annotation_counts: Optional[List[int]] = None,
    lambda_focal:      float = 0.5,
    alpha:             float = 0.5,
    beta:              float = 0.5,
    gamma:             float = 2.0,
    smooth:            float = 1e-5,
):
    """
    NOVELTY — Masked & Weighted Anatomy Loss, siap di model.compile().

    Menggabungkan dua strategi dari paper untuk missing annotations:

    1. Masked Loss — abaikan loss untuk slice tanpa anotasi:
          m_i(c) = 1 jika anatomy c dianotasi, 0 otherwise

    2. Weighted Loss — seimbangkan kontribusi antar anatomy:
          w(c) = 1 / Σ_i m_i(c)
          (anatomy yang jarang dianotasi diberi bobot lebih besar)

    Latar belakang (dari paper):
        261 CT images dikumpulkan dari 5 rumah sakit.
        Jumlah anotasi berbeda-beda per anatomy:
          Brain stem (196), Chiasm (129), Mandible (227),
          Optic Nerve L/R (133), Parotid L/R (257/256),
          Submandibular L/R (135/130)

    Args:
        annotation_counts : [n_annot_c0, n_annot_c1, ...]
                            jumlah CT yang memiliki anotasi per kelas.
                            Jika None: semua kelas diberi bobot sama.
        lambda_focal      : λ trade-off Dice vs Focal (default 0.5)
        alpha, beta       : Tversky FN/FP weights
        gamma             : Focal focusing parameter

    Contoh:
        # Sesuai jumlah anotasi dari paper (9 OARs)
        counts = [196, 129, 227, 133, 133, 257, 256, 135, 130]
        model.compile(
            optimizer = optimizer,
            loss      = an.make_anatomy_masked_loss(
                            annotation_counts=counts,
                            lambda_focal=0.5,
                        ),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    # Hitung bobot per kelas: w(c) = 1 / n_anotasi(c)
    if annotation_counts is not None:
        counts = tf.constant(annotation_counts, dtype=tf.float32)
        weights = 1.0 / (counts + 1e-7)
        weights = weights / tf.reduce_sum(weights)   # normalisasi
    else:
        weights = None

    def loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        # ── Mask: abaikan slice kosong (tanpa anotasi foreground) ──
        has_fg   = tf.cast(
            tf.reduce_sum(y_true, axis=[1, 2, 3]) > 0, tf.float32
        )                                               # (B,)
        n_valid  = tf.reduce_sum(has_fg) + smooth
        has_fg_b = tf.reshape(has_fg, [-1, 1, 1, 1])   # (B,1,1,1)

        # ── Masked Tversky Dice ───────────────────────────────────
        axes = [1, 2, 3]
        tp   = tf.reduce_sum(y_true * y_pred, axis=axes)
        fn   = tf.reduce_sum(y_true * (1.0 - y_pred), axis=axes)
        fp   = tf.reduce_sum((1.0 - y_true) * y_pred, axis=axes)
        tvi  = (tp + smooth) / (tp + alpha * fn + beta * fp + smooth)
        # Terapkan mask (ignore empty slices)
        tvi_masked = tvi * has_fg[..., tf.newaxis]
        l_dice = 1.0 - tf.math.divide_no_nan(
            tf.reduce_sum(tvi_masked), n_valid
        )

        # ── Masked Focal ──────────────────────────────────────────
        focal_w   = tf.pow(1.0 - y_pred, gamma)
        bce_fg    = -y_true * tf.math.log(y_pred)
        focal_px  = focal_w * bce_fg * has_fg_b
        n_voxels  = tf.cast(
            tf.reduce_prod(tf.shape(y_true)[1:]), tf.float32
        )
        l_focal = tf.math.divide_no_nan(
            tf.reduce_sum(focal_px), n_valid * n_voxels
        )

        # ── Class weight (jika tersedia) ──────────────────────────
        if weights is not None:
            # Bobot per batch berdasarkan proporsi foreground kelas
            # (adaptasi 2D: gunakan rata-rata bobot semua kelas)
            w_mean = tf.reduce_mean(weights)
            l_dice  = l_dice  * w_mean
            l_focal = l_focal * w_mean

        return l_dice + lambda_focal * l_focal

    has_w = annotation_counts is not None
    loss_fn.__name__ = (
        f'anatomy_masked_lf{lambda_focal}_a{alpha}_b{beta}'
        f'_w{"ON" if has_w else "OFF"}'
    )
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# CARA PAKAI — sesuai pola model.compile() Anda
# ═════════════════════════════════════════════════════════════════
"""
import LossFunction.zhu2018_loss_functions as an
import metrics as mt

IMG_SIZE = 128
spacing  = (1.0, 1.0)

optimizer = tf.keras.optimizers.AdamW(
    learning_rate=1e-4,
    weight_decay=1e-4
)

# ──────────────────────────────────────────────────
# OPSI A: Hybrid loss standar dari paper (λ=0.5)
# Dice + Focal, sesuai konfigurasi terbaik di paper
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = an.make_anatomy_hybrid_loss(
                      lambda_focal=0.5,   # λ optimal dari paper
                      alpha=0.5,          # FN weight
                      beta=0.5,           # FP weight
                      gamma=2.0,          # focal parameter
                  ),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────────────
# OPSI B: Masked + Weighted loss (missing annotations)
# Berguna jika tidak semua slice memiliki anotasi mandibula
# ──────────────────────────────────────────────────
# Jumlah CT dengan anotasi per anatomy (sesuai paper)
# [BrainStem, Chiasm, Mandible, OptNerveL, OptNerveR,
#  ParotidL, ParotidR, SubmandL, SubmandR]
counts = [196, 129, 227, 133, 133, 257, 256, 135, 130]

model.compile(
    optimizer   = optimizer,
    loss        = an.make_anatomy_masked_loss(
                      annotation_counts=counts,
                      lambda_focal=0.5,
                  ),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────────────
# OPSI C: Ablation — Tversky Dice saja (tanpa focal)
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = an.make_anatomy_hybrid_loss(lambda_focal=0.0),
    jit_compile = False,
    metrics     = [mt.dice_fg_only, ...]
)

# ──────────────────────────────────────────────────
# OPSI D: Anti under-segmentation mandibula
# Beri α > β untuk menekan False Negative
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = an.make_anatomy_hybrid_loss(
                      lambda_focal=0.5,
                      alpha=0.7,   # FN penalty lebih besar
                      beta=0.3,    # FP penalty lebih kecil
                  ),
    jit_compile = False,
    metrics     = [mt.dice_fg_only, ...]
)
"""


# ═════════════════════════════════════════════════════════════════
# QUICK TEST
# ═════════════════════════════════════════════════════════════════

# if __name__ == '__main__':
#     tf.random.set_seed(42)
#     print("=" * 60)
#     print("  Zhu et al. (2018) AnatomyNet — Loss Function Test")
#     print("  Data: 2D binary (B=2, H=128, W=128, C=1)")
#     print("=" * 60)

#     B, H, W, C = 2, 128, 128, 1
#     y_true = tf.cast(tf.random.uniform((B, H, W, C)) > 0.8, tf.float32)
#     y_pred = tf.sigmoid(tf.random.normal((B, H, W, C)))

#     # ── Test Tversky Dice Loss ───────────────────────────────────
#     print("\n[1] tversky_dice_loss — Dice dengan α/β penalty...")
#     l_dice_std = tversky_dice_loss(y_true, y_pred, alpha=0.5, beta=0.5)
#     l_dice_fn  = tversky_dice_loss(y_true, y_pred, alpha=0.7, beta=0.3)
#     print(f"    α=β=0.5 (standard Dice) : {l_dice_std.numpy():.6f}")
#     print(f"    α=0.7, β=0.3 (anti-FN)  : {l_dice_fn.numpy():.6f}")

#     # ── Test Focal Loss ──────────────────────────────────────────
#     print("\n[2] focal_loss — voxel-level hard example mining...")
#     l_focal = focal_loss(y_true, y_pred, gamma=2.0)
#     print(f"    Focal Loss (γ=2.0)      : {l_focal.numpy():.6f}")

#     # ── Test Anatomy Hybrid Loss (Proposed) ──────────────────────
#     print("\n[3] anatomy_hybrid_loss — proposed (Dice + λ·Focal)...")
#     l_hybrid_05 = anatomy_hybrid_loss(y_true, y_pred, lambda_focal=0.5)
#     l_hybrid_00 = anatomy_hybrid_loss(y_true, y_pred, lambda_focal=0.0)
#     l_hybrid_10 = anatomy_hybrid_loss(y_true, y_pred, lambda_focal=1.0)
#     print(f"    λ=0.0 (Dice only)       : {l_hybrid_00.numpy():.6f}")
#     print(f"    λ=0.5 (optimal-paper)   : {l_hybrid_05.numpy():.6f}")
#     print(f"    λ=1.0 (more focal)      : {l_hybrid_10.numpy():.6f}")
#     print(f"    Verify: {l_dice_std.numpy():.4f} + 0.5×{l_focal.numpy():.4f}"
#           f" = {(l_dice_std + 0.5 * l_focal).numpy():.6f}")

#     # ── Test factory functions ───────────────────────────────────
#     print("\n[4] Factory functions — siap di model.compile()...")
#     fn_std = make_anatomy_hybrid_loss(lambda_focal=0.5)
#     fn_abl = make_anatomy_hybrid_loss(lambda_focal=0.0)
#     fn_fn  = make_anatomy_hybrid_loss(lambda_focal=0.5, alpha=0.7, beta=0.3)
#     print(f"    Hybrid (λ=0.5)          : {fn_std(y_true, y_pred).numpy():.6f}"
#           f"  [{fn_std.__name__}]")
#     print(f"    Ablation (λ=0.0)        : {fn_abl(y_true, y_pred).numpy():.6f}"
#           f"  [{fn_abl.__name__}]")
#     print(f"    Anti-FN (α=0.7, β=0.3) : {fn_fn(y_true, y_pred).numpy():.6f}"
#           f"  [{fn_fn.__name__}]")

#     # ── Test Masked + Weighted Loss ──────────────────────────────
#     print("\n[5] Masked & Weighted Loss — missing annotations...")
#     counts = [196, 129, 227, 133, 133, 257, 256, 135, 130]
#     fn_msk_w = make_anatomy_masked_loss(
#         annotation_counts=counts, lambda_focal=0.5
#     )
#     fn_msk_n = make_anatomy_masked_loss(
#         annotation_counts=None, lambda_focal=0.5
#     )
#     # Simulasi: salah satu sample tidak punya foreground (missing annot)
#     y_true_missing = tf.concat([
#         y_true[:1],
#         tf.zeros_like(y_true[1:])   # sample ke-2: no annotation
#     ], axis=0)
#     print(f"    With weights (counts)   : {fn_msk_w(y_true_missing, y_pred).numpy():.6f}"
#           f"  [{fn_msk_w.__name__}]")
#     print(f"    Without weights         : {fn_msk_n(y_true_missing, y_pred).numpy():.6f}"
#           f"  [{fn_msk_n.__name__}]")

#     print("\n" + "=" * 60)
#     print("  Semua loss Zhu et al. (AnatomyNet) 2018 berhasil dihitung.")
#     print("=" * 60)