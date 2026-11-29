"""
Implementasi Loss Functions dari:
Xu et al. (2021) - "A 3D segmentation network of mandible from CT scan
with combination of multiple convolutional modules and edge supervision
in mandibular reconstruction"
Computers in Biology and Medicine, 138, 104925.

Framework : TensorFlow / Keras
Data      : 2D binary (B, H, W, 1) ← sesuai pipeline UNET2D Anda

Loss yang diimplementasikan:
    1. Sobel2D                      — ekstraksi edge 2D (Eq. 5–7, adaptasi 2D)
    2. dice_loss                    — region loss (Eq. 4)
    3. focal_edge_loss              — edge loss dengan focal weighting (Eq. 8)
    4. mandible_loss                — gabungan region + edge (Eq. 9) ← PROPOSED
    5. make_mandible_loss           — factory function, siap di model.compile()
    6. make_mandible_loss_weighted  — NOVELTY: weighted Dice + sensitivity term
                                      untuk menekan under-segmentation MTI

Hasil dari paper:
    Non-MTI : Dice 97.98%, ASD 0.061 mm, 95HD 0.484 mm
    MTI     : Dice 96.90%, ASD 0.162 mm, 95HD 1.161 mm
"""

import tensorflow as tf
import numpy as np
from typing import Optional, Tuple


# ═════════════════════════════════════════════════════════════════
# 1. SOBEL 2D — ekstraksi edge dari mask 2D
#    Adaptasi 2D dari Eq. (5), (6), (7) pada paper
#    (Paper asli 3D; ini versi 2D sesuai data slice Anda)
# ═════════════════════════════════════════════════════════════════

def _get_sobel_kernels_2d():
    """
    Membuat kernel Sobel 2D horizontal (Sx) dan vertikal (Sy).
    Adaptasi 2D dari Eq. (5) dan (6).

    Returns:
        Sx : (3, 3, 1, 1) tf.Tensor — filter horizontal
        Sy : (3, 3, 1, 1) tf.Tensor — filter vertikal
    """
    Sx = tf.constant([
        [-1.,  0.,  1.],
        [-2.,  0.,  2.],
        [-1.,  0.,  1.],
    ], dtype=tf.float32)                                         # (3, 3)
    Sx = tf.reshape(Sx, [3, 3, 1, 1])                           # (H,W,in,out)

    Sy = tf.constant([
        [-1., -2., -1.],
        [ 0.,  0.,  0.],
        [ 1.,  2.,  1.],
    ], dtype=tf.float32)
    Sy = tf.reshape(Sy, [3, 3, 1, 1])

    return Sx, Sy


def extract_edge_2d(mask: tf.Tensor, threshold: float = 0.5) -> tf.Tensor:
    """
    Ekstraksi edge dari mask 2D menggunakan Sobel filter.
    Adaptasi 2D dari Eq. (7): E = sqrt((Sx*I)² + (Sy*I)²)

    Args:
        mask      : (B, H, W, 1) float — binary mask (0 atau 1)
        threshold : threshold binarisasi edge hasil Sobel

    Returns:
        edge_bin  : (B, H, W, 1) float — binary edge map
    """
    Sx, Sy = _get_sobel_kernels_2d()

    gx   = tf.nn.conv2d(mask, Sx, strides=1, padding='SAME')   # (Sx * I)
    gy   = tf.nn.conv2d(mask, Sy, strides=1, padding='SAME')   # (Sy * I)
    edge = tf.sqrt(gx ** 2 + gy ** 2 + 1e-8)                   # L2-norm — Eq.(7)

    edge_bin = tf.cast(edge > threshold, tf.float32)            # binarisasi
    return edge_bin


# ═════════════════════════════════════════════════════════════════
# 2. REGION LOSS: DICE COEFFICIENT LOSS
#    Evaluasi overlap prediksi vs ground truth — Eq. (4)
# ═════════════════════════════════════════════════════════════════

def dice_loss(
    y_true:  tf.Tensor,
    y_pred:  tf.Tensor,
    smooth:  float = 1e-5,
) -> tf.Tensor:
    """
    Dice Coefficient Loss — Eq. (4).

        LossRegion = 1 - (2 * Σ(p·g)) / (Σp² + Σg²)

    dimana:
        p = prediksi segmentasi (probabilitas)
        g = ground truth (binary)

    Args:
        y_true : (B, H, W, 1) binary ground truth
        y_pred : (B, H, W, 1) predicted probabilities
        smooth : numerical stability

    Returns:
        Scalar Dice loss.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    axes  = [1, 2, 3]
    inter = tf.reduce_sum(y_true * y_pred, axis=axes)
    sum_sq = (tf.reduce_sum(y_true ** 2, axis=axes) +
              tf.reduce_sum(y_pred ** 2, axis=axes))

    dice = (2.0 * inter + smooth) / (sum_sq + smooth)
    return tf.reduce_mean(1.0 - dice)


# ═════════════════════════════════════════════════════════════════
# 3. EDGE LOSS: FOCAL LOSS PADA EDGE PREDICTION
#    Mengatasi class imbalance MTI/Non-MTI — Eq. (8)
# ═════════════════════════════════════════════════════════════════

def focal_edge_loss(
    edge_gt:   tf.Tensor,
    edge_pred: tf.Tensor,
    alpha:     float = 0.25,
    gamma:     float = 2.0,
    smooth:    float = 1e-7,
) -> tf.Tensor:
    """
    Focal Loss untuk prediksi edge — Eq. (8).

        LossEdge = -αt · (1 - p_Et)^γ · log(p_Et)

    Focal loss dipilih karena edge voxel jauh lebih sedikit
    dari non-edge (class imbalance berat).

    Parameter default sesuai paper:
        αt = 0.25,  γ = 2

    Args:
        edge_gt   : (B, H, W, 1) binary edge dari Sobel GT
        edge_pred : (B, H, W, 1) predicted edge probability
        alpha     : αt — weighting factor
        gamma     : γ  — focusing parameter
        smooth    : numerical stability

    Returns:
        Scalar focal edge loss.
    """
    edge_gt   = tf.cast(edge_gt,   tf.float32)
    edge_pred = tf.cast(edge_pred, tf.float32)
    edge_pred = tf.clip_by_value(edge_pred, smooth, 1.0 - smooth)

    # Binary cross-entropy per pixel
    bce = -(edge_gt * tf.math.log(edge_pred) +
            (1.0 - edge_gt) * tf.math.log(1.0 - edge_pred))

    # Focal weight: αt · (1 - p_t)^γ
    p_t          = tf.where(tf.cast(edge_gt, tf.bool), edge_pred, 1.0 - edge_pred)
    focal_weight = alpha * (1.0 - p_t) ** gamma

    return tf.reduce_mean(focal_weight * bce)


# ═════════════════════════════════════════════════════════════════
# 4. TOTAL LOSS: REGION + EDGE  ← PROPOSED (Xu et al. 2021)
#    Eq. (9): Loss = LossRegion + λ · LossEdge
# ═════════════════════════════════════════════════════════════════

def mandible_loss(
    y_true:         tf.Tensor,
    y_pred:         tf.Tensor,
    lambda_edge:    float = 10.0,
    alpha:          float = 0.25,
    gamma:          float = 2.0,
    edge_threshold: float = 0.5,
    smooth:         float = 1e-5,
) -> tf.Tensor:
    """
    Total Loss — Eq. (9) dari paper.

        Loss = LossRegion + λ · LossEdge

    dimana:
        LossRegion = Dice coefficient loss          (Eq. 4)
        LossEdge   = Focal loss pada edge voxel     (Eq. 8)
        λ          = bobot edge loss (default 10)

    Parameter default sesuai paper:
        λ = 10,  αt = 0.25,  γ = 2

    Args:
        y_true      : (B, H, W, 1) binary ground truth
        y_pred      : (B, H, W, 1) predicted probabilities
        lambda_edge : λ — bobot edge loss
        alpha       : αt focal loss
        gamma       : γ  focal loss
        edge_threshold : threshold binarisasi edge GT

    Returns:
        Scalar total loss.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # ── Region Loss (Dice) — Eq. (4) ──────────────────────────
    l_region = dice_loss(y_true, y_pred, smooth)

    # ── Ekstrak edge GT via Sobel 2D — Eq. (5)–(7) ───────────
    gt_edge  = extract_edge_2d(y_true, threshold=edge_threshold)

    # ── Edge Loss (Focal) — Eq. (8) ───────────────────────────
    l_edge   = focal_edge_loss(gt_edge, y_pred, alpha, gamma, smooth)

    # ── Total — Eq. (9) ───────────────────────────────────────
    return l_region + lambda_edge * l_edge


# ═════════════════════════════════════════════════════════════════
# 5. FACTORY FUNCTION — siap di model.compile()
#    Sesuai pola pakai pada Tong2019lossfunctions Anda
# ═════════════════════════════════════════════════════════════════

def make_mandible_loss(
    lambda_edge:    float = 10.0,   # λ — sesuai paper
    alpha:          float = 0.25,   # αt focal loss
    gamma:          float = 2.0,    # γ  focal loss
    edge_threshold: float = 0.5,
    smooth:         float = 1e-5,
):
    """
    Factory function — Loss standar Xu et al. 2021, siap di model.compile().

        Loss = Dice + λ · FocalEdge

    Parameter default sesuai paper: λ=10, αt=0.25, γ=2

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = xu.make_mandible_loss(lambda_edge=10.0),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        return mandible_loss(
            y_true, y_pred,
            lambda_edge=lambda_edge,
            alpha=alpha,
            gamma=gamma,
            edge_threshold=edge_threshold,
            smooth=smooth,
        )

    loss_fn.__name__ = f'mandible_le{lambda_edge}_a{alpha}_g{gamma}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 6. NOVELTY: CLASS-WEIGHTED MANDIBLE LOSS
#    Weighted Dice + Sensitivity term untuk menekan under-seg MTI
# ═════════════════════════════════════════════════════════════════

def make_mandible_loss_weighted(
    lambda_edge:    float = 10.0,
    alpha:          float = 0.25,
    gamma:          float = 2.0,
    w_fg:           float = 0.8,    # bobot foreground (mandibula)
    w_sensitivity:  float = 0.5,    # bobot sensitivity term
    edge_threshold: float = 0.5,
    smooth:         float = 1e-5,
):
    """
    NOVELTY — Class-Weighted Mandible Loss, siap di model.compile().

    Menggabungkan:
        1. Weighted Dice   — beri bobot lebih pada kelas mandibula/MTI
        2. FocalEdge       — edge loss dengan focal weighting (Eq. 8)
        3. Sensitivity     — penalti under-segmentation (FN besar)

        Loss = w_fg·Dice_fg + (1-w_fg)·Dice_bg
             + λ · FocalEdge
             + w_sensitivity · (1 - Sensitivity)

    Latar belakang:
        Paper menyebut MTI lebih rendah Dice-nya (96.90%) vs Non-MTI
        (97.98%) karena tumor menghancurkan struktur mandibula.
        Loss ini memberi penalti lebih besar pada false negative.

    Args:
        lambda_edge   : λ — bobot edge loss (default 10)
        alpha, gamma  : parameter focal loss
        w_fg          : bobot kelas foreground (0.5–0.9)
        w_sensitivity : bobot sensitivity term

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = xu.make_mandible_loss_weighted(
                            lambda_edge=10.0,
                            w_fg=0.8,
                            w_sensitivity=0.5,
                        ),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    w_bg = 1.0 - w_fg

    def loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        axes = [1, 2, 3]

        # ── Weighted Dice (FG + BG terpisah) ─────────────────
        inter_fg = tf.reduce_sum(y_true * y_pred, axis=axes)
        sq_fg    = (tf.reduce_sum(y_true ** 2, axis=axes) +
                    tf.reduce_sum(y_pred ** 2, axis=axes))
        dice_fg  = (2.0 * inter_fg + smooth) / (sq_fg + smooth)

        y_true_bg = 1.0 - y_true
        y_pred_bg = 1.0 - y_pred
        inter_bg  = tf.reduce_sum(y_true_bg * y_pred_bg, axis=axes)
        sq_bg     = (tf.reduce_sum(y_true_bg ** 2, axis=axes) +
                     tf.reduce_sum(y_pred_bg ** 2, axis=axes))
        dice_bg   = (2.0 * inter_bg + smooth) / (sq_bg + smooth)

        l_region = (w_fg * tf.reduce_mean(1.0 - dice_fg) +
                    w_bg * tf.reduce_mean(1.0 - dice_bg))

        # ── Sensitivity term — anti under-segmentation MTI ───
        tp          = tf.reduce_sum(y_true * y_pred, axis=axes)
        fn          = tf.reduce_sum(y_true * (1.0 - y_pred), axis=axes)
        sensitivity = (tp + smooth) / (tp + fn + smooth)
        l_sens      = tf.reduce_mean(1.0 - sensitivity)

        # ── Edge Loss (Focal) — Eq. (8) ───────────────────────
        gt_edge  = extract_edge_2d(y_true, threshold=edge_threshold)
        l_edge   = focal_edge_loss(gt_edge, y_pred, alpha, gamma)

        return l_region + lambda_edge * l_edge + w_sensitivity * l_sens

    loss_fn.__name__ = (
        f'mandible_weighted_le{lambda_edge}_wfg{w_fg}_ws{w_sensitivity}'
    )
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# CARA PAKAI — sesuai pola model.compile() Anda
# ═════════════════════════════════════════════════════════════════
"""
import LossFunction.xu2021_loss_functions as xu
import metrics as mt

IMG_SIZE = 128
spacing  = (1.0, 1.0)

optimizer = tf.keras.optimizers.AdamW(
    learning_rate=1e-4,
    weight_decay=1e-4
)

# ──────────────────────────────────────────────────
# OPSI A: Loss standar dari paper (Eq. 9)
# λ=10, αt=0.25, γ=2 (sesuai paper)
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = xu.make_mandible_loss(
                      lambda_edge=10.0,
                      alpha=0.25,
                      gamma=2.0,
                  ),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────────────
# OPSI B: Loss dengan bobot kelas (NOVELTY)
# Berguna jika MTI dominan under-segmented
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = xu.make_mandible_loss_weighted(
                      lambda_edge=10.0,
                      w_fg=0.8,           # beri bobot lebih ke mandibula
                      w_sensitivity=0.5,  # anti under-segmentation
                  ),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────────────
# OPSI C: Ablation — hanya Dice tanpa edge loss
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = xu.make_mandible_loss(lambda_edge=0.0),  # λ=0 → edge diabaikan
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
#     print("  Xu et al. (2021) — Loss Function Test")
#     print("  Data: 2D binary (B=2, H=128, W=128, C=1)")
#     print("=" * 60)

#     B, H, W, C = 2, 128, 128, 1
#     y_true = tf.cast(tf.random.uniform((B, H, W, C)) > 0.8, tf.float32)
#     y_pred = tf.sigmoid(tf.random.normal((B, H, W, C)))

#     # ── Test Sobel 2D ────────────────────────────────────────────
#     print("\n[1] Sobel2D — ekstraksi edge...")
#     edge = extract_edge_2d(y_true)
#     print(f"    Mask  shape : {y_true.shape}")
#     print(f"    Edge  shape : {edge.shape}")
#     print(f"    Edge  max   : {tf.reduce_max(edge).numpy():.4f}  (harus > 0)")

#     # ── Test DiceLoss ────────────────────────────────────────────
#     print("\n[2] dice_loss — region loss (Eq. 4)...")
#     l_dice = dice_loss(y_true, y_pred)
#     print(f"    DiceLoss    : {l_dice.numpy():.6f}")

#     # ── Test FocalEdgeLoss ───────────────────────────────────────
#     print("\n[3] focal_edge_loss — edge loss (Eq. 8)...")
#     gt_edge = extract_edge_2d(y_true)
#     l_focal = focal_edge_loss(gt_edge, y_pred, alpha=0.25, gamma=2.0)
#     print(f"    FocalEdge   : {l_focal.numpy():.6f}")

#     # ── Test MandibleLoss (Proposed — Eq. 9) ────────────────────
#     print("\n[4] mandible_loss — total loss (Eq. 9)...")
#     l_total = mandible_loss(y_true, y_pred, lambda_edge=10.0)
#     l_reg   = dice_loss(y_true, y_pred)
#     l_edg   = focal_edge_loss(extract_edge_2d(y_true), y_pred)
#     print(f"    Loss Region : {l_reg.numpy():.6f}")
#     print(f"    Loss Edge   : {l_edg.numpy():.6f}")
#     print(f"    Total Loss  : {l_total.numpy():.6f}  "
#           f"(= {l_reg.numpy():.4f} + 10 × {l_edg.numpy():.4f})")

#     # ── Test factory functions ───────────────────────────────────
#     print("\n[5] Factory functions — siap di model.compile()...")
#     fn_std = make_mandible_loss(lambda_edge=10.0, alpha=0.25, gamma=2.0)
#     fn_wgt = make_mandible_loss_weighted(lambda_edge=10.0, w_fg=0.8, w_sensitivity=0.5)
#     fn_abl = make_mandible_loss(lambda_edge=0.0)

#     print(f"    Standar (Eq.9)  : {fn_std(y_true, y_pred).numpy():.6f}  [{fn_std.__name__}]")
#     print(f"    Weighted novelty: {fn_wgt(y_true, y_pred).numpy():.6f}  [{fn_wgt.__name__}]")
#     print(f"    Ablation (λ=0)  : {fn_abl(y_true, y_pred).numpy():.6f}  [{fn_abl.__name__}]")

#     print("\n" + "=" * 60)
#     print("  Semua loss Xu et al. 2021 berhasil dihitung.")
#     print("=" * 60)