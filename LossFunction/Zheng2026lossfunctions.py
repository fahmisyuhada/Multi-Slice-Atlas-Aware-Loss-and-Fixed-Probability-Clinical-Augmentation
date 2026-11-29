"""
Implementasi Loss Functions dari:
Zheng et al. (2026) - "Uncertainty- and hardness-weighted loss functions
for medical image segmentation"
Engineering Applications of Artificial Intelligence, 163, 113118.

Framework : TensorFlow / Keras
Data      : 2D binary (B, H, W, 1) ← sesuai pipeline UNET2D Anda

Loss yang diimplementasikan:
    1. pgu_weight                    — Probability-Guided Uncertainty weight (Eq. 3)
    2. reh_weight                    — Region-Enhanced Hardness weight (Eq. 4)
    3. CeW1  : make_cew1_loss        — CE + PGU weight (Eq. 5)
    4. CeW2  : make_cew2_loss        — CE + REH weight (Eq. 5)
    5. DiceW1: make_dicew1_loss      — Dice + PGU weight (Eq. 6)
    6. DiceW2: make_dicew2_loss      — Dice + REH weight (Eq. 6)
    7. make_cew1_dicew1_loss         — CeW1 + DiceW1 ← kombinasi terbaik
    8. make_cew2_dicew2_loss         — CeW2 + DiceW2 ← kombinasi terbaik
    9. make_uh_loss                  — factory umum, semua kombinasi

Hasil terbaik dari paper (DIS):
    REFUGE  : CeW2+DiceW2 → OD 0.9733, OC 0.8757
    RETA    : CeW1        → vessels 0.8639
    OCT     : CeW2+DiceW2 → EPL+STL 0.8971
    ASC     : CeW1+DiceW1 → LA 0.9133

Parameter optimal per dataset (dari paper):
    τ = 0.005 (semua dataset)
    μ (CeW1): REFUGE=4, RETA=16, OCT=14, ASC=4
    μ (DiceW1): REFUGE=1, RETA=4,  OCT=7,  ASC=4
    η (CeW2): REFUGE=2, RETA=1,  OCT=2,  ASC=5
    η (DiceW2): REFUGE=2, RETA=2,  OCT=3,  ASC=8
"""

import tensorflow as tf
import numpy as np
from typing import Optional


# ═════════════════════════════════════════════════════════════════
# 1. PGU WEIGHT — Probability-Guided Uncertainty
#    Memberi bobot berbeda berdasarkan tingkat ketidakpastian prediksi
#    Eq. (3) dari paper
# ═════════════════════════════════════════════════════════════════

def pgu_weight(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    mu:     float = 4.0,    # enhancement factor (besar: 4–16)
    tau:    float = 0.005,  # threshold uncertainty (default sesuai paper)
) -> tf.Tensor:
    """
    Probability-Guided Uncertainty (PGU) Weight — Eq. (3).

        w_i = { μ              jika d ≤ τ  (low uncertainty)
              { μ·d + p_i      jika d > τ  (high uncertainty)

    dimana d = |y_i - p_i| (perbedaan prediksi vs GT per pixel)

    Ide utama:
        - Low uncertainty (d ≤ τ): semua piksel diberi bobot sama μ
          → performa sudah baik, pertahankan saja
        - High uncertainty (d > τ): bobot = μ·d + p_i
          → piksel dengan prediksi salah tapi confident (p_i besar)
            mendapat bobot lebih tinggi → network dipaksa perbaiki

    Args:
        y_true : (B, H, W, 1) binary ground truth
        y_pred : (B, H, W, 1) predicted probabilities [0, 1]
        mu     : enhancement factor, nilai besar (4–16 sesuai paper)
        tau    : threshold untuk membedakan low/high uncertainty

    Returns:
        weight : (B, H, W, 1) float tensor, nilai ≥ μ·τ + p_i
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    d = tf.abs(y_true - y_pred)                     # |y - p| per pixel

    # High uncertainty: w = μ·d + p_i
    w_high = mu * d + y_pred

    # Low uncertainty: w = μ (scalar)
    w_low  = tf.ones_like(d) * mu

    # Pilih berdasarkan threshold τ
    weight = tf.where(d <= tau, w_low, w_high)
    return weight


# ═════════════════════════════════════════════════════════════════
# 2. REH WEIGHT — Region-Enhanced Hardness
#    Memberi bobot lebih besar pada piksel FP dan FN
#    Eq. (4) dari paper
# ═════════════════════════════════════════════════════════════════

def reh_weight(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    eta:    float = 2.0,    # scale factor untuk FP/FN regions (2–8)
) -> tf.Tensor:
    """
    Region-Enhanced Hardness (REH) Weight — Eq. (4).

        fp = (1 - y_i) · p_i          ← False Positive
        fn = (1 - p_i) · y_i          ← False Negative
        w_i = 1 + η·(fp + fn)
            = 1 + η·p_i + y_i - (η+1)·p_i·y_i

    Nilai range:
        - Hard pixels (FP atau FN): w ∈ [1, η+2]
        - Easy pixels (TP atau TN): w = 1

    Ide utama:
        Network dipaksa fokus pada piksel yang salah diprediksi
        (FP dan FN), terutama di region boundary objek.

    Args:
        y_true : (B, H, W, 1) binary ground truth
        y_pred : (B, H, W, 1) predicted probabilities [0, 1]
        eta    : scale factor (2–8 sesuai paper, lebih besar = lebih agresif)

    Returns:
        weight : (B, H, W, 1) float tensor, nilai ∈ [1, η+2]
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    fp = (1.0 - y_true) * y_pred                    # False Positive
    fn = (1.0 - y_pred) * y_true                    # False Negative

    # w = 1 + η·(fp + fn) = 1 + η·p + y - (η+1)·p·y
    weight = 1.0 + eta * (fp + fn)
    return weight


# ═════════════════════════════════════════════════════════════════
# 3. WEIGHTED CE LOSS — Cross-Entropy dengan pixel-wise weight
#    Eq. (5) dari paper: CeW = - Σ y·log(p)·w
# ═════════════════════════════════════════════════════════════════

def weighted_ce_loss(
    y_true:  tf.Tensor,
    y_pred:  tf.Tensor,
    weight:  tf.Tensor,
    smooth:  float = 1e-7,
) -> tf.Tensor:
    """
    Weighted Cross-Entropy Loss — Eq. (5).

        CeW = - Σ_i y_i · log(p_i) · w_i / Σ_i w_i

    Args:
        y_true  : (B, H, W, 1) binary ground truth
        y_pred  : (B, H, W, 1) predicted probabilities
        weight  : (B, H, W, 1) pixel-wise weight (PGU atau REH)
        smooth  : numerical stability

    Returns:
        Scalar weighted CE loss.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    # Binary CE per pixel
    bce = -(y_true * tf.math.log(y_pred) +
            (1.0 - y_true) * tf.math.log(1.0 - y_pred))

    # Weighted average: Σ(bce · w) / Σ(w)
    numerator   = tf.reduce_sum(bce * weight)
    denominator = tf.reduce_sum(weight) + smooth
    return numerator / denominator


# ═════════════════════════════════════════════════════════════════
# 4. WEIGHTED DICE LOSS — Dice dengan pixel-wise weight
#    Eq. (6) dari paper: DiceW = 1 - 2·Σ(y·p·w) / Σ((y+p)·w)
# ═════════════════════════════════════════════════════════════════

def weighted_dice_loss(
    y_true:  tf.Tensor,
    y_pred:  tf.Tensor,
    weight:  tf.Tensor,
    smooth:  float = 1e-5,
) -> tf.Tensor:
    """
    Weighted Dice Loss — Eq. (6).

        DiceW = 1 - (2·Σ y_i·p_i·w_i) / (Σ(y_i + p_i)·w_i)

    Args:
        y_true  : (B, H, W, 1) binary ground truth
        y_pred  : (B, H, W, 1) predicted probabilities
        weight  : (B, H, W, 1) pixel-wise weight (PGU atau REH)
        smooth  : numerical stability

    Returns:
        Scalar weighted Dice loss.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    axes = [1, 2, 3]

    # Weighted intersection dan union
    inter = tf.reduce_sum(y_true * y_pred * weight, axis=axes)
    union = tf.reduce_sum((y_true + y_pred) * weight, axis=axes)

    dice = (2.0 * inter + smooth) / (union + smooth)
    return tf.reduce_mean(1.0 - dice)


# ═════════════════════════════════════════════════════════════════
# 5. FACTORY FUNCTIONS — siap di model.compile()
#    Sesuai pola pakai pipeline UNET2D Anda
# ═════════════════════════════════════════════════════════════════

def make_cew1_loss(
    mu:    float = 4.0,     # REFUGE=4, RETA=16, OCT=14, ASC=4
    tau:   float = 0.005,
    smooth: float = 1e-7,
):
    """
    CeW1 — CE + PGU Weight, siap di model.compile().

    PGU weight menekankan piksel dengan uncertainty tinggi
    (prediksi salah tapi confident), terutama efektif
    dikombinasikan dengan CE loss.

    Parameter μ optimal per dataset:
        REFUGE=4, RETA=16, OCT=14, ASC=4

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = zh.make_cew1_loss(mu=4),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        w = pgu_weight(y_true, y_pred, mu=mu, tau=tau)
        return weighted_ce_loss(y_true, y_pred, w, smooth)

    loss_fn.__name__ = f'CeW1_mu{mu}_tau{tau}'
    return loss_fn


def make_cew2_loss(
    eta:   float = 2.0,     # REFUGE=2, RETA=1, OCT=2, ASC=5
    smooth: float = 1e-7,
):
    """
    CeW2 — CE + REH Weight, siap di model.compile().

    REH weight menekankan piksel di region FP dan FN,
    mendorong network memperbaiki hard-to-segment pixels.

    Parameter η optimal per dataset:
        REFUGE=2, RETA=1, OCT=2, ASC=5

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = zh.make_cew2_loss(eta=2),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        w = reh_weight(y_true, y_pred, eta=eta)
        return weighted_ce_loss(y_true, y_pred, w, smooth)

    loss_fn.__name__ = f'CeW2_eta{eta}'
    return loss_fn


def make_dicew1_loss(
    mu:    float = 1.0,     # REFUGE=1, RETA=4, OCT=7, ASC=4
    tau:   float = 0.005,
    smooth: float = 1e-5,
):
    """
    DiceW1 — Dice + PGU Weight, siap di model.compile().

    Parameter μ optimal per dataset:
        REFUGE=1, RETA=4, OCT=7, ASC=4

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = zh.make_dicew1_loss(mu=1),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        w = pgu_weight(y_true, y_pred, mu=mu, tau=tau)
        return weighted_dice_loss(y_true, y_pred, w, smooth)

    loss_fn.__name__ = f'DiceW1_mu{mu}_tau{tau}'
    return loss_fn


def make_dicew2_loss(
    eta:   float = 2.0,     # REFUGE=2, RETA=2, OCT=3, ASC=8
    smooth: float = 1e-5,
):
    """
    DiceW2 — Dice + REH Weight, siap di model.compile().

    REH weight paling efektif dikombinasikan dengan Dice loss.
    REH secara konsisten meningkatkan performa Dice loss
    di semua 4 dataset dalam paper.

    Parameter η optimal per dataset:
        REFUGE=2, RETA=2, OCT=3, ASC=8

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = zh.make_dicew2_loss(eta=2),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        w = reh_weight(y_true, y_pred, eta=eta)
        return weighted_dice_loss(y_true, y_pred, w, smooth)

    loss_fn.__name__ = f'DiceW2_eta{eta}'
    return loss_fn


def make_cew1_dicew1_loss(
    mu_ce:   float = 4.0,   # μ untuk CeW1
    mu_dice: float = 1.0,   # μ untuk DiceW1
    tau:     float = 0.005,
    smooth_ce:   float = 1e-7,
    smooth_dice: float = 1e-5,
):
    """
    CeW1 + DiceW1 — Kombinasi terbaik untuk banyak dataset.

    DIS terbaik pada ASC dataset (LA segmentation): 0.9133
    Menggabungkan kelebihan PGU pada CE dan Dice sekaligus.

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = zh.make_cew1_dicew1_loss(mu_ce=4, mu_dice=1),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        w_pgu_ce   = pgu_weight(y_true, y_pred, mu=mu_ce,   tau=tau)
        w_pgu_dice = pgu_weight(y_true, y_pred, mu=mu_dice, tau=tau)
        l_ce   = weighted_ce_loss  (y_true, y_pred, w_pgu_ce,   smooth_ce)
        l_dice = weighted_dice_loss(y_true, y_pred, w_pgu_dice, smooth_dice)
        return l_ce + l_dice

    loss_fn.__name__ = f'CeW1_DiceW1_muce{mu_ce}_mudice{mu_dice}'
    return loss_fn


def make_cew2_dicew2_loss(
    eta_ce:   float = 2.0,  # η untuk CeW2
    eta_dice: float = 2.0,  # η untuk DiceW2
    smooth_ce:   float = 1e-7,
    smooth_dice: float = 1e-5,
):
    """
    CeW2 + DiceW2 — Kombinasi terbaik untuk REFUGE dan OCT.

    DIS terbaik pada REFUGE (OD): 0.9733
    Menggabungkan REH pada CE dan Dice sekaligus.

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = zh.make_cew2_dicew2_loss(eta_ce=2, eta_dice=2),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        w_reh_ce   = reh_weight(y_true, y_pred, eta=eta_ce)
        w_reh_dice = reh_weight(y_true, y_pred, eta=eta_dice)
        l_ce   = weighted_ce_loss  (y_true, y_pred, w_reh_ce,   smooth_ce)
        l_dice = weighted_dice_loss(y_true, y_pred, w_reh_dice, smooth_dice)
        return l_ce + l_dice

    loss_fn.__name__ = f'CeW2_DiceW2_etace{eta_ce}_etadice{eta_dice}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 6. FACTORY UMUM — pilih kombinasi apapun
# ═════════════════════════════════════════════════════════════════

def make_uh_loss(
    weight_type: str  = 'PGU',    # 'PGU', 'REH', atau 'BOTH'
    loss_type:   str  = 'CE+Dice',# 'CE', 'Dice', atau 'CE+Dice'
    mu:          float = 4.0,
    eta:         float = 2.0,
    tau:         float = 0.005,
    smooth_ce:   float = 1e-7,
    smooth_dice: float = 1e-5,
):
    """
    Factory umum — pilih kombinasi weight dan loss secara fleksibel.

    Args:
        weight_type : 'PGU' (uncertainty), 'REH' (hardness), 'BOTH' (keduanya)
        loss_type   : 'CE', 'Dice', atau 'CE+Dice'
        mu          : parameter PGU (4–16)
        eta         : parameter REH (2–8)
        tau         : threshold PGU (default 0.005)

    Contoh (mandibula segmentation — rekomendasi):
        # Opsi A: uncertainty-aware Dice (baik untuk boundary kabur)
        loss = zh.make_uh_loss(weight_type='PGU', loss_type='Dice', mu=4)

        # Opsi B: hardness-aware CE+Dice (terbaik secara umum)
        loss = zh.make_uh_loss(weight_type='REH', loss_type='CE+Dice', eta=2)

        # Opsi C: gabungan penuh (eksplorasi)
        loss = zh.make_uh_loss(weight_type='BOTH', loss_type='CE+Dice', mu=4, eta=2)
    """
    def loss_fn(y_true, y_pred):
        total = 0.0

        if weight_type in ('PGU', 'BOTH'):
            w_pgu = pgu_weight(y_true, y_pred, mu=mu, tau=tau)
            if loss_type in ('CE', 'CE+Dice'):
                total += weighted_ce_loss(y_true, y_pred, w_pgu, smooth_ce)
            if loss_type in ('Dice', 'CE+Dice'):
                total += weighted_dice_loss(y_true, y_pred, w_pgu, smooth_dice)

        if weight_type in ('REH', 'BOTH'):
            w_reh = reh_weight(y_true, y_pred, eta=eta)
            if loss_type in ('CE', 'CE+Dice'):
                total += weighted_ce_loss(y_true, y_pred, w_reh, smooth_ce)
            if loss_type in ('Dice', 'CE+Dice'):
                total += weighted_dice_loss(y_true, y_pred, w_reh, smooth_dice)

        return total

    loss_fn.__name__ = f'UH_{weight_type}_{loss_type}_mu{mu}_eta{eta}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# CARA PAKAI — sesuai pola model.compile() Anda
# ═════════════════════════════════════════════════════════════════
"""
import LossFunction.zheng2026_loss_functions as zh
import metrics as mt

IMG_SIZE = 128
spacing  = (1.0, 1.0)

optimizer = tf.keras.optimizers.AdamW(
    learning_rate=1e-4,
    weight_decay=1e-4
)

# ──────────────────────────────────────────────────
# OPSI A: CeW1 — CE + PGU (terbaik untuk RETA)
# Rekomendasi awal: μ=4, sesuaikan ke dataset Anda
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = zh.make_cew1_loss(mu=4, tau=0.005),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────────────
# OPSI B: DiceW2 — Dice + REH (konsisten terbaik)
# REH paling efektif dengan Dice loss
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = zh.make_dicew2_loss(eta=2),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────────────
# OPSI C: CeW1+DiceW1 — kombinasi terbaik (ASC/LA)
# Terbaik untuk segmentasi 3D atau objek besar
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = zh.make_cew1_dicew1_loss(mu_ce=4, mu_dice=1),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────────────
# OPSI D: CeW2+DiceW2 — terbaik untuk REFUGE/OCT
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = zh.make_cew2_dicew2_loss(eta_ce=2, eta_dice=2),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────────────
# OPSI E: Factory umum — mandibula (rekomendasi)
# REH + CE+Dice, cocok untuk boundary kabur MTI
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = zh.make_uh_loss(
                      weight_type='REH',
                      loss_type='CE+Dice',
                      eta=2,
                  ),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)
"""


# # ═════════════════════════════════════════════════════════════════
# # QUICK TEST
# # ═════════════════════════════════════════════════════════════════

# if __name__ == '__main__':
#     tf.random.set_seed(42)
#     print("=" * 65)
#     print("  Zheng et al. (2026) — Uncertainty & Hardness Loss Test")
#     print("  Data: 2D binary (B=2, H=128, W=128, C=1)")
#     print("=" * 65)

#     B, H, W, C = 2, 128, 128, 1
#     y_true = tf.cast(tf.random.uniform((B, H, W, C)) > 0.8, tf.float32)
#     y_pred = tf.sigmoid(tf.random.normal((B, H, W, C)))

#     # ── Test PGU Weight ──────────────────────────────────────────
#     print("\n[1] pgu_weight — Probability-Guided Uncertainty (Eq. 3)...")
#     w_pgu = pgu_weight(y_true, y_pred, mu=4.0, tau=0.005)
#     print(f"    Weight shape : {w_pgu.shape}")
#     print(f"    Weight min   : {tf.reduce_min(w_pgu).numpy():.4f}  (harus ≥ μ·τ + p_min)")
#     print(f"    Weight max   : {tf.reduce_max(w_pgu).numpy():.4f}")
#     print(f"    Weight mean  : {tf.reduce_mean(w_pgu).numpy():.4f}")

#     # ── Test REH Weight ──────────────────────────────────────────
#     print("\n[2] reh_weight — Region-Enhanced Hardness (Eq. 4)...")
#     w_reh = reh_weight(y_true, y_pred, eta=2.0)
#     print(f"    Weight shape : {w_reh.shape}")
#     print(f"    Weight min   : {tf.reduce_min(w_reh).numpy():.4f}  (harus = 1 untuk TP/TN)")
#     print(f"    Weight max   : {tf.reduce_max(w_reh).numpy():.4f}  (harus ≤ η+2 = 4.0)")
#     print(f"    Weight mean  : {tf.reduce_mean(w_reh).numpy():.4f}")

#     # ── Test CeW1 ────────────────────────────────────────────────
#     print("\n[3] CeW1 — CE + PGU weight (Eq. 5)...")
#     fn_cew1 = make_cew1_loss(mu=4.0, tau=0.005)
#     l_cew1  = fn_cew1(y_true, y_pred)
#     l_ce_std = -tf.reduce_mean(
#         y_true * tf.math.log(tf.clip_by_value(y_pred, 1e-7, 1-1e-7)) +
#         (1-y_true) * tf.math.log(tf.clip_by_value(1-y_pred, 1e-7, 1-1e-7))
#     )
#     print(f"    CE standar   : {l_ce_std.numpy():.6f}")
#     print(f"    CeW1 (μ=4)   : {l_cew1.numpy():.6f}  [{fn_cew1.__name__}]")

#     # ── Test CeW2 ────────────────────────────────────────────────
#     print("\n[4] CeW2 — CE + REH weight (Eq. 5)...")
#     fn_cew2 = make_cew2_loss(eta=2.0)
#     l_cew2  = fn_cew2(y_true, y_pred)
#     print(f"    CeW2 (η=2)   : {l_cew2.numpy():.6f}  [{fn_cew2.__name__}]")

#     # ── Test DiceW1 ──────────────────────────────────────────────
#     print("\n[5] DiceW1 — Dice + PGU weight (Eq. 6)...")
#     fn_dw1 = make_dicew1_loss(mu=1.0, tau=0.005)
#     l_dw1  = fn_dw1(y_true, y_pred)
#     print(f"    DiceW1 (μ=1) : {l_dw1.numpy():.6f}  [{fn_dw1.__name__}]")

#     # ── Test DiceW2 ──────────────────────────────────────────────
#     print("\n[6] DiceW2 — Dice + REH weight (Eq. 6)...")
#     fn_dw2 = make_dicew2_loss(eta=2.0)
#     l_dw2  = fn_dw2(y_true, y_pred)
#     print(f"    DiceW2 (η=2) : {l_dw2.numpy():.6f}  [{fn_dw2.__name__}]")

#     # ── Test Kombinasi Terbaik ────────────────────────────────────
#     print("\n[7] Kombinasi terbaik dari paper...")
#     fn_c1d1 = make_cew1_dicew1_loss(mu_ce=4, mu_dice=1)
#     fn_c2d2 = make_cew2_dicew2_loss(eta_ce=2, eta_dice=2)
#     print(f"    CeW1+DiceW1  : {fn_c1d1(y_true, y_pred).numpy():.6f}"
#           f"  [{fn_c1d1.__name__}]")
#     print(f"    CeW2+DiceW2  : {fn_c2d2(y_true, y_pred).numpy():.6f}"
#           f"  [{fn_c2d2.__name__}]")

#     # ── Test Factory Umum ─────────────────────────────────────────
#     print("\n[8] Factory umum make_uh_loss — semua kombinasi...")
#     combos = [
#         ('PGU',  'CE',      dict(mu=4)),
#         ('PGU',  'Dice',    dict(mu=4)),
#         ('PGU',  'CE+Dice', dict(mu=4)),
#         ('REH',  'CE',      dict(eta=2)),
#         ('REH',  'Dice',    dict(eta=2)),
#         ('REH',  'CE+Dice', dict(eta=2)),
#         ('BOTH', 'CE+Dice', dict(mu=4, eta=2)),
#     ]
#     for wt, lt, kwargs in combos:
#         fn = make_uh_loss(weight_type=wt, loss_type=lt, **kwargs)
#         val = fn(y_true, y_pred).numpy()
#         print(f"    {fn.__name__:<45}: {val:.6f}")

#     print("\n" + "=" * 65)
#     print("  Semua loss Zheng et al. (2026) berhasil dihitung.")
#     print("=" * 65)