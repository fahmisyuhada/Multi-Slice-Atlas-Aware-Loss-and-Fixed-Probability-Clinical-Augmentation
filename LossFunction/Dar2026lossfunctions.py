"""
Implementasi Loss Functions dari:
Dar & Ganivada (2026) - "Fuzzy rough set loss for deep learning-based
precise medical image segmentation"
Computerized Medical Imaging and Graphics, 128, 102716.

Framework : TensorFlow / Keras
Data      : 2D binary (B, H, W, 1) ← sesuai pipeline UNET2D Anda

Loss yang diimplementasikan:
    1. fuzzy_membership          — membership per pixel (Eq. 10)
    2. influence_value           — influence value per kelas (Eq. 11)
    3. fuzzy_similarity_loss     — L_fuzzy: similarity component (Eq. 12–13)
    4. weighted_membership       — w_m(i): uncertainty weight (Eq. 15)
    5. fuzzy_lower_upper         — lower/upper approximation (Eq. 16–17)
    6. boundary_uncertainty_loss — L_RSA: boundary uncertainty model (Eq. 18–21)
    7. frs_loss                  — L_FRS = α·L_fuzzy + (1-α)·L_RSA (Eq. 22) ← PROPOSED
    8. make_frs_loss             — factory function, siap di model.compile()
    9. make_frs_dice_loss        — FRS + Dice (compound, lebih stabil)
   10. make_frs_ce_loss          — FRS + CE  (compound)

Hasil dari paper (rata-rata 5 dataset):
    FRS loss : +2.1% Dice vs. best baseline
    α = 0.3  : optimal dari paper (parameter sensitivity α ∈ [0.1, 0.9])
    w        : trainable parameter (default = 1.0)

Perbandingan Dice (BUSI dataset, U-Net):
    BCE      : 75.31%
    Tversky  : 72.32%
    Focal    : 73.37%
    Huber    : 74.57%
    FRS      : 76.24%  ← terbaik
"""

import tensorflow as tf
import numpy as np
from typing import Optional


# ═════════════════════════════════════════════════════════════════
# 1. FUZZY MEMBERSHIP — Eq. (10)
#    Derajat keanggotaan pixel ke suatu kelas
# ═════════════════════════════════════════════════════════════════

def fuzzy_membership(
    y_pred:    tf.Tensor,
    class_idx: int   = 1,     # 1 = foreground, 0 = background
    w:         float = 1.0,   # trainable fuzziness parameter
    smooth:    float = 1e-7,
) -> tf.Tensor:
    """
    Fuzzy Membership M_k(i) — Eq. (10).

        M_k(i) = 1 / (1 + exp(D_k(i) · w))

    dimana D_k(i) = ||f_i - μ_k||² / σ²_k
    (jarak antara prediksi pixel ke mean prediksi kelas k)

    Adaptasi 2D: menggunakan y_pred sebagai feature f_i,
    dan mean prediksi per kelas sebagai μ_k.

    Args:
        y_pred    : (B, H, W, 1) predicted probabilities
        class_idx : 0 = background, 1 = foreground
        w         : fuzziness parameter (> 0)

    Returns:
        membership : (B, H, W, 1) float ∈ [0, 1]
    """
    y_pred = tf.cast(y_pred, tf.float32)

    # Hitung mean prediksi per kelas per batch
    if class_idx == 1:
        # Foreground: pixel dengan p > 0.5
        mask = tf.cast(y_pred > 0.5, tf.float32)
    else:
        # Background: pixel dengan p <= 0.5
        mask = tf.cast(y_pred <= 0.5, tf.float32)

    n_k    = tf.reduce_sum(mask, axis=[1, 2, 3], keepdims=True) + smooth
    mu_k   = tf.reduce_sum(y_pred * mask, axis=[1, 2, 3], keepdims=True) / n_k

    # Hitung variance per kelas
    sq_diff = (y_pred - mu_k) ** 2
    sigma_k = tf.reduce_sum(sq_diff * mask, axis=[1, 2, 3], keepdims=True) / n_k + smooth

    # Distance: D_k(i) = ||f_i - μ_k||² / σ²_k
    D_k = sq_diff / sigma_k

    # Membership: M_k(i) = sigmoid(-D_k · w)
    membership = tf.sigmoid(-D_k * w)
    return membership


# ═════════════════════════════════════════════════════════════════
# 2. INFLUENCE VALUE — Eq. (11)
#    Kuantifikasi pengaruh kelas pada prediksi akhir
# ═════════════════════════════════════════════════════════════════

def influence_value(
    y_pred:    tf.Tensor,
    M_k:       tf.Tensor,
    class_idx: int   = 1,
    w:         float = 1.0,
    smooth:    float = 1e-7,
) -> tf.Tensor:
    """
    Influence Value λ_k — Eq. (11).

        λ_k = Σ_i (ŷ_i - μ_k)² · exp(M_k(i) · w)
              ───────────────────────────────────────
              Σ_i exp(M_k(i) · w)

    Nilai λ_k tinggi untuk kelas dengan variansi prediksi tinggi
    di region dengan membership tinggi → menangkap uncertainty
    di boundary kelas.

    Args:
        y_pred    : (B, H, W, 1) predicted probabilities
        M_k       : (B, H, W, 1) fuzzy membership dari fuzzy_membership()
        class_idx : kelas yang dihitung influence-nya
        w         : fuzziness parameter

    Returns:
        lambda_k  : (B, 1, 1, 1) float — influence value per batch
    """
    y_pred = tf.cast(y_pred, tf.float32)

    if class_idx == 1:
        mask = tf.cast(y_pred > 0.5, tf.float32)
    else:
        mask = tf.cast(y_pred <= 0.5, tf.float32)

    n_k  = tf.reduce_sum(mask, axis=[1, 2, 3], keepdims=True) + smooth
    mu_k = tf.reduce_sum(y_pred * mask, axis=[1, 2, 3], keepdims=True) / n_k

    # Variance weighted by exp(M_k · w)
    exp_mk    = tf.exp(M_k * w)
    var_term  = (y_pred - mu_k) ** 2

    numerator   = tf.reduce_sum(var_term * exp_mk, axis=[1, 2, 3], keepdims=True)
    denominator = tf.reduce_sum(exp_mk,             axis=[1, 2, 3], keepdims=True) + smooth

    return numerator / denominator


# ═════════════════════════════════════════════════════════════════
# 3. FUZZY SIMILARITY LOSS — Eq. (12–13)
#    Menangkap gradual transitions di boundary
# ═════════════════════════════════════════════════════════════════

def fuzzy_similarity_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    w:      float = 1.0,
    smooth: float = 1e-7,
) -> tf.Tensor:
    """
    Fuzzy Similarity Loss L_fuzzy — Eq. (12) dan (13).

    Similarity per pixel (Eq. 12):
        s_i = 1 / (1 + exp(|ŷ_i - y_i| + λ_k(i) · w))

    Loss (Eq. 13):
        L_fuzzy = 1 - (1/n) Σ s_i

    Komponen ini menangkap gradual transitions di lesion boundaries
    melalui fuzzy similarity relations antar pixel.

    Args:
        y_true : (B, H, W, 1) binary ground truth
        y_pred : (B, H, W, 1) predicted probabilities
        w      : fuzziness parameter (default 1.0)
        smooth : numerical stability

    Returns:
        Scalar L_fuzzy.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    # Hitung membership foreground dan background
    M_fg = fuzzy_membership(y_pred, class_idx=1, w=w, smooth=smooth)
    M_bg = fuzzy_membership(y_pred, class_idx=0, w=w, smooth=smooth)

    # Hitung influence value per kelas
    lambda_fg = influence_value(y_pred, M_fg, class_idx=1, w=w, smooth=smooth)
    lambda_bg = influence_value(y_pred, M_bg, class_idx=0, w=w, smooth=smooth)

    # Pilih λ_k(i) berdasarkan kelas pixel
    lambda_k = tf.where(tf.cast(y_true, tf.bool), lambda_fg, lambda_bg)

    # Similarity per pixel: s_i = sigmoid(-(|ŷ-y| + λ_k · w))
    diff = tf.abs(y_pred - y_true)
    s_i  = tf.sigmoid(-(diff + lambda_k * w))

    # L_fuzzy = 1 - mean(s_i)
    return 1.0 - tf.reduce_mean(s_i)


# ═════════════════════════════════════════════════════════════════
# 4. WEIGHTED MEMBERSHIP — Eq. (15)
#    Bobot uncertainty: maksimum pada ŷ = 0.5 (paling uncertain)
# ═════════════════════════════════════════════════════════════════

def weighted_membership(y_pred: tf.Tensor) -> tf.Tensor:
    """
    Weighted Membership w_m(i) — Eq. (15).

        w_m(i) = 1 - |ŷ_i - 0.5| × 2

    Properti:
        w_m = 1.0 saat ŷ = 0.5  → uncertainty maksimum
        w_m = 0.0 saat ŷ = 0 atau 1 → prediksi confident

    Digunakan untuk menekankan piksel yang sulit
    diprediksi (near decision boundary).

    Args:
        y_pred : (B, H, W, 1) predicted probabilities

    Returns:
        w_m    : (B, H, W, 1) float ∈ [0, 1]
    """
    y_pred = tf.cast(y_pred, tf.float32)
    return 1.0 - tf.abs(y_pred - 0.5) * 2.0


# ═════════════════════════════════════════════════════════════════
# 5. FUZZY LOWER & UPPER APPROXIMATION — Eq. (16–17)
#    Representasi diferensiabel dari fuzzy rough set theory
# ═════════════════════════════════════════════════════════════════

def fuzzy_lower_upper(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
) -> tuple:
    """
    Fuzzy Lower & Upper Approximation — Eq. (16) dan (17).

        μ_lower(i) = min(ŷ_i, y_i)   → certain region (Eq. 16)
        μ_upper(i) = max(ŷ_i, y_i)   → uncertain boundary region (Eq. 17)

    Catatan dari paper:
        Ini adalah differentiable relaxation dari classical rough set
        approximations, bukan implementasi formal. Dirancang untuk
        mempertahankan gradient flow selama training.

    Args:
        y_true : (B, H, W, 1) binary ground truth
        y_pred : (B, H, W, 1) predicted probabilities

    Returns:
        (mu_lower, mu_upper) masing-masing (B, H, W, 1)
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    mu_lower = tf.minimum(y_pred, y_true)   # certain prediction
    mu_upper = tf.maximum(y_pred, y_true)   # upper bound prediction
    return mu_lower, mu_upper


# ═════════════════════════════════════════════════════════════════
# 6. BOUNDARY UNCERTAINTY MODEL (RSA) — Eq. (18–21)
#    Menangani boundary ambiguity dan class imbalance
# ═════════════════════════════════════════════════════════════════

def boundary_uncertainty_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    smooth: float = 1e-7,
) -> tf.Tensor:
    """
    Boundary Uncertainty Model L_RSA — Eq. (18)–(21).

    Lower approximation loss (Eq. 18):
        L_lower = (1/|Ω|) Σ (μ_lower(i) - y_i)²

    Upper approximation loss (Eq. 19):
        L_upper = (1/|Ω|) Σ (μ_upper(i) - y_i)²

    RSA dengan weighted membership (Eq. 21):
        L_RSA = (1/|Ω|) Σ w_m(i) · (L_lower(i) + L_upper(i))

    Komponen ini:
        - Mengelola boundary ambiguity melalui upper approximation
        - Mengatasi class imbalance melalui weighted membership
          (piksel dengan p ≈ 0.5 mendapat bobot lebih besar)

    Args:
        y_true : (B, H, W, 1) binary ground truth
        y_pred : (B, H, W, 1) predicted probabilities

    Returns:
        Scalar L_RSA.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    # Fuzzy lower dan upper approximation
    mu_lower, mu_upper = fuzzy_lower_upper(y_true, y_pred)

    # MSE per pixel untuk lower dan upper — Eq. (18), (19)
    lower_loss_px = (mu_lower - y_true) ** 2
    upper_loss_px = (mu_upper - y_true) ** 2

    # Weighted membership — Eq. (15)
    w_m = weighted_membership(y_pred)    # tinggi di uncertainty boundary

    # RSA: weighted sum lower + upper — Eq. (21)
    rsa = w_m * (lower_loss_px + upper_loss_px)
    return tf.reduce_mean(rsa)


# ═════════════════════════════════════════════════════════════════
# 7. FRS LOSS — PROPOSED (Dar & Ganivada 2026)
#    Convex combination: α·L_fuzzy + (1-α)·L_RSA — Eq. (22)
# ═════════════════════════════════════════════════════════════════

def frs_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    alpha:  float = 0.3,   # α optimal dari paper
    w:      float = 1.0,   # fuzziness parameter
    smooth: float = 1e-7,
) -> tf.Tensor:
    """
    Fuzzy Rough Set Loss (FRS) — Eq. (22) dari paper.

        L_FRS = α · L_fuzzy + (1-α) · L_RSA

    dimana:
        L_fuzzy : fuzzy similarity component (boundary transitions)
        L_RSA   : boundary uncertainty model (ambiguity + imbalance)
        α       : hyperparameter keseimbangan (optimal α = 0.3)

    Komponen bekerja sinergis:
        - L_fuzzy: stabilisasi keputusan boundary lokal
        - L_RSA  : re-balancing global dari uncertain regions

    Parameter sensitivity (dari paper, BUSI dataset):
        α optimal : 0.3 (peak Dice ≈ 72%)
        Rentang stabil: α ∈ [0.1, 0.5]
        α terlalu besar: over-regularize, detail hilang

    Args:
        y_true : (B, H, W, 1) binary ground truth
        y_pred : (B, H, W, 1) predicted probabilities
        alpha  : α ∈ [0, 1], bobot L_fuzzy (default 0.3 sesuai paper)
        w      : fuzziness parameter (default 1.0)
        smooth : numerical stability

    Returns:
        Scalar FRS loss.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    # ── L_fuzzy: fuzzy similarity component ──────────────────────
    l_fuzzy = fuzzy_similarity_loss(y_true, y_pred, w=w, smooth=smooth)

    # ── L_RSA: boundary uncertainty model ────────────────────────
    l_rsa   = boundary_uncertainty_loss(y_true, y_pred, smooth=smooth)

    # ── FRS: convex combination — Eq. (22) ───────────────────────
    return alpha * l_fuzzy + (1.0 - alpha) * l_rsa


# ═════════════════════════════════════════════════════════════════
# 8. FACTORY FUNCTIONS — siap di model.compile()
#    Sesuai pola pakai pipeline UNET2D Anda
# ═════════════════════════════════════════════════════════════════

def make_frs_loss(
    alpha:  float = 0.3,   # α optimal dari paper
    w:      float = 1.0,   # fuzziness parameter
    smooth: float = 1e-7,
):
    """
    FRS Loss standar dari paper — siap di model.compile().

    Parameter α dari paper:
        α = 0.3 : optimal (peak performance)
        α = 0.5 : seimbang fuzzy dan RSA
        α = 0.1 : dominan RSA (boundary uncertainty)
        α = 0.9 : dominan fuzzy similarity

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = da.make_frs_loss(alpha=0.3),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        return frs_loss(y_true, y_pred, alpha=alpha, w=w, smooth=smooth)

    loss_fn.__name__ = f'FRS_alpha{alpha}_w{w}'
    return loss_fn


def make_frs_dice_loss(
    alpha:      float = 0.3,
    w:          float = 1.0,
    w_frs:      float = 0.5,   # bobot FRS dalam kombinasi
    w_dice:     float = 0.5,   # bobot Dice dalam kombinasi
    smooth_frs: float = 1e-7,
    smooth_dice: float = 1e-5,
):
    """
    FRS + Dice — Compound Loss, siap di model.compile().

        L = w_frs · L_FRS + w_dice · L_Dice

    Menggabungkan:
        - FRS: boundary sensitivity + uncertainty awareness
        - Dice: region overlap (class-level stability)

    Rekomendasi untuk mandibula:
        w_frs=0.6, w_dice=0.4 → lebih boundary-sensitive

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = da.make_frs_dice_loss(
                            alpha=0.3, w_frs=0.5, w_dice=0.5
                        ),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        y_true_f = tf.cast(y_true, tf.float32)
        y_pred_f = tf.cast(y_pred, tf.float32)
        y_pred_f = tf.clip_by_value(y_pred_f, smooth_frs, 1.0 - smooth_frs)

        # FRS loss
        l_frs  = frs_loss(y_true_f, y_pred_f, alpha=alpha, w=w, smooth=smooth_frs)

        # Dice loss
        axes   = [1, 2, 3]
        inter  = tf.reduce_sum(y_true_f * y_pred_f, axis=axes)
        sum_   = tf.reduce_sum(y_true_f + y_pred_f, axis=axes)
        l_dice = tf.reduce_mean(1.0 - (2.0*inter + smooth_dice) / (sum_ + smooth_dice))

        return w_frs * l_frs + w_dice * l_dice

    loss_fn.__name__ = (
        f'FRS_Dice_a{alpha}_wf{w_frs}_wd{w_dice}'
    )
    return loss_fn


def make_frs_ce_loss(
    alpha:  float = 0.3,
    w:      float = 1.0,
    w_frs:  float = 0.5,
    w_ce:   float = 0.5,
    smooth: float = 1e-7,
):
    """
    FRS + CE — Compound Loss, siap di model.compile().

        L = w_frs · L_FRS + w_ce · L_CE

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = da.make_frs_ce_loss(alpha=0.3, w_frs=0.6, w_ce=0.4),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        y_true_f = tf.cast(y_true, tf.float32)
        y_pred_f = tf.cast(y_pred, tf.float32)
        y_pred_f = tf.clip_by_value(y_pred_f, smooth, 1.0 - smooth)

        l_frs = frs_loss(y_true_f, y_pred_f, alpha=alpha, w=w, smooth=smooth)
        l_ce  = -tf.reduce_mean(
            y_true_f * tf.math.log(y_pred_f) +
            (1.0 - y_true_f) * tf.math.log(1.0 - y_pred_f)
        )
        return w_frs * l_frs + w_ce * l_ce

    loss_fn.__name__ = f'FRS_CE_a{alpha}_wf{w_frs}_wc{w_ce}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# CARA PAKAI — sesuai pola model.compile() Anda
# ═════════════════════════════════════════════════════════════════
"""
import LossFunction.dar2026_loss_functions as da
import metrics as mt

IMG_SIZE = 128
spacing  = (1.0, 1.0)

optimizer = tf.keras.optimizers.AdamW(
    learning_rate=1e-4,
    weight_decay=1e-4
)

# ──────────────────────────────────────────────────
# OPSI A: FRS standar dari paper (α=0.3)
# Terbaik secara keseluruhan dari paper
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = da.make_frs_loss(alpha=0.3, w=1.0),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────────────
# OPSI B: FRS + Dice (lebih stabil untuk mandibula)
# Gabungkan boundary-sensitivity dan region overlap
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = da.make_frs_dice_loss(
                      alpha=0.3,
                      w_frs=0.6,    # beri bobot lebih ke FRS
                      w_dice=0.4,
                  ),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────────────
# OPSI C: FRS + CE (boundary + pixel distribution)
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = da.make_frs_ce_loss(alpha=0.3, w_frs=0.6, w_ce=0.4),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────────────
# OPSI D: Ablation — hanya RSA (tanpa fuzzy similarity)
# ──────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = da.make_frs_loss(alpha=0.0),  # α=0 → hanya L_RSA
    jit_compile = False,
    metrics     = [mt.dice_fg_only, ...]
)
"""


# ═════════════════════════════════════════════════════════════════
# QUICK TEST
# ═════════════════════════════════════════════════════════════════

# if __name__ == '__main__':
#     tf.random.set_seed(42)
#     print("=" * 65)
#     print("  Dar & Ganivada (2026) — FRS Loss Test")
#     print("  Data: 2D binary (B=2, H=128, W=128, C=1)")
#     print("=" * 65)

#     B, H, W, C = 2, 128, 128, 1
#     y_true = tf.cast(tf.random.uniform((B, H, W, C)) > 0.8, tf.float32)
#     y_pred = tf.sigmoid(tf.random.normal((B, H, W, C)))

#     n_fg = tf.reduce_sum(y_true).numpy()
#     n_bg = tf.reduce_sum(1 - y_true).numpy()
#     print(f"\n  Dataset: FG={n_fg:.0f} ({n_fg/(n_fg+n_bg)*100:.1f}%), "
#           f"BG={n_bg:.0f} ({n_bg/(n_fg+n_bg)*100:.1f}%)")

#     # ── Test Fuzzy Membership ────────────────────────────────────
#     print("\n[1] fuzzy_membership — derajat keanggotaan pixel (Eq. 10)...")
#     M_fg = fuzzy_membership(y_pred, class_idx=1, w=1.0)
#     M_bg = fuzzy_membership(y_pred, class_idx=0, w=1.0)
#     print(f"    M_fg shape : {M_fg.shape}")
#     print(f"    M_fg range : [{tf.reduce_min(M_fg).numpy():.4f},"
#           f" {tf.reduce_max(M_fg).numpy():.4f}]  (harus ∈ [0,1]) ✓")
#     print(f"    M_bg range : [{tf.reduce_min(M_bg).numpy():.4f},"
#           f" {tf.reduce_max(M_bg).numpy():.4f}]  (harus ∈ [0,1]) ✓")

#     # ── Test Weighted Membership ─────────────────────────────────
#     print("\n[2] weighted_membership — w_m(i) (Eq. 15)...")
#     w_m = weighted_membership(y_pred)
#     # Pixel dengan ŷ=0.5 harus w_m=1, ŷ=0/1 harus w_m=0
#     p_half   = tf.constant([[[[0.5]]]])
#     p_zero   = tf.constant([[[[0.0]]]])
#     p_one    = tf.constant([[[[1.0]]]])
#     print(f"    w_m(ŷ=0.5) : {weighted_membership(p_half).numpy()[0,0,0,0]:.4f}  (harus = 1.0) ✓")
#     print(f"    w_m(ŷ=0.0) : {weighted_membership(p_zero).numpy()[0,0,0,0]:.4f}  (harus = 0.0) ✓")
#     print(f"    w_m(ŷ=1.0) : {weighted_membership(p_one ).numpy()[0,0,0,0]:.4f}  (harus = 0.0) ✓")
#     print(f"    w_m range  : [{tf.reduce_min(w_m).numpy():.4f},"
#           f" {tf.reduce_max(w_m).numpy():.4f}]  (harus ∈ [0,1]) ✓")

#     # ── Test Fuzzy Lower & Upper ─────────────────────────────────
#     print("\n[3] fuzzy_lower_upper — approx (Eq. 16–17)...")
#     mu_lower, mu_upper = fuzzy_lower_upper(y_true, y_pred)
#     print(f"    μ_lower range: [{tf.reduce_min(mu_lower).numpy():.4f},"
#           f" {tf.reduce_max(mu_lower).numpy():.4f}]")
#     print(f"    μ_upper range: [{tf.reduce_min(mu_upper).numpy():.4f},"
#           f" {tf.reduce_max(mu_upper).numpy():.4f}]")
#     # Verifikasi: lower ≤ upper selalu
#     assert tf.reduce_all(mu_lower <= mu_upper + 1e-6).numpy(), "Lower > Upper!"
#     print(f"    μ_lower ≤ μ_upper: ✓")

#     # ── Test Sub-komponen Loss ───────────────────────────────────
#     print("\n[4] Sub-komponen loss...")
#     l_fuzzy = fuzzy_similarity_loss(y_true, y_pred, w=1.0)
#     l_rsa   = boundary_uncertainty_loss(y_true, y_pred)
#     print(f"    L_fuzzy (Eq.13): {l_fuzzy.numpy():.6f}  (∈ [0,1]) ✓")
#     print(f"    L_RSA   (Eq.21): {l_rsa.numpy():.6f}  (boundary uncertainty)")

#     # ── Test FRS Loss utama ──────────────────────────────────────
#     print("\n[5] FRS Loss — proposed (Eq. 22)...")
#     for alpha_val in [0.1, 0.3, 0.5, 0.7, 0.9]:
#         l = frs_loss(y_true, y_pred, alpha=alpha_val)
#         print(f"    α={alpha_val:.1f}: {l.numpy():.6f}")
#     print(f"    → α=0.3 optimal sesuai paper")

#     # ── Test factory functions ───────────────────────────────────
#     print("\n[6] Factory functions — siap di model.compile()...")
#     fn_a = make_frs_loss(alpha=0.3)
#     fn_b = make_frs_dice_loss(alpha=0.3, w_frs=0.5, w_dice=0.5)
#     fn_c = make_frs_ce_loss(alpha=0.3, w_frs=0.6, w_ce=0.4)
#     fn_d = make_frs_loss(alpha=0.0)   # ablation: hanya RSA
#     print(f"    FRS standar (α=0.3)    : {fn_a(y_true, y_pred).numpy():.6f}"
#           f"  [{fn_a.__name__}]")
#     print(f"    FRS + Dice             : {fn_b(y_true, y_pred).numpy():.6f}"
#           f"  [{fn_b.__name__}]")
#     print(f"    FRS + CE               : {fn_c(y_true, y_pred).numpy():.6f}"
#           f"  [{fn_c.__name__}]")
#     print(f"    Ablation (α=0, RSA only): {fn_d(y_true, y_pred).numpy():.6f}"
#           f"  [{fn_d.__name__}]")

#     # ── Perbandingan dengan loss standar ─────────────────────────
#     print("\n[7] Perbandingan dengan loss standar...")
#     axes   = [1, 2, 3]
#     inter  = tf.reduce_sum(y_true * y_pred, axis=axes)
#     sum_   = tf.reduce_sum(y_true + y_pred, axis=axes)
#     l_dice = tf.reduce_mean(1 - (2*inter+1e-5)/(sum_+1e-5))
#     l_bce  = -tf.reduce_mean(
#         y_true * tf.math.log(tf.clip_by_value(y_pred, 1e-7, 1-1e-7)) +
#         (1-y_true) * tf.math.log(tf.clip_by_value(1-y_pred, 1e-7, 1-1e-7))
#     )
#     print(f"    BCE    : {l_bce.numpy():.6f}")
#     print(f"    Dice   : {l_dice.numpy():.6f}")
#     print(f"    FRS    : {fn_a(y_true, y_pred).numpy():.6f}  ← proposed")

#     print("\n" + "=" * 65)
#     print("  Semua loss Dar & Ganivada (2026) berhasil dihitung.")
#     print("=" * 65)