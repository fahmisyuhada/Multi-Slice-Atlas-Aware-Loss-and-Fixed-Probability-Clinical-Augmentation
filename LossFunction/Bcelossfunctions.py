"""
Implementasi Binary Cross-Entropy (BCE) dan semua variannya
untuk segmentasi medis 2D binary (mandibula CT).

Framework : TensorFlow / Keras
Data      : 2D binary (B, H, W, 1) ← sesuai data mandibula Anda

Loss yang diimplementasikan:
    1.  bce_loss                    — BCE standar (baseline paling dasar)
    2.  bce_ignore_empty            — BCE + ignore empty slices
    3.  weighted_bce_loss           — BCE + class weighting (pos_weight)
    4.  balanced_bce_loss           — BCE + auto-balance dari batch
    5.  focal_bce_loss              — Focal Loss (Lin et al. 2017)
    6.  focal_bce_ignore_empty      — Focal + ignore empty slices
    7.  bce_dice_loss               — BCE + Dice (kombinasi paling umum)
    8.  bce_tversky_loss            — BCE + Tversky (α=0.3, β=0.7)
    9.  bce_tversky_focal_loss      — BCE + Tversky + Focal (loss Anda)
    10. bce_tversky_ignore_empty    — versi lengkap + ignore empty ← UTAMA

Keterangan posisi dalam taksonomi:
    Kategori   : Distribution-based
    Turunan    : Maximum Likelihood → Cross-Entropy → BCE
    Dipakai di : Hampir semua paper sebagai baseline atau komponen
"""

import tensorflow as tf
from typing import Optional


# ═════════════════════════════════════════════════════════════════
# 1. BCE STANDAR  — baseline paling dasar
# ═════════════════════════════════════════════════════════════════

def bce_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    smooth: float = 1e-7,
) -> tf.Tensor:
    """
    Binary Cross-Entropy Loss — baseline paling dasar.

    Formula:
        L = -[y·log(p) + (1-y)·log(1-p)]

    Cara kerja:
        y=1, p→1 : loss → 0    (benar dan yakin → tidak ada penalty)
        y=1, p→0 : loss → ∞    (benar tapi tidak yakin → penalty besar)
        y=0, p→0 : loss → 0    (benar prediksi background)
        y=0, p→1 : loss → ∞    (salah prediksi background)

    Kelemahan untuk segmentasi mandibula:
        - Background >> Foreground → loss didominasi background
        - Semua piksel diberi bobot sama (easy + hard voxel)
        - Tidak mempertimbangkan empty slices

    Args:
        y_true : (B, H, W, 1) — binary ground truth {0, 1}
        y_pred : (B, H, W, 1) — predicted probabilities [0, 1]
        smooth : clipping numerik agar log tidak -inf

    Returns:
        Scalar loss value.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    loss_per_pixel = -(
        y_true * tf.math.log(y_pred) +
        (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    )
    return tf.reduce_mean(loss_per_pixel)


# ═════════════════════════════════════════════════════════════════
# 2. BCE + IGNORE EMPTY SLICES
#    Penting untuk data 2D mandibula — banyak slice tanpa foreground
# ═════════════════════════════════════════════════════════════════

def bce_ignore_empty(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    smooth: float = 1e-7,
) -> tf.Tensor:
    """
    BCE dengan mekanisme ignore empty slices.

    Slice yang tidak mengandung foreground (all-zero GT) tidak
    dihitung dalam loss. Ini penting untuk data 2D mandibula
    karena sekitar 40-60% slice tidak memiliki mandibula sama sekali.

    Tanpa ignore-empty: loss didominasi background dari empty slices
    → model belajar "selalu prediksi background" → Dice rendah.

    Args:
        y_true : (B, H, W, 1) — binary ground truth
        y_pred : (B, H, W, 1) — predicted probabilities
        smooth : numerical stability

    Returns:
        Scalar loss (rata-rata hanya dari slice dengan foreground).
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    # Mask: 1 jika slice ada foreground, 0 jika empty
    has_fg   = tf.cast(
        tf.reduce_sum(y_true, axis=[1, 2, 3]) > 0, tf.float32
    )                                              # (B,)
    has_fg_b = tf.reshape(has_fg, [-1, 1, 1, 1])  # (B,1,1,1) untuk broadcast
    n_valid  = tf.reduce_sum(has_fg) + smooth      # jumlah slice valid

    # BCE per pixel
    loss_per_pixel = -(
        y_true * tf.math.log(y_pred) +
        (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    )

    # Zero-out empty slices, hitung rata-rata hanya dari yang valid
    loss_masked = loss_per_pixel * has_fg_b
    n_pixels    = tf.cast(
        tf.reduce_prod(tf.shape(y_true)[1:]), tf.float32
    )
    return tf.math.divide_no_nan(
        tf.reduce_sum(loss_masked), n_valid * n_pixels
    )


def make_bce_ignore_empty():
    """Factory function — siap pakai di model.compile(loss=...)."""
    def loss_fn(y_true, y_pred):
        return bce_ignore_empty(y_true, y_pred)
    loss_fn.__name__ = 'bce_ignore_empty'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 3. WEIGHTED BCE  — mengatasi class imbalance dengan pos_weight
# ═════════════════════════════════════════════════════════════════

def weighted_bce_loss(
    y_true:     tf.Tensor,
    y_pred:     tf.Tensor,
    pos_weight: float = 10.0,
    smooth:     float = 1e-7,
) -> tf.Tensor:
    """
    Weighted BCE — foreground diberi bobot lebih besar.

    Formula:
        L = -[pos_weight·y·log(p) + (1-y)·log(1-p)]

    Cara menentukan pos_weight:
        pos_weight = N_background / N_foreground
        Untuk mandibula ≈ 10-50 (tergantung dataset)

    Ketika pos_weight=10: false negative (miss foreground) dihukum
    10x lebih berat dari false positive → recall meningkat.

    Args:
        y_true     : (B, H, W, 1)
        y_pred     : (B, H, W, 1)
        pos_weight : bobot untuk foreground (default=10)
        smooth     : numerical stability

    Returns:
        Scalar weighted BCE.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    loss_per_pixel = -(
        pos_weight * y_true * tf.math.log(y_pred) +
        (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    )
    return tf.reduce_mean(loss_per_pixel)


def make_weighted_bce(pos_weight: float = 10.0):
    """Factory function untuk weighted BCE."""
    def loss_fn(y_true, y_pred):
        return weighted_bce_loss(y_true, y_pred, pos_weight=pos_weight)
    loss_fn.__name__ = f'weighted_bce_pw{pos_weight}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 4. BALANCED BCE  — pos_weight dihitung otomatis dari batch
# ═════════════════════════════════════════════════════════════════

def balanced_bce_loss(
    y_true:    tf.Tensor,
    y_pred:    tf.Tensor,
    max_weight: float = 50.0,
    smooth:    float = 1e-7,
) -> tf.Tensor:
    """
    Balanced BCE — pos_weight dihitung dinamis dari distribusi batch.

    pos_weight = N_background / N_foreground (dari batch saat ini)

    Keunggulan vs Weighted BCE:
        - Tidak perlu menentukan pos_weight secara manual
        - Adaptif terhadap variasi distribusi antar batch
        - Lebih stabil saat proporsi fg/bg berubah antar slice

    Args:
        y_true     : (B, H, W, 1)
        y_pred     : (B, H, W, 1)
        max_weight : cap maksimum pos_weight (default=50)
        smooth     : numerical stability

    Returns:
        Scalar balanced BCE.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    # Hitung proporsi fg dan bg dari batch
    n_total = tf.cast(tf.reduce_prod(tf.shape(y_true)), tf.float32)
    n_pos   = tf.reduce_sum(y_true) + smooth
    n_neg   = n_total - n_pos + smooth

    # pos_weight = ratio bg/fg, capped agar tidak explode
    pos_weight = tf.minimum(n_neg / n_pos, max_weight)

    loss_per_pixel = -(
        pos_weight * y_true * tf.math.log(y_pred) +
        (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    )
    return tf.reduce_mean(loss_per_pixel)


def make_balanced_bce(max_weight: float = 50.0):
    """Factory function untuk balanced BCE."""
    def loss_fn(y_true, y_pred):
        return balanced_bce_loss(y_true, y_pred, max_weight=max_weight)
    loss_fn.__name__ = f'balanced_bce_mw{max_weight}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 5. FOCAL LOSS  — Lin et al. 2017 (RetinaNet)
#    Turunan BCE yang fokus ke hard examples
# ═════════════════════════════════════════════════════════════════

def focal_bce_loss(
    y_true:       tf.Tensor,
    y_pred:       tf.Tensor,
    alpha:        float = 0.25,  # balancing factor fg vs bg
    gamma:        float = 2.0,   # focusing parameter
    smooth:       float = 1e-7,
) -> tf.Tensor:
    """
    Focal Loss (Lin et al. 2017) — turunan BCE untuk hard examples.

    Formula:
        FL = -αt · (1 - pt)^γ · log(pt)

    dimana:
        pt = p    jika y=1  (foreground)
        pt = 1-p  jika y=0  (background)
        αt = α    jika y=1
        αt = 1-α  jika y=0

    Cara kerja modulating factor (1-pt)^γ:
        pt tinggi (prediksi yakin & benar) → (1-pt) kecil → loss dikecilkan
        pt rendah (prediksi tidak yakin)   → (1-pt) besar → loss dibiarkan besar

    Efek: Model fokus ke piksel yang sulit diprediksi (boundary, kondil)
    dan mengabaikan piksel yang mudah (interior mandibula, background jauh).

    Parameter:
        alpha = 0.25 : fg mendapat 25%, bg mendapat 75% perhatian
                       (fg lebih jarang → perlu dinaikkan jika FN tinggi)
        gamma = 2.0  : standard Lin et al. (0=BCE biasa, >2=lebih fokus)
        Xu et al. 2021 menggunakan α=0.25, γ=2.0

    Args:
        y_true : (B, H, W, 1)
        y_pred : (B, H, W, 1)
        alpha  : balancing factor [0,1]
        gamma  : focusing exponent ≥ 0
        smooth : numerical stability

    Returns:
        Scalar focal loss.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    # pt: probabilitas prediksi untuk kelas yang benar
    pt = tf.where(tf.cast(y_true, tf.bool), y_pred, 1.0 - y_pred)

    # αt: balancing factor per kelas
    alpha_t = tf.where(tf.cast(y_true, tf.bool),
                       tf.ones_like(y_pred) * alpha,
                       tf.ones_like(y_pred) * (1.0 - alpha))

    # Focal loss per pixel (dihitung per pixel SEBELUM reduction)
    focal_weight = alpha_t * tf.pow(1.0 - pt, gamma)
    loss_per_pixel = -focal_weight * tf.math.log(pt)

    return tf.reduce_mean(loss_per_pixel)


def make_focal_loss(alpha: float = 0.25, gamma: float = 2.0):
    """Factory function untuk focal loss."""
    def loss_fn(y_true, y_pred):
        return focal_bce_loss(y_true, y_pred, alpha=alpha, gamma=gamma)
    loss_fn.__name__ = f'focal_a{alpha}_g{gamma}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 6. FOCAL + IGNORE EMPTY
# ═════════════════════════════════════════════════════════════════

def focal_bce_ignore_empty(
    y_true:  tf.Tensor,
    y_pred:  tf.Tensor,
    alpha:   float = 0.25,
    gamma:   float = 2.0,
    smooth:  float = 1e-7,
) -> tf.Tensor:
    """
    Focal Loss + ignore empty slices.

    Kombinasi focal (hard example mining) dengan ignore-empty
    (stabilitas slice kosong). Cocok untuk data 2D mandibula.

    Args:
        y_true : (B, H, W, 1)
        y_pred : (B, H, W, 1)
        alpha  : focal balancing factor
        gamma  : focal focusing parameter
        smooth : numerical stability
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    # Ignore empty mask
    has_fg   = tf.cast(
        tf.reduce_sum(y_true, axis=[1, 2, 3]) > 0, tf.float32
    )
    has_fg_b = tf.reshape(has_fg, [-1, 1, 1, 1])
    n_valid  = tf.reduce_sum(has_fg) + smooth

    # Focal loss per pixel
    pt      = tf.where(tf.cast(y_true, tf.bool), y_pred, 1.0 - y_pred)
    alpha_t = tf.where(tf.cast(y_true, tf.bool),
                       tf.ones_like(y_pred) * alpha,
                       tf.ones_like(y_pred) * (1.0 - alpha))
    loss_per_pixel = -alpha_t * tf.pow(1.0 - pt, gamma) * tf.math.log(pt)

    # Apply mask
    loss_masked = loss_per_pixel * has_fg_b
    n_pixels    = tf.cast(
        tf.reduce_prod(tf.shape(y_true)[1:]), tf.float32
    )
    return tf.math.divide_no_nan(
        tf.reduce_sum(loss_masked), n_valid * n_pixels
    )


def make_focal_ignore_empty(alpha: float = 0.25, gamma: float = 2.0):
    """Factory function untuk focal + ignore empty."""
    def loss_fn(y_true, y_pred):
        return focal_bce_ignore_empty(y_true, y_pred, alpha=alpha, gamma=gamma)
    loss_fn.__name__ = f'focal_ignore_a{alpha}_g{gamma}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 7. BCE + DICE  — kombinasi paling umum di literatur
# ═════════════════════════════════════════════════════════════════

def bce_dice_loss(
    y_true:      tf.Tensor,
    y_pred:      tf.Tensor,
    bce_weight:  float = 0.5,
    dice_weight: float = 0.5,
    smooth:      float = 1e-6,
) -> tf.Tensor:
    """
    BCE + Dice Loss — kombinasi paling umum dalam segmentasi medis.

    L = w_bce · BCE + w_dice · (1 - Dice)

    Filosofi:
        BCE : optimalkan setiap piksel secara independen
        Dice: optimalkan tumpang tindih keseluruhan region
        Keduanya saling melengkapi — BCE stabil di awal training,
        Dice mendorong akurasi region di akhir training.

    Args:
        y_true      : (B, H, W, 1)
        y_pred      : (B, H, W, 1)
        bce_weight  : bobot komponen BCE
        dice_weight : bobot komponen Dice
        smooth      : numerical stability

    Returns:
        Scalar combined loss.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # BCE
    l_bce = tf.reduce_mean(-(
        y_true * tf.math.log(y_pred) +
        (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    ))

    # Dice
    axes = [1, 2, 3]
    tp   = tf.reduce_sum(y_true * y_pred, axis=axes)
    den  = tf.reduce_sum(y_true + y_pred, axis=axes)
    dice = tf.reduce_mean((2.0 * tp + smooth) / (den + smooth))
    l_dice = 1.0 - dice

    return bce_weight * l_bce + dice_weight * l_dice


def make_bce_dice(bce_weight: float = 0.5, dice_weight: float = 0.5):
    """Factory function untuk BCE + Dice."""
    def loss_fn(y_true, y_pred):
        return bce_dice_loss(y_true, y_pred,
                              bce_weight=bce_weight,
                              dice_weight=dice_weight)
    loss_fn.__name__ = f'bce_dice_bw{bce_weight}_dw{dice_weight}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 8. BCE + TVERSKY  — BCE + kontrol FP/FN untuk mandibula
# ═════════════════════════════════════════════════════════════════

def bce_tversky_loss(
    y_true:         tf.Tensor,
    y_pred:         tf.Tensor,
    t_alpha:        float = 0.3,   # FP weight
    t_beta:         float = 0.7,   # FN weight (β>α → sensitif FN)
    bce_weight:     float = 0.5,
    tversky_weight: float = 0.5,
    smooth:         float = 1e-6,
) -> tf.Tensor:
    """
    BCE + Tversky Loss.

    Tversky Index (TI):
        TI = TP / (TP + α·FP + β·FN)

    Dengan α=0.3, β=0.7:
        - FN dihukum 2.33x lebih berat dari FP
        - Recall lebih tinggi → tidak melewatkan bagian mandibula
        - Cocok untuk organ yang lebih penting dideteksi semua (recall > precision)

    Ini adalah dasar dari loss function Anda (sebelum ditambah Focal + ignore-empty).

    Args:
        y_true         : (B, H, W, 1)
        y_pred         : (B, H, W, 1)
        t_alpha        : Tversky FP weight (kecil = kurang hukum FP)
        t_beta         : Tversky FN weight (besar = lebih hukum FN)
        bce_weight     : bobot BCE
        tversky_weight : bobot Tversky
        smooth         : numerical stability
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # BCE
    l_bce = tf.reduce_mean(-(
        y_true * tf.math.log(y_pred) +
        (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    ))

    # Tversky
    axes = [1, 2, 3]
    tp   = tf.reduce_sum(y_true * y_pred,           axis=axes)
    fp   = tf.reduce_sum((1.0 - y_true) * y_pred,  axis=axes)
    fn   = tf.reduce_sum(y_true * (1.0 - y_pred),  axis=axes)
    ti   = (tp + smooth) / (tp + t_alpha*fp + t_beta*fn + smooth)
    l_tversky = tf.reduce_mean(1.0 - ti)

    return bce_weight * l_bce + tversky_weight * l_tversky


def make_bce_tversky(
    t_alpha: float = 0.3,
    t_beta:  float = 0.7,
    bce_weight: float = 0.5,
    tversky_weight: float = 0.5,
):
    """Factory function untuk BCE + Tversky."""
    def loss_fn(y_true, y_pred):
        return bce_tversky_loss(y_true, y_pred,
                                 t_alpha=t_alpha, t_beta=t_beta,
                                 bce_weight=bce_weight,
                                 tversky_weight=tversky_weight)
    loss_fn.__name__ = f'bce_tvk_ta{t_alpha}_tb{t_beta}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 9. BCE + TVERSKY + FOCAL  — tiga komponen sekaligus
# ═════════════════════════════════════════════════════════════════

def bce_tversky_focal_loss(
    y_true:         tf.Tensor,
    y_pred:         tf.Tensor,
    t_alpha:        float = 0.3,
    t_beta:         float = 0.7,
    focal_alpha:    float = 0.25,
    focal_gamma:    float = 2.0,
    bce_weight:     float = 0.4,
    tversky_weight: float = 0.4,
    focal_weight:   float = 0.2,
    smooth:         float = 1e-6,
    from_logits:    bool  = False,
) -> tf.Tensor:
    """
    BCE + Tversky + Focal Loss — tiga komponen sekaligus.

    Setiap komponen punya peran berbeda:
        BCE     : stabilitas gradien, signal per piksel
        Tversky : kontrol FP/FN secara eksplisit via α dan β
        Focal   : fokus ke hard examples (boundary, kondil)

    ─── DIAGNOSIS LOSS NEGATIF / DICE = 0 ─────────────────────
    Gejala  : loss = -12000, dice ≈ 0, precision = 0
    Penyebab: model output BELUM melalui sigmoid
              → y_pred bisa negatif → log(negatif) = NaN/Inf
    Solusi  : set from_logits=True ATAU pastikan model pakai
              activation='sigmoid' di layer terakhir

    Cara cek output model:
        y_sample = model(x_sample, training=False)
        print(y_sample.numpy().min(), y_sample.numpy().max())
        # Jika min < 0  → from_logits=True
        # Jika range [0,1] → from_logits=False (default)

    Args:
        y_true         : (B, H, W, 1)
        y_pred         : (B, H, W, 1) — probabilitas atau logit
        t_alpha        : Tversky FP weight
        t_beta         : Tversky FN weight
        focal_alpha    : Focal balancing factor
        focal_gamma    : Focal focusing parameter
        bce_weight     : bobot BCE
        tversky_weight : bobot Tversky
        focal_weight   : bobot Focal
        smooth         : numerical stability
        from_logits    : True jika model output belum sigmoid
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # ── GUARD 1: konversi logit → probabilitas ────────────────
    if from_logits:
        y_pred = tf.nn.sigmoid(y_pred)

    # ── GUARD 2: auto-detect jika y_pred di luar [0,1] ───────
    # safety net jika from_logits lupa di-set
    y_pred = tf.cond(
        tf.logical_or(tf.reduce_min(y_pred) < 0.0,
                      tf.reduce_max(y_pred) > 1.0),
        lambda: tf.nn.sigmoid(y_pred),
        lambda: y_pred
    )

    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # ── BCE ──────────────────────────────────────────────────
    bce_per_pixel = -(
        y_true * tf.math.log(y_pred) +
        (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    )
    l_bce = tf.reduce_mean(bce_per_pixel)

    # ── Tversky ──────────────────────────────────────────────
    axes = [1, 2, 3]
    tp   = tf.reduce_sum(y_true * y_pred,           axis=axes)
    fp   = tf.reduce_sum((1.0 - y_true) * y_pred,  axis=axes)
    fn   = tf.reduce_sum(y_true * (1.0 - y_pred),  axis=axes)
    ti   = (tp + smooth) / (tp + t_alpha*fp + t_beta*fn + smooth)
    l_tversky = tf.reduce_mean(1.0 - ti)

    # ── Focal (per pixel, BUKAN dari scalar BCE) ──────────────
    pt      = tf.where(tf.cast(y_true, tf.bool), y_pred, 1.0 - y_pred)
    alpha_t = tf.where(tf.cast(y_true, tf.bool),
                       tf.ones_like(y_pred) * focal_alpha,
                       tf.ones_like(y_pred) * (1.0 - focal_alpha))
    l_focal = tf.reduce_mean(-alpha_t * tf.pow(1.0 - pt, focal_gamma) * tf.math.log(pt))

    return bce_weight * l_bce + tversky_weight * l_tversky + focal_weight * l_focal


def make_bce_tversky_focal(
    t_alpha:        float = 0.3,
    t_beta:         float = 0.7,
    focal_alpha:    float = 0.25,
    focal_gamma:    float = 2.0,
    bce_weight:     float = 0.4,
    tversky_weight: float = 0.4,
    focal_weight:   float = 0.2,
    from_logits:    bool  = False,
):
    """Factory function untuk BCE + Tversky + Focal.

    from_logits=True : model pakai activation='linear' (output = logit)
    from_logits=False: model pakai activation='sigmoid' (output = prob)
    """
    def loss_fn(y_true, y_pred):
        return bce_tversky_focal_loss(
            y_true, y_pred,
            t_alpha=t_alpha, t_beta=t_beta,
            focal_alpha=focal_alpha, focal_gamma=focal_gamma,
            bce_weight=bce_weight, tversky_weight=tversky_weight,
            focal_weight=focal_weight,
            from_logits=from_logits,
        )
    loss_fn.__name__ = (
        f'bce_tvk_focal_ta{t_alpha}_tb{t_beta}_'
        f'fa{focal_alpha}_fg{focal_gamma}'
    )
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 10. BCE + TVERSKY + FOCAL + IGNORE EMPTY  ← LOSS UTAMA
#     Versi lengkap — loss function Anda (baseline penelitian)
# ═════════════════════════════════════════════════════════════════

def bce_tversky_ignore_empty_weight(
    y_true:         tf.Tensor,
    y_pred:         tf.Tensor,
    alpha:          float = 0.3,    # Tversky FP weight
    beta:           float = 0.7,    # Tversky FN weight
    smooth:         float = 1e-6,
    bce_weight:     float = 0.5,
    tversky_weight: float = 0.5,
    focal_alpha:    float = 0.25,
    focal_gamma:    float = 2.0,
) -> tf.Tensor:
    """
    BCE + Tversky + Focal + Ignore Empty — LOSS UTAMA Anda.

    Ini adalah loss function baseline yang sudah Anda gunakan,
    dengan perbaikan focal yang dihitung per-pixel (bukan dari
    scalar BCE — bug yang sudah diidentifikasi sebelumnya).

    Komponen dan fungsinya:
        BCE          : stabilitas gradien awal training
        Tversky      : kontrol FP/FN eksplisit (α=0.3, β=0.7)
        Focal        : menekan piksel mudah, fokus ke boundary
        Ignore-empty : hanya hitung slice yang ada foreground

    Args:
        y_true         : (B, H, W, 1) binary ground truth
        y_pred         : (B, H, W, 1) predicted probabilities
        alpha          : Tversky FP weight (default 0.3)
        beta           : Tversky FN weight (default 0.7)
        smooth         : numerical stability
        bce_weight     : bobot BCE
        tversky_weight : bobot Tversky
        focal_alpha    : Focal balancing factor
        focal_gamma    : Focal focusing parameter

    Returns:
        Scalar total loss.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # ── Ignore empty slices ───────────────────────────────────
    has_fg   = tf.cast(
        tf.reduce_sum(y_true, axis=[1, 2, 3]) > 0, tf.float32
    )                                              # (B,)
    has_fg_b = tf.reshape(has_fg, [-1, 1, 1, 1])  # broadcast
    n_valid  = tf.reduce_sum(has_fg) + smooth
    n_pixels = tf.cast(
        tf.reduce_prod(tf.shape(y_true)[1:]), tf.float32
    )

    # ── 1. BCE (ignore empty) ─────────────────────────────────
    bce_per_pixel = -(
        y_true * tf.math.log(y_pred) +
        (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    )
    l_bce = tf.math.divide_no_nan(
        tf.reduce_sum(bce_per_pixel * has_fg_b),
        n_valid * n_pixels
    )

    # ── 2. Tversky (ignore empty) ─────────────────────────────
    axes = [1, 2, 3]
    tp   = tf.reduce_sum(y_true * y_pred,           axis=axes)  # (B,)
    fp   = tf.reduce_sum((1.0-y_true) * y_pred,    axis=axes)
    fn   = tf.reduce_sum(y_true * (1.0-y_pred),    axis=axes)
    ti   = (tp + smooth) / (tp + alpha*fp + beta*fn + smooth)
    ti   = ti * has_fg  # zero-out empty slices
    l_tversky = 1.0 - tf.math.divide_no_nan(
        tf.reduce_sum(ti), n_valid
    )

    # ── 3. Focal per-pixel (FIX: dihitung dari y_pred langsung) ─
    pt      = tf.where(tf.cast(y_true, tf.bool), y_pred, 1.0 - y_pred)
    alpha_t = tf.where(tf.cast(y_true, tf.bool),
                       tf.ones_like(y_pred) * focal_alpha,
                       tf.ones_like(y_pred) * (1.0 - focal_alpha))
    focal_per_pixel = -alpha_t * tf.pow(1.0 - pt, focal_gamma) * tf.math.log(pt)
    l_focal = tf.math.divide_no_nan(
        tf.reduce_sum(focal_per_pixel * has_fg_b),
        n_valid * n_pixels
    )

    # ── Combine ───────────────────────────────────────────────
    return bce_weight * l_bce + tversky_weight * l_tversky + l_focal


def make_bce_tversky_ignore_empty(
    alpha:          float = 0.3,
    beta:           float = 0.7,
    bce_weight:     float = 0.5,
    tversky_weight: float = 0.5,
    focal_alpha:    float = 0.25,
    focal_gamma:    float = 2.0,
):
    """
    Factory function — LOSS UTAMA Anda, siap di model.compile.

    Contoh:
        from bce_loss_functions import make_bce_tversky_ignore_empty
        import Metrics as mt

        loss_fn = make_bce_tversky_ignore_empty(
            alpha=0.3, beta=0.7,
            bce_weight=0.5, tversky_weight=0.5,
        )
        model.compile(
            optimizer   = optimizer,
            loss        = loss_fn,
            jit_compile = False,
            metrics     = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        return bce_tversky_ignore_empty_weight(
            y_true, y_pred,
            alpha=alpha, beta=beta,
            bce_weight=bce_weight, tversky_weight=tversky_weight,
            focal_alpha=focal_alpha, focal_gamma=focal_gamma,
        )
    loss_fn.__name__ = (
        f'bce_tvk_ignore_a{alpha}_b{beta}_'
        f'bw{bce_weight}_tw{tversky_weight}'
    )
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# QUICK TEST
# ═════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    tf.random.set_seed(42)

    print("=" * 62)
    print("  BCE & Varian — Quick Test")
    print("  Data: 2D binary (B=4, H=128, W=128, C=1)")
    print("=" * 62)

    B, H, W, C = 4, 128, 128, 1
    y_true = tf.cast(tf.random.uniform((B,H,W,C)) > 0.8, tf.float32)
    y_pred = tf.sigmoid(tf.random.normal((B,H,W,C)))

    # Simulasi 1 empty slice
    y_true_with_empty = tf.concat([
        tf.zeros((1,H,W,C)),   # ← slice kosong
        y_true[1:]
    ], axis=0)

    print(f"\n  y_true FG ratio : {tf.reduce_mean(y_true).numpy():.3f}")
    print(f"  y_pred range    : [{tf.reduce_min(y_pred).numpy():.3f}, "
          f"{tf.reduce_max(y_pred).numpy():.3f}]")
    print("-" * 62)

    results = {
        # ── Distribution-based ──────────────────────────────
        "1. BCE standar"            : bce_loss(y_true, y_pred),
        "2. BCE ignore-empty"       : bce_ignore_empty(y_true_with_empty, y_pred),
        "3. Weighted BCE (pw=10)"   : weighted_bce_loss(y_true, y_pred, pos_weight=10.0),
        "4. Balanced BCE"           : balanced_bce_loss(y_true, y_pred),
        "5. Focal (α=0.25, γ=2)"    : focal_bce_loss(y_true, y_pred),
        "6. Focal + ignore-empty"   : focal_bce_ignore_empty(y_true_with_empty, y_pred),
        # ── Compound ────────────────────────────────────────
        "7. BCE + Dice"             : bce_dice_loss(y_true, y_pred),
        "8. BCE + Tversky"          : bce_tversky_loss(y_true, y_pred),
        "9. BCE + Tversky + Focal"  : bce_tversky_focal_loss(y_true, y_pred),
        "10. BCE+Tvk+Focal+IgnEmp"  : bce_tversky_ignore_empty_weight(
                                          y_true_with_empty, y_pred),
    }

    for name, val in results.items():
        print(f"  {name:<30} : {val.numpy():.6f}")

    print("-" * 62)
    print("  Factory functions:")
    fns = [
        make_bce_ignore_empty(),
        make_weighted_bce(pos_weight=10.0),
        make_balanced_bce(),
        make_focal_loss(),
        make_focal_ignore_empty(),
        make_bce_dice(),
        make_bce_tversky(),
        make_bce_tversky_focal(),
        make_bce_tversky_ignore_empty(),
    ]
    for fn in fns:
        val = fn(y_true, y_pred)
        print(f"  {fn.__name__:<45}: {val.numpy():.6f}")

    print("=" * 62)
    print("  Semua BCE varian berhasil dihitung.")
    print("=" * 62)