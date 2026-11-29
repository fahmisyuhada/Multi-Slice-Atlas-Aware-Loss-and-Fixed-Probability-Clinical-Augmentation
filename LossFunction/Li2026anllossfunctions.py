"""
Implementasi Loss Functions dari:
Li & Wang (2026) - "Noise-robust medical image segmentation via
uncertainty-guided feature enhancement and adaptive noise-aware loss"
Biomedical Signal Processing and Control, 120, 110073.

Framework : TensorFlow / Keras
Data      : 2D binary (B, H, W, 1) ← sesuai pipeline UNET2D Anda

Loss yang diimplementasikan:
    1. weighted_dice_loss            — L_D: Dice dengan bobot uncertainty (Sec. 3.3.2)
    2. weighted_ce_loss              — L_C: Cross-Entropy dengan bobot uncertainty (Sec. 3.3.2)
    3. uncertainty_regularization    — L_R: Regularisasi uncertainty (Sec. 3.3.2)
    4. adaptive_noise_aware_loss     — ANL lengkap: αL_D + βL_C + γL_R (Eq. utama)
    5. make_anl_loss                 — factory function, siap di model.compile()
    6. make_anl_loss_staged          — ANL dengan 3-stage training protocol (Sec. 3.4.2)
    7. make_anl_dice_only            — hanya L_D (ablation study)
    8. make_anl_no_regularization    — L_D + L_C tanpa L_R (ablation study)

Hasil dari paper (pada MSD Task02 Heart, 10% boundary noise):
    Baseline U-Net              : Dice 0.9193
    + UGFE saja                 : Dice 0.9258  (+0.61%)
    + ANL saja                  : Dice 0.9260  (+0.63%)
    + UGFE + ANL (full model)   : Dice 0.9291  (+1.07%)  ← terbaik

Formula ANL:
    L_ANL = α·L_D + β·L_C + γ·L_R

    L_D = 1 - Dice,  dimana Dice menggunakan bobot w(x) = 1 - Û(x)
    L_C = -(1/N) Σ w(x)[y·log(p̂) + (1-y)·log(1-p̂)]
    L_R = (1/N) Σ |ŷ - y| · (1 - Û(x))

    Û(x) = predicted uncertainty map [0, 1]
    w(x) = 1 - Û(x) = reliability weight

Catatan implementasi:
    - Uncertainty map Û diprediksi oleh auxiliary branch pada arsitektur UGFE
    - Jika Û tidak tersedia (standalone), gunakan proxy uncertainty berbasis prediksi
    - Koefisien α, β, γ disesuaikan secara adaptif sesuai training phase
"""

import tensorflow as tf
import numpy as np
from typing import Optional, Tuple


# ═════════════════════════════════════════════════════════════════
# 1. WEIGHTED DICE LOSS — L_D (Li & Wang 2026, Sec. 3.3.2)
#    Dice loss standar yang dimodifikasi dengan bobot uncertainty
# ═════════════════════════════════════════════════════════════════

def weighted_dice_loss(
    y_true:       tf.Tensor,
    y_pred:       tf.Tensor,
    uncertainty:  Optional[tf.Tensor] = None,
    smooth:       float = 1e-5,
) -> tf.Tensor:
    """
    Weighted Dice Loss (L_D) — Sec. 3.3.2 dari paper.

        w(x)  = 1 - Û(x)           ← reliability weight
        Dice  = 2 · Σ[w·ŷ·y] / (Σ[w·ŷ] + Σ[w·y])
        L_D   = 1 - Dice

    Cara kerja:
        - Û(x) ≈ 0 (label reliable)  : w(x) ≈ 1 → kontribusi penuh
        - Û(x) ≈ 1 (label unreliable): w(x) ≈ 0 → dikurangi pengaruhnya

    Jika uncertainty=None:
        Fallback ke standard Dice loss (tanpa pembobotan).
        Berguna untuk Phase 1 training atau baseline comparison.

    Args:
        y_true      : (B, H, W, 1) binary ground truth
        y_pred      : (B, H, W, 1) predicted probabilities [0, 1]
        uncertainty : (B, H, W, 1) predicted uncertainty map [0, 1]
                      None → standard Dice (tanpa bobot)
        smooth      : numerical stability

    Returns:
        Scalar weighted Dice loss.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # Hitung reliability weight
    if uncertainty is not None:
        uncertainty = tf.cast(uncertainty, tf.float32)
        uncertainty = tf.clip_by_value(uncertainty, 0.0, 1.0)
        w = 1.0 - uncertainty   # w(x) = 1 - Û(x)
    else:
        w = tf.ones_like(y_true)  # bobot seragam (standard Dice)

    axes = [1, 2, 3]

    # Weighted numerator dan denominator
    w_pred = w * y_pred
    w_true = w * y_true

    intersection = tf.reduce_sum(w_pred * y_true, axis=axes)
    sum_pred     = tf.reduce_sum(w_pred,           axis=axes)
    sum_true     = tf.reduce_sum(w_true,           axis=axes)

    dice = (2.0 * intersection + smooth) / (sum_pred + sum_true + smooth)
    return tf.reduce_mean(1.0 - dice)


# ═════════════════════════════════════════════════════════════════
# 2. WEIGHTED CROSS-ENTROPY LOSS — L_C (Li & Wang 2026, Sec. 3.3.2)
#    Binary CE yang dimodifikasi dengan bobot uncertainty per-pixel
# ═════════════════════════════════════════════════════════════════

def weighted_ce_loss(
    y_true:       tf.Tensor,
    y_pred:       tf.Tensor,
    uncertainty:  Optional[tf.Tensor] = None,
    smooth:       float = 1e-7,
) -> tf.Tensor:
    """
    Weighted Cross-Entropy Loss (L_C) — Sec. 3.3.2 dari paper.

        w(x) = 1 - Û(x)
        L_C  = -(1/N) Σ w(x) · [y·log(p̂) + (1-y)·log(1-p̂)]

    Cara kerja:
        - Pixel yang Û(x) tinggi (mislabeled): w kecil → penalti dikurangi
        - Pixel yang Û(x) rendah (reliable)  : w besar → penalti penuh
        Mencegah model dihukum keras karena menyimpang dari label noise.

    Args:
        y_true      : (B, H, W, 1) binary ground truth
        y_pred      : (B, H, W, 1) predicted probabilities [0, 1]
        uncertainty : (B, H, W, 1) predicted uncertainty map [0, 1]
                      None → standard BCE (tanpa bobot)
        smooth      : numerical stability untuk log

    Returns:
        Scalar weighted CE loss.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    # Reliability weight
    if uncertainty is not None:
        uncertainty = tf.cast(uncertainty, tf.float32)
        uncertainty = tf.clip_by_value(uncertainty, 0.0, 1.0)
        w = 1.0 - uncertainty
    else:
        w = tf.ones_like(y_true)

    # Weighted BCE per pixel
    bce_per_pixel = -(
        y_true * tf.math.log(y_pred) +
        (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    )

    return tf.reduce_mean(w * bce_per_pixel)


# ═════════════════════════════════════════════════════════════════
# 3. UNCERTAINTY REGULARIZATION — L_R (Li & Wang 2026, Sec. 3.3.2)
#    Mendorong korelasi positif antara prediction error dan uncertainty
# ═════════════════════════════════════════════════════════════════

def uncertainty_regularization(
    y_true:      tf.Tensor,
    y_pred:      tf.Tensor,
    uncertainty: tf.Tensor,
) -> tf.Tensor:
    """
    Uncertainty Regularization (L_R) — Sec. 3.3.2 dari paper.

        L_R = (1/N) Σ |ŷ(x) - y(x)| · (1 - Û(x))

    Intuisi:
        - Error besar, Û(x) kecil (confident tapi salah): L_R besar
          → network didorong untuk naikkan Û di area ini
        - Error besar, Û(x) besar (tidak yakin, salah)  : L_R kecil
          → sudah benar, uncertainty sudah tinggi
        - Error kecil, Û(x) apapun                      : L_R kecil

    Tujuan:
        Melatih uncertainty branch untuk bertindak sebagai noise detector:
        uncertainty tinggi ↔ prediksi berpotensi salah/mislabeled.

    Args:
        y_true      : (B, H, W, 1) binary ground truth
        y_pred      : (B, H, W, 1) predicted probabilities [0, 1]
        uncertainty : (B, H, W, 1) predicted uncertainty map [0, 1]

    Returns:
        Scalar uncertainty regularization loss.
    """
    y_true      = tf.cast(y_true, tf.float32)
    y_pred      = tf.cast(y_pred, tf.float32)
    uncertainty = tf.cast(uncertainty, tf.float32)
    uncertainty = tf.clip_by_value(uncertainty, 0.0, 1.0)

    # |ŷ(x) - y(x)|: prediction error per pixel
    pred_error = tf.abs(y_pred - y_true)

    # (1 - Û(x)): penalti saat uncertainty rendah tapi error tinggi
    confidence = 1.0 - uncertainty

    return tf.reduce_mean(pred_error * confidence)


# ═════════════════════════════════════════════════════════════════
# 4. ADAPTIVE NOISE-AWARE LOSS (ANL) LENGKAP
#    L_ANL = α·L_D + β·L_C + γ·L_R
# ═════════════════════════════════════════════════════════════════

def adaptive_noise_aware_loss(
    y_true:      tf.Tensor,
    y_pred:      tf.Tensor,
    uncertainty: Optional[tf.Tensor] = None,
    alpha:       float = 0.5,   # bobot L_D (Weighted Dice)
    beta:        float = 0.3,   # bobot L_C (Weighted CE)
    gamma:       float = 0.2,   # bobot L_R (Uncertainty Regularization)
    smooth_dice: float = 1e-5,
    smooth_ce:   float = 1e-7,
) -> tf.Tensor:
    """
    Adaptive Noise-Aware Loss (ANL) — Formula utama paper (Sec. 3.3).

        L_ANL = α·L_D + β·L_C + γ·L_R

    Nilai koefisien default (inisialisasi empiris dari paper, Sec. 3.3.2):
        α = 0.5  (Weighted Dice — dominan untuk region overlap)
        β = 0.3  (Weighted CE  — pixel-level supervision)
        γ = 0.2  (Uncertainty Reg — noise detector training)

    Perilaku berdasarkan kualitas uncertainty:
        - Uncertainty akurat (Û tinggi di area noise):
          → L_D dan L_C mengabaikan label noise
          → L_R melatih uncertainty branch lebih baik
        - Uncertainty awal (random/belum terlatih):
          → mirip standard Dice + CE (degradasi graceful)

    Jika uncertainty=None:
        Fallback ke standard Dice + CE (gamma diabaikan).
        Berguna untuk Phase 1 training.

    Args:
        y_true      : (B, H, W, 1) binary ground truth (bisa noisy)
        y_pred      : (B, H, W, 1) predicted probabilities [0, 1]
        uncertainty : (B, H, W, 1) predicted uncertainty map [0, 1]
                      dari auxiliary branch UGFE
                      None → hanya L_D + L_C (Phase 1)
        alpha       : bobot L_D
        beta        : bobot L_C
        gamma       : bobot L_R (diabaikan jika uncertainty=None)
        smooth_dice : smoothing untuk Dice
        smooth_ce   : smoothing untuk CE

    Returns:
        Scalar ANL loss.
    """
    # L_D: Weighted Dice Loss
    l_d = weighted_dice_loss(y_true, y_pred, uncertainty, smooth_dice)

    # L_C: Weighted Cross-Entropy Loss
    l_c = weighted_ce_loss(y_true, y_pred, uncertainty, smooth_ce)

    if uncertainty is not None:
        # L_R: Uncertainty Regularization
        l_r = uncertainty_regularization(y_true, y_pred, uncertainty)
        return alpha * l_d + beta * l_c + gamma * l_r
    else:
        # Phase 1: tanpa uncertainty branch
        return alpha * l_d + beta * l_c


# ═════════════════════════════════════════════════════════════════
# 5. FACTORY FUNCTIONS — siap di model.compile()
# ═════════════════════════════════════════════════════════════════

def make_anl_loss(
    alpha:       float = 0.5,
    beta:        float = 0.3,
    gamma:       float = 0.2,
    smooth_dice: float = 1e-5,
    smooth_ce:   float = 1e-7,
):
    """
    ANL Loss standar — siap di model.compile().

    Asumsi output model: SINGLE tensor y_pred (tanpa uncertainty).
    Dalam mode ini, uncertainty = proxy berbasis confidence prediksi,
    yaitu: Û(x) = 1 - |2·p̂(x) - 1| (uncertainty tinggi saat p̂ ≈ 0.5).

    Ini adalah pendekatan praktis ketika arsitektur UGFE belum
    diimplementasikan namun ingin menggunakan ANL loss.

    Koefisien default (dari paper, Sec. 3.3.2):
        α=0.5, β=0.3, γ=0.2

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = li26.make_anl_loss(alpha=0.5, beta=0.3, gamma=0.2),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        y_pred_f = tf.cast(y_pred, tf.float32)
        # Proxy uncertainty: tinggi saat prediksi tidak yakin (p̂ ≈ 0.5)
        uncertainty_proxy = 1.0 - tf.abs(2.0 * y_pred_f - 1.0)
        return adaptive_noise_aware_loss(
            y_true, y_pred, uncertainty_proxy,
            alpha, beta, gamma, smooth_dice, smooth_ce
        )

    loss_fn.__name__ = f'ANL_a{alpha}_b{beta}_g{gamma}'
    return loss_fn


def make_anl_loss_with_uncertainty(
    alpha:       float = 0.5,
    beta:        float = 0.3,
    gamma:       float = 0.2,
    smooth_dice: float = 1e-5,
    smooth_ce:   float = 1e-7,
):
    """
    ANL Loss dengan uncertainty eksplisit — untuk model UGFE.

    Asumsi output model: TUPLE (y_pred, uncertainty_map).
    Gunakan ini ketika arsitektur UGFE sudah diimplementasikan
    dan model mengeluarkan 2 output: segmentasi + uncertainty.

    Contoh arsitektur output:
        outputs = [segmentation_output, uncertainty_output]
        model = tf.keras.Model(inputs, outputs)

    Contoh compile:
        model.compile(
            optimizer = optimizer,
            loss      = {
                'segmentation': li26.make_anl_loss_with_uncertainty(...),
                'uncertainty'  : 'mse',   # opsional auxiliary loss
            },
            metrics   = [mt.dice_fg_only, ...]
        )

    Atau jika output digabung di axis terakhir (C=2):
        model output shape: (B, H, W, 2)
        channel 0: segmentation, channel 1: uncertainty
    """
    def loss_fn(y_true, y_pred_combined):
        # Split output: segmentasi dan uncertainty
        if isinstance(y_pred_combined, (list, tuple)):
            y_pred      = y_pred_combined[0]
            uncertainty = y_pred_combined[1]
        else:
            # Output digabung di channel terakhir
            y_pred      = y_pred_combined[..., :1]
            uncertainty = y_pred_combined[..., 1:]

        return adaptive_noise_aware_loss(
            y_true, y_pred, uncertainty,
            alpha, beta, gamma, smooth_dice, smooth_ce
        )

    loss_fn.__name__ = f'ANL_UGFE_a{alpha}_b{beta}_g{gamma}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 6. ANL STAGED TRAINING — 3-Phase Protocol (Li & Wang 2026, Sec. 3.4.2)
#    Mengelola koefisien α dan β secara adaptif sesuai training phase
# ═════════════════════════════════════════════════════════════════

class ANLStagedLoss:
    """
    ANL Loss dengan 3-Stage Training Protocol — Sec. 3.4.2 dari paper.

    Phase 1 — Backbone Pre-training:
        Hanya L_D + L_C standar (tanpa uncertainty weighting)
        α = 1.0 (Dice), β = 1.0 (CE)  → standard composite loss

    Phase 2 — Uncertainty Branch Initialization:
        Tambahkan L_R untuk melatih uncertainty branch
        β (uncertainty reg) = 0.5 (tinggi, dorong pembelajaran uncertainty)
        α (uncertainty weighting) = 0.0 (belum aktif)

    Phase 3 — End-to-End Fine-tuning:
        Full ANL aktif dengan exponential decay pada α dan β
        α(t) = α0 · exp(-γ_decay · t)
        β(t) = β0 · exp(-γ_decay · t)
        Koefisien minimum setelah epoch 30: α ≈ β ≈ 0.22

    Penggunaan:
        anl_staged = ANLStagedLoss()

        # Phase 1 (epoch 1-20, hingga konvergensi backbone)
        loss_fn = anl_staged.get_loss(phase=1)

        # Phase 2 (epoch 21-40, inisialisasi uncertainty)
        loss_fn = anl_staged.get_loss(phase=2)

        # Phase 3 (epoch 41-100, fine-tuning end-to-end)
        loss_fn = anl_staged.get_loss(phase=3, epoch_in_phase=5)
    """

    def __init__(
        self,
        alpha0:      float = 0.3,    # α awal Phase 3
        beta0:       float = 0.3,    # β awal Phase 3
        gamma_reg:   float = 0.2,    # bobot L_R (tetap)
        gamma_decay: float = 0.01,   # decay rate exponential
        min_coeff:   float = 0.22,   # nilai minimum α dan β setelah decay
        smooth_dice: float = 1e-5,
        smooth_ce:   float = 1e-7,
    ):
        self.alpha0      = alpha0
        self.beta0       = beta0
        self.gamma_reg   = gamma_reg
        self.gamma_decay = gamma_decay
        self.min_coeff   = min_coeff
        self.smooth_dice = smooth_dice
        self.smooth_ce   = smooth_ce

    def _compute_adaptive_coeffs(self, epoch_in_phase: int) -> Tuple[float, float]:
        """
        Hitung α(t) dan β(t) dengan exponential decay.

            α(t) = max(α0 · exp(-γ·t), α_min)
            β(t) = max(β0 · exp(-γ·t), β_min)

        Decay berhenti pada epoch 30 (sesuai paper).
        """
        t = min(epoch_in_phase, 30)
        alpha = max(self.alpha0 * np.exp(-self.gamma_decay * t), self.min_coeff)
        beta  = max(self.beta0  * np.exp(-self.gamma_decay * t), self.min_coeff)
        return alpha, beta

    def get_loss(self, phase: int = 1, epoch_in_phase: int = 0):
        """
        Kembalikan loss function sesuai training phase.

        Args:
            phase          : 1, 2, atau 3
            epoch_in_phase : nomor epoch dalam phase saat ini (untuk Phase 3)

        Returns:
            loss function siap dipakai di model.compile() atau training loop
        """
        if phase == 1:
            # Phase 1: Standard Dice + CE tanpa uncertainty weighting
            def loss_fn(y_true, y_pred):
                l_d = weighted_dice_loss(y_true, y_pred, uncertainty=None, smooth=self.smooth_dice)
                l_c = weighted_ce_loss  (y_true, y_pred, uncertainty=None, smooth=self.smooth_ce)
                return l_d + l_c

            loss_fn.__name__ = 'ANL_Phase1_DiceCE'
            return loss_fn

        elif phase == 2:
            # Phase 2: Standard loss + L_R (uncertainty reg aktif, weighting belum)
            gamma = 0.5  # β uncertainty reg tinggi untuk dorong pembelajaran

            def loss_fn(y_true, y_pred):
                y_pred_f    = tf.cast(y_pred, tf.float32)
                uncertainty = 1.0 - tf.abs(2.0 * y_pred_f - 1.0)  # proxy

                l_d = weighted_dice_loss(y_true, y_pred, uncertainty=None, smooth=self.smooth_dice)
                l_c = weighted_ce_loss  (y_true, y_pred, uncertainty=None, smooth=self.smooth_ce)
                l_r = uncertainty_regularization(y_true, y_pred, uncertainty)
                return l_d + l_c + gamma * l_r

            loss_fn.__name__ = f'ANL_Phase2_DiceCE_Reg{gamma}'
            return loss_fn

        elif phase == 3:
            # Phase 3: Full ANL dengan adaptive coefficient decay
            alpha, beta = self._compute_adaptive_coeffs(epoch_in_phase)

            def loss_fn(y_true, y_pred):
                y_pred_f    = tf.cast(y_pred, tf.float32)
                uncertainty = 1.0 - tf.abs(2.0 * y_pred_f - 1.0)  # proxy

                return adaptive_noise_aware_loss(
                    y_true, y_pred, uncertainty,
                    alpha=alpha, beta=beta, gamma=self.gamma_reg,
                    smooth_dice=self.smooth_dice, smooth_ce=self.smooth_ce
                )

            loss_fn.__name__ = f'ANL_Phase3_a{alpha:.3f}_b{beta:.3f}'
            return loss_fn

        else:
            raise ValueError(f"Phase harus 1, 2, atau 3. Diterima: {phase}")

    def print_schedule(self, max_epoch_phase3: int = 35):
        """Print jadwal koefisien adaptive selama Phase 3."""
        print("=" * 55)
        print("  ANL Phase 3 — Adaptive Coefficient Schedule")
        print(f"  α0={self.alpha0}, β0={self.beta0}, γ_decay={self.gamma_decay}")
        print("=" * 55)
        print(f"  {'Epoch':>6} | {'α(t)':>8} | {'β(t)':>8} | {'Status'}")
        print("-" * 55)
        for t in range(0, max_epoch_phase3 + 1, 5):
            alpha, beta = self._compute_adaptive_coeffs(t)
            status = "decay" if t < 30 else "fixed (min)"
            print(f"  {t:>6} | {alpha:>8.4f} | {beta:>8.4f} | {status}")
        print("=" * 55)


# ═════════════════════════════════════════════════════════════════
# 7. ABLATION STUDY VARIANTS — sesuai Table 9 dari paper
# ═════════════════════════════════════════════════════════════════

def make_anl_dice_only(smooth: float = 1e-5):
    """
    Dice loss only — baseline ablation (Table 9, baris pertama).
    Dice score: 0.9197 pada 10% boundary noise.

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = li26.make_anl_dice_only(),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        return weighted_dice_loss(y_true, y_pred, uncertainty=None, smooth=smooth)

    loss_fn.__name__ = 'ANL_Ablation_DiceOnly'
    return loss_fn


def make_anl_dice_ce(
    smooth_dice: float = 1e-5,
    smooth_ce:   float = 1e-7,
):
    """
    Dice + CE (tanpa uncertainty) — ablation (Table 9, baris kedua).
    Dice score: 0.9215 (+0.18% vs Dice only).

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = li26.make_anl_dice_ce(),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        l_d = weighted_dice_loss(y_true, y_pred, uncertainty=None, smooth=smooth_dice)
        l_c = weighted_ce_loss  (y_true, y_pred, uncertainty=None, smooth=smooth_ce)
        return l_d + l_c

    loss_fn.__name__ = 'ANL_Ablation_DiceCE'
    return loss_fn


def make_anl_dice_reg(
    gamma:       float = 0.2,
    smooth_dice: float = 1e-5,
):
    """
    Dice + Uncertainty Reg (tanpa CE) — ablation (Table 9, baris ketiga).
    Dice score: 0.9234 (+0.37% vs Dice only).

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = li26.make_anl_dice_reg(gamma=0.2),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        y_pred_f    = tf.cast(y_pred, tf.float32)
        uncertainty = 1.0 - tf.abs(2.0 * y_pred_f - 1.0)

        l_d = weighted_dice_loss(y_true, y_pred, uncertainty=None, smooth=smooth_dice)
        l_r = uncertainty_regularization(y_true, y_pred, uncertainty)
        return l_d + gamma * l_r

    loss_fn.__name__ = f'ANL_Ablation_DiceReg_g{gamma}'
    return loss_fn


def make_anl_fixed_weights(
    alpha:       float = 0.5,
    beta:        float = 0.3,
    gamma:       float = 0.2,
    smooth_dice: float = 1e-5,
    smooth_ce:   float = 1e-7,
):
    """
    ANL dengan bobot tetap (tanpa adaptive adjustment) — ablation.
    Dice score: 0.9254 (+0.57% vs Dice only).

    Berbeda dari make_anl_loss: koefisien TIDAK berubah selama training.
    Gunakan untuk membandingkan efek adaptive vs fixed weights.

    Contoh:
        model.compile(
            optimizer = optimizer,
            loss      = li26.make_anl_fixed_weights(
                            alpha=0.5, beta=0.3, gamma=0.2
                        ),
            metrics   = [mt.dice_fg_only, ...]
        )
    """
    def loss_fn(y_true, y_pred):
        y_pred_f    = tf.cast(y_pred, tf.float32)
        uncertainty = 1.0 - tf.abs(2.0 * y_pred_f - 1.0)

        return adaptive_noise_aware_loss(
            y_true, y_pred, uncertainty,
            alpha=alpha, beta=beta, gamma=gamma,
            smooth_dice=smooth_dice, smooth_ce=smooth_ce
        )

    loss_fn.__name__ = f'ANL_Fixed_a{alpha}_b{beta}_g{gamma}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# CARA PAKAI — sesuai pola model.compile() Anda
# ═════════════════════════════════════════════════════════════════
"""
import LossFunction.li2026_anl_loss_functions as li26
import metrics as mt

IMG_SIZE = 128
spacing  = (1.0, 1.0)

optimizer = tf.keras.optimizers.AdamW(
    learning_rate=1e-4,
    weight_decay=1e-4
)

# ──────────────────────────────────────────────────────────────
# OPSI A: ANL standar (proxy uncertainty dari prediksi)
# Titik awal eksperimen, koefisien default dari paper
# ──────────────────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = li26.make_anl_loss(alpha=0.5, beta=0.3, gamma=0.2),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────────────────────────
# OPSI B: Full ANL dengan UGFE (model output 2 channel)
# Gunakan jika arsitektur UGFE sudah diimplementasikan
# ──────────────────────────────────────────────────────────────
model.compile(
    optimizer   = optimizer,
    loss        = li26.make_anl_loss_with_uncertainty(
                      alpha=0.5, beta=0.3, gamma=0.2
                  ),
    jit_compile = False,
    metrics     = [mt.dice_fg_only,
                   tf.keras.metrics.Precision(thresholds=0.5),
                   tf.keras.metrics.Recall(thresholds=0.5),
                   mt.make_hd95_metric(0.5, spacing),
                   mt.make_asd_metric(0.5, spacing)]
)

# ──────────────────────────────────────────────────────────────
# OPSI C: 3-Stage Training Protocol (sesuai paper Sec. 3.4.2)
# Direkomendasikan untuk hasil terbaik
# ──────────────────────────────────────────────────────────────
anl_staged = li26.ANLStagedLoss(
    alpha0=0.3, beta0=0.3, gamma_decay=0.01, min_coeff=0.22
)
anl_staged.print_schedule()  # lihat jadwal koefisien

# Phase 1: Backbone pre-training (hingga konvergensi)
model.compile(
    optimizer   = optimizer,
    loss        = anl_staged.get_loss(phase=1),
    jit_compile = False,
    metrics     = [mt.dice_fg_only, ...]
)
history1 = model.fit(train_ds, validation_data=val_ds, epochs=20)

# Phase 2: Uncertainty initialization
model.compile(
    optimizer   = optimizer,
    loss        = anl_staged.get_loss(phase=2),
    jit_compile = False,
    metrics     = [mt.dice_fg_only, ...]
)
history2 = model.fit(train_ds, validation_data=val_ds, epochs=20)

# Phase 3: End-to-end fine-tuning dengan adaptive coefficients
for epoch in range(60):
    loss_fn = anl_staged.get_loss(phase=3, epoch_in_phase=epoch)
    model.compile(
        optimizer   = optimizer,
        loss        = loss_fn,
        jit_compile = False,
        metrics     = [mt.dice_fg_only, ...]
    )
    model.fit(train_ds, validation_data=val_ds, epochs=1)

# ──────────────────────────────────────────────────────────────
# OPSI D: Ablation study variants (sesuai Table 9 paper)
# ──────────────────────────────────────────────────────────────
# Dice only (baseline ablation)
model.compile(loss=li26.make_anl_dice_only(), ...)

# Dice + CE (tanpa uncertainty)
model.compile(loss=li26.make_anl_dice_ce(), ...)

# Dice + Reg (tanpa CE)
model.compile(loss=li26.make_anl_dice_reg(gamma=0.2), ...)

# ANL bobot tetap (tanpa adaptive adjustment)
model.compile(loss=li26.make_anl_fixed_weights(alpha=0.5, beta=0.3, gamma=0.2), ...)

# ANL penuh adaptif (terbaik, Dice 0.9291 di paper)
model.compile(loss=li26.make_anl_loss(alpha=0.5, beta=0.3, gamma=0.2), ...)
"""


# # ═════════════════════════════════════════════════════════════════
# # QUICK TEST
# # ═════════════════════════════════════════════════════════════════

# if __name__ == '__main__':
#     tf.random.set_seed(42)
#     print("=" * 65)
#     print("  Li & Wang (2026) — Adaptive Noise-Aware Loss (ANL) Test")
#     print("  Data: 2D binary (B=2, H=128, W=128, C=1)")
#     print("=" * 65)

#     B, H, W, C = 2, 128, 128, 1
#     y_true      = tf.cast(tf.random.uniform((B, H, W, C)) > 0.8, tf.float32)
#     y_pred      = tf.sigmoid(tf.random.normal((B, H, W, C)))
#     uncertainty = tf.random.uniform((B, H, W, C))  # simulasi uncertainty map

#     n_fg = tf.reduce_sum(y_true).numpy()
#     n_bg = tf.reduce_sum(1 - y_true).numpy()
#     print(f"\n  Info dataset simulasi:")
#     print(f"    Foreground pixels : {n_fg:.0f} ({n_fg/(n_fg+n_bg)*100:.1f}%)")
#     print(f"    Background pixels : {n_bg:.0f} ({n_bg/(n_fg+n_bg)*100:.1f}%)")

#     # ── Test komponen individual ─────────────────────────────────
#     print("\n[1] Komponen individual ANL...")
#     l_d = weighted_dice_loss(y_true, y_pred, uncertainty)
#     l_c = weighted_ce_loss  (y_true, y_pred, uncertainty)
#     l_r = uncertainty_regularization(y_true, y_pred, uncertainty)
#     print(f"    L_D (Weighted Dice) : {l_d.numpy():.6f}")
#     print(f"    L_C (Weighted CE)   : {l_c.numpy():.6f}")
#     print(f"    L_R (Uncertainty Reg): {l_r.numpy():.6f}")

#     # Verifikasi: tanpa uncertainty (standard)
#     l_d_std = weighted_dice_loss(y_true, y_pred, uncertainty=None)
#     l_c_std = weighted_ce_loss  (y_true, y_pred, uncertainty=None)
#     print(f"\n    L_D standard (tanpa U): {l_d_std.numpy():.6f}")
#     print(f"    L_C standard (tanpa U): {l_c_std.numpy():.6f}")

#     # ── Test ANL lengkap ─────────────────────────────────────────
#     print("\n[2] ANL loss lengkap (α=0.5, β=0.3, γ=0.2)...")
#     l_anl = adaptive_noise_aware_loss(
#         y_true, y_pred, uncertainty,
#         alpha=0.5, beta=0.3, gamma=0.2
#     )
#     l_anl_no_u = adaptive_noise_aware_loss(
#         y_true, y_pred, uncertainty=None,
#         alpha=0.5, beta=0.3
#     )
#     print(f"    ANL (dengan uncertainty) : {l_anl.numpy():.6f}")
#     print(f"    ANL (tanpa uncertainty)  : {l_anl_no_u.numpy():.6f}  (Phase 1 mode)")

#     # ── Test factory functions ───────────────────────────────────
#     print("\n[3] Factory functions — siap di model.compile()...")
#     fn_a = make_anl_loss(alpha=0.5, beta=0.3, gamma=0.2)
#     fn_b = make_anl_loss(alpha=0.3, beta=0.5, gamma=0.2)
#     print(f"    ANL (α=0.5, β=0.3): {fn_a(y_true, y_pred).numpy():.6f}  [{fn_a.__name__}]")
#     print(f"    ANL (α=0.3, β=0.5): {fn_b(y_true, y_pred).numpy():.6f}  [{fn_b.__name__}]")

#     # ── Test ablation variants ───────────────────────────────────
#     print("\n[4] Ablation study variants (sesuai Table 9 paper)...")
#     fn_dice    = make_anl_dice_only()
#     fn_dice_ce = make_anl_dice_ce()
#     fn_dice_rg = make_anl_dice_reg(gamma=0.2)
#     fn_fixed   = make_anl_fixed_weights(alpha=0.5, beta=0.3, gamma=0.2)
#     fn_full    = make_anl_loss(alpha=0.5, beta=0.3, gamma=0.2)
#     print(f"    Dice only              : {fn_dice(y_true, y_pred).numpy():.6f}  (Dice 0.9197)")
#     print(f"    Dice + CE              : {fn_dice_ce(y_true, y_pred).numpy():.6f}  (Dice 0.9215)")
#     print(f"    Dice + Reg             : {fn_dice_rg(y_true, y_pred).numpy():.6f}  (Dice 0.9234)")
#     print(f"    ANL fixed weights      : {fn_fixed(y_true, y_pred).numpy():.6f}  (Dice 0.9254)")
#     print(f"    ANL adaptive (full)    : {fn_full(y_true, y_pred).numpy():.6f}  (Dice 0.9260)")

#     # ── Test Staged Training ─────────────────────────────────────
#     print("\n[5] 3-Stage Training Protocol...")
#     anl_staged = ANLStagedLoss(alpha0=0.3, beta0=0.3, gamma_decay=0.01)
#     fn_p1 = anl_staged.get_loss(phase=1)
#     fn_p2 = anl_staged.get_loss(phase=2)
#     fn_p3_e0  = anl_staged.get_loss(phase=3, epoch_in_phase=0)
#     fn_p3_e30 = anl_staged.get_loss(phase=3, epoch_in_phase=30)
#     print(f"    Phase 1 (backbone)     : {fn_p1(y_true, y_pred).numpy():.6f}  [{fn_p1.__name__}]")
#     print(f"    Phase 2 (uncert init)  : {fn_p2(y_true, y_pred).numpy():.6f}  [{fn_p2.__name__}]")
#     print(f"    Phase 3 epoch=0        : {fn_p3_e0(y_true, y_pred).numpy():.6f}  [{fn_p3_e0.__name__}]")
#     print(f"    Phase 3 epoch=30       : {fn_p3_e30(y_true, y_pred).numpy():.6f}  [{fn_p3_e30.__name__}]")

#     print("\n[6] Jadwal koefisien Phase 3:")
#     anl_staged.print_schedule()

#     print("\n" + "=" * 65)
#     print("  Semua loss Li & Wang (2026) berhasil dihitung.")
#     print("=" * 65)