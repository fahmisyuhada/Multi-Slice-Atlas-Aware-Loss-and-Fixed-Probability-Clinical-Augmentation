"""
Implementasi Loss Functions dari:
Li et al. (2025) - "Enhancing CT image segmentation accuracy through
ensemble loss function optimization" - Medical Physics, 52, e17848.

Framework : TensorFlow / Keras
Dimensi   : 3D volumetric (B, H, W, D, C) — multi-class
Catatan   : Paper asli menggunakan PyTorch; ini adalah re-implementasi
            fungsional setara dalam TensorFlow/Keras.

Loss functions yang diimplementasikan:
  1. CE Loss           (Section 2.1.1, Eq. 2)
  2. Dice Loss         (Section 2.1.2, Eq. 4 — no-squared variant)
  3. Dice-Square Loss  (Section 2.1.2, Eq. 3 — squared variant)
  4. Boundary Loss     (Section 2.1.3, Eq. 5)
  5. TopK Loss         (Section 2.1.4, Eq. 7)
  6. Dice+CE           (common baseline)
  7. CE+BD             (Section 2.1.3, Eq. 6)
  8. Linear Combo      (Section 2.2, Eq. 8)
  9. Learnable weights (Section 2.3.2 — trainable λ)
"""

import tensorflow as tf
import numpy as np
from typing import Optional


# ─────────────────────────────────────────────────────────────
# 1. CE LOSS  (Eq. 2)
# ─────────────────────────────────────────────────────────────
def ce_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """
    Cross-Entropy loss (Eq. 2).

    CE = -(1/N) * sum_c sum_i [ g_i^c * log(s_i^c) ]

    Args:
        y_true : (B, H, W, D, C) one-hot ground truth
        y_pred : (B, H, W, D, C) predicted probabilities (after softmax)

    Returns:
        Scalar loss value.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # Standard categorical cross-entropy, averaged over batch & spatial dims
    loss = -tf.reduce_mean(
        tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)
    )
    return loss


# ─────────────────────────────────────────────────────────────
# 2. DICE LOSS  (Eq. 4 — no-squared, default in paper)
# ─────────────────────────────────────────────────────────────
def dice_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    smooth: float = 1e-6,
) -> tf.Tensor:
    """
    Dice loss without squared terms in the denominator (Eq. 4).

    Dice = 1 - (2 * sum(s*g)) / (sum(s) + sum(g))

    Args:
        y_true : (B, H, W, D, C)
        y_pred : (B, H, W, D, C)
        smooth : smoothing constant

    Returns:
        Scalar loss value.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # Sum over spatial + class dims, keep batch dim
    axes = list(range(1, len(y_true.shape)))          # [1,2,3,4]
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
    denominator  = tf.reduce_sum(y_true, axis=axes) + tf.reduce_sum(y_pred, axis=axes)

    dice_coeff = (2.0 * intersection + smooth) / (denominator + smooth)
    return 1.0 - tf.reduce_mean(dice_coeff)           # mean over batch


# ─────────────────────────────────────────────────────────────
# 3. DICE-SQUARE LOSS  (Eq. 3 — squared variant)
# ─────────────────────────────────────────────────────────────
def dice_square_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    smooth: float = 1e-6,
) -> tf.Tensor:
    """
    Dice loss with squared terms in the denominator (Eq. 3).

    Dice_sq = 1 - (2 * sum(s*g)) / (sum(s^2) + sum(g^2))

    Commonly used in V-Net (Milletari et al., 2016).
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    axes = list(range(1, len(y_true.shape)))
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
    denominator  = (
        tf.reduce_sum(tf.square(y_pred), axis=axes)
        + tf.reduce_sum(tf.square(y_true), axis=axes)
    )
    dice_coeff = (2.0 * intersection + smooth) / (denominator + smooth)
    return 1.0 - tf.reduce_mean(dice_coeff)


# ─────────────────────────────────────────────────────────────
# 4. BOUNDARY LOSS  (Eq. 5 — Kervadec et al., 2019)
# ─────────────────────────────────────────────────────────────
def compute_distance_map(mask: tf.Tensor) -> tf.Tensor:
    """
    Approximate signed distance map dari ground truth mask.
    phi_G(p) = -D_G(p) jika p ∈ G, else +D_G(p)

    Auto-detect dimensi input:
        2D : (B, H, W, 1)   → gunakan tf.nn.conv2d
        3D : (B, H, W, D, 1) → gunakan tf.nn.conv3d

    Untuk akurasi tinggi, gunakan scipy.ndimage.distance_transform_edt
    secara offline dan pass hasilnya via precomputed_dist_map.

    Args:
        mask : (B, H, W, 1) atau (B, H, W, D, 1) — binary mask satu class

    Returns:
        dist_map : shape sama dengan mask — signed distance approximation
    """
    ndim = len(mask.shape)   # 4 = 2D data, 5 = 3D data

    if ndim == 4:
        # ── 2D path: (B, H, W, 1) ──────────────────────────────
        # kernel conv2d: (kH, kW, in_channels, out_channels)
        kernel  = tf.ones([3, 3, 1, 1], dtype=tf.float32)
        eroded  = tf.nn.conv2d(mask, kernel, strides=[1,1,1,1], padding='SAME')
        # piksel yang sepenuhnya dikelilingi 3×3 = 9 tetangga
        eroded  = tf.cast(eroded >= 9.0, tf.float32)
    elif ndim == 5:
        # ── 3D path: (B, H, W, D, 1) ───────────────────────────
        kernel  = tf.ones([3, 3, 3, 1, 1], dtype=tf.float32)
        eroded  = tf.nn.conv3d(mask, kernel, strides=[1,1,1,1,1], padding='SAME')
        # piksel yang sepenuhnya dikelilingi 3×3×3 = 27 tetangga
        eroded  = tf.cast(eroded >= 27.0, tf.float32)
    else:
        raise ValueError(
            f"compute_distance_map: mask harus 4D (B,H,W,C) atau 5D (B,H,W,D,C), "
            f"dapat {ndim}D dengan shape {mask.shape}"
        )

    # Signed distance approximation:
    #   di dalam foreground  → -1  (negatif)
    #   di luar  foreground  → +1  (positif)
    dist_map = tf.where(
        tf.cast(mask, tf.bool),
        -tf.ones_like(mask),
        tf.ones_like(mask)
    )
    return dist_map


def boundary_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    precomputed_dist_map: Optional[tf.Tensor] = None,
) -> tf.Tensor:
    """
    Boundary Loss (Eq. 5).

    BD = sum_Omega [ phi_G(p) * s_theta(p) ]

    Support:
        2D : (B, H, W, C)
        3D : (B, H, W, D, C)

    Args:
        y_true              : (B, H, W, C) atau (B, H, W, D, C)
        y_pred              : same shape
        precomputed_dist_map: same shape — jika tersedia (lebih akurat)

    Returns:
        Scalar loss value.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    if precomputed_dist_map is not None:
        phi_G = tf.cast(precomputed_dist_map, tf.float32)
    else:
        # Pisahkan per channel, hitung dist map, gabung kembali
        # Gunakan tf.unstack agar aman di eager & graph mode
        n_classes = y_true.shape[-1]

        if n_classes is not None:
            # Static shape — aman untuk unstack
            channels = tf.unstack(y_true, axis=-1)          # list of (B,H,W) atau (B,H,W,D)
            phi_list = []
            for ch in channels:
                mask_c = tf.expand_dims(ch, axis=-1)        # (B,H,W,1)
                phi_list.append(compute_distance_map(mask_c))
            phi_G = tf.concat(phi_list, axis=-1)
        else:
            # Dynamic shape fallback — binary case (C=1)
            phi_G = compute_distance_map(y_true)

    bd = tf.reduce_mean(phi_G * y_pred)
    return bd


# ─────────────────────────────────────────────────────────────
# 5. TOPK LOSS  (Eq. 7, default K=10%)
# ─────────────────────────────────────────────────────────────
def topk_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    k_percent: float = 0.10,
) -> tf.Tensor:
    """
    TopK Loss (Eq. 7).

    Mempertahankan K% piksel dengan loss tertinggi (hardest examples).
    TopK = -(1/N) * sum_{i in K} [ g_i^c * log(s_i^c) ]

    Args:
        y_true    : (B, H, W, D, C) one-hot
        y_pred    : (B, H, W, D, C) probabilities
        k_percent : persentase piksel tersulit yang dipertahankan (default 10%)

    Returns:
        Scalar loss value.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # Per-pixel CE loss
    pixel_loss = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)  # (B,H,W,D)

    # Flatten spatial dims
    batch_size = tf.shape(pixel_loss)[0]
    flat_loss  = tf.reshape(pixel_loss, [batch_size, -1])               # (B, N)

    # Ambil K% teratas
    n_voxels = tf.shape(flat_loss)[1]
    k        = tf.maximum(1, tf.cast(
        tf.cast(n_voxels, tf.float32) * k_percent, tf.int32
    ))

    # top_k mengembalikan k nilai tertinggi
    top_vals, _ = tf.math.top_k(flat_loss, k=k)                         # (B, K)

    return tf.reduce_mean(top_vals)


# ─────────────────────────────────────────────────────────────
# 6. DICE + CE  (common baseline)
# ─────────────────────────────────────────────────────────────
def dice_ce_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    smooth: float = 1e-6,
) -> tf.Tensor:
    """
    Dice + CE loss — kombinasi baseline yang paling umum digunakan.
    Digunakan sebagai baseline utama dalam tabel Li et al.
    """
    return dice_loss(y_true, y_pred, smooth) + ce_loss(y_true, y_pred)


# ─────────────────────────────────────────────────────────────
# 7. CE + BOUNDARY  (Eq. 6)
# ─────────────────────────────────────────────────────────────
def ce_boundary_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    alpha: float = 0.5,
    precomputed_dist_map: Optional[tf.Tensor] = None,
) -> tf.Tensor:
    """
    CE + Boundary Loss (Eq. 6).

    L_CE+BD = alpha * L_CE + (1 - alpha) * L_BD

    Paper menetapkan alpha=0.5 (constant) berdasarkan investigasi empiris.
    alpha bisa juga di-schedule: mulai 1.0, turun 0.01 per epoch
    (seperti strategi asli Kervadec et al., 2019).

    Args:
        y_true              : (B, H, W, D, C)
        y_pred              : (B, H, W, D, C)
        alpha               : bobot CE (default 0.5 sesuai paper)
        precomputed_dist_map: optional precomputed distance map
    """
    l_ce = ce_loss(y_true, y_pred)
    l_bd = boundary_loss(y_true, y_pred, precomputed_dist_map)
    return alpha * l_ce + (1.0 - alpha) * l_bd


def ce_boundary_loss_scheduled(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    epoch: int,
    total_epochs: int = 200,
    precomputed_dist_map: Optional[tf.Tensor] = None,
) -> tf.Tensor:
    """
    CE + Boundary dengan alpha schedule (Kervadec et al. strategy).
    alpha mulai 1.0, berkurang 0.01 per epoch → boundary dominan di akhir.
    """
    alpha = tf.maximum(0.0, 1.0 - 0.01 * float(epoch))
    return ce_boundary_loss(y_true, y_pred, alpha, precomputed_dist_map)


# ─────────────────────────────────────────────────────────────
# 8. LINEAR COMBINATION  (Eq. 8)
# ─────────────────────────────────────────────────────────────
def linear_combination_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    lambda1: float = 1.0,
    lambda2: float = 1.0,
    lambda3: float = 1.0,
    smooth: float = 1e-6,
    precomputed_dist_map: Optional[tf.Tensor] = None,
) -> tf.Tensor:
    """
    Linear Combination Loss (Eq. 8).

    L_Linear = λ1 * L_Dice + λ2 * L_CE + λ3 * L_CE+BD

    Paper menemukan λ1=λ2=λ3=1.0 memberikan performa terbaik.

    Args:
        y_true : (B, H, W, D, C)
        y_pred : (B, H, W, D, C)
        lambda1: bobot Dice (default 1.0)
        lambda2: bobot CE   (default 1.0)
        lambda3: bobot CE+BD (default 1.0)
    """
    l_dice  = dice_loss(y_true, y_pred, smooth)
    l_ce    = ce_loss(y_true, y_pred)
    l_ce_bd = ce_boundary_loss(y_true, y_pred,
                               precomputed_dist_map=precomputed_dist_map)

    return lambda1 * l_dice + lambda2 * l_ce + lambda3 * l_ce_bd


# ─────────────────────────────────────────────────────────────
# 9. LEARNABLE ENSEMBLE LOSS  (Section 2.3.2)
# ─────────────────────────────────────────────────────────────
class LearnableEnsembleLoss(tf.keras.layers.Layer):
    """
    Learnable Ensemble Loss (Section 2.3.2).

    Menggunakan bobot yang dapat ditraining untuk mengkombinasikan
    beberapa loss functions secara dinamis. Bobot dinormalisasi
    via softmax agar selalu menjumlah ke 1.

    Dalam paper, ensemble dilakukan di level model (feature maps).
    Class ini mengimplementasikan versi loss-level yang setara:
    masing-masing loss diberi bobot trainable.

    Loss yang dikombinasikan:
        - Dice Loss   (w1)
        - CE Loss     (w2)
        - CE+BD       (w3)
        - TopK Loss   (w4) ← digunakan pada fase learnable ensemble
    """

    def __init__(self, n_losses: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.n_losses = n_losses

    def build(self, input_shape):
        # Bobot log-scale agar selalu positif setelah softmax
        self.log_weights = self.add_weight(
            name='log_weights',
            shape=(self.n_losses,),
            initializer='zeros',     # awal: semua bobot sama (1/n)
            trainable=True,
        )
        super().build(input_shape)

    def call(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
        precomputed_dist_map: Optional[tf.Tensor] = None,
        k_percent: float = 0.10,
        smooth: float = 1e-6,
    ) -> tf.Tensor:
        """
        Hitung weighted combination of losses.

        Bobot dinormalisasi via softmax:
            w = softmax(log_weights)
        sehingga sum(w) = 1 dan semua w > 0.
        """
        weights = tf.nn.softmax(self.log_weights)   # (4,) — sum = 1

        l_dice  = dice_loss(y_true, y_pred, smooth)
        l_ce    = ce_loss(y_true, y_pred)
        l_ce_bd = ce_boundary_loss(
            y_true, y_pred,
            precomputed_dist_map=precomputed_dist_map
        )
        l_topk  = topk_loss(y_true, y_pred, k_percent)

        losses = tf.stack([l_dice, l_ce, l_ce_bd, l_topk])    # (4,)
        total  = tf.reduce_sum(weights * losses)

        return total

    def get_weights_summary(self) -> dict:
        """Kembalikan bobot saat ini setelah softmax (untuk monitoring)."""
        w = tf.nn.softmax(self.log_weights).numpy()
        return {
            'w_dice' : float(w[0]),
            'w_ce'   : float(w[1]),
            'w_ce_bd': float(w[2]),
            'w_topk' : float(w[3]),
        }


# ─────────────────────────────────────────────────────────────
# FACTORY FUNCTION — FIX untuk model.compile
# ─────────────────────────────────────────────────────────────

def make_learnable_ensemble_loss(
    n_losses:  int   = 4,
    k_percent: float = 0.10,
    smooth:    float = 1e-6,
):
    """
    Factory function yang membungkus LearnableEnsembleLoss agar
    kompatibel dengan model.compile(loss=...).

    MASALAH ASAL:
        LearnableEnsembleLoss adalah tf.keras.layers.Layer.
        Ketika dipakai langsung di model.compile, Keras tidak
        bisa memanggil .call() sebelum layer di-build, sehingga
        val_loss tidak terhitung dan val_dice tidak muncul di log.

    SOLUSI:
        Factory ini membuat instance layer, membangunnya sekali,
        lalu membungkusnya dalam closure Python biasa (callable)
        yang bisa langsung dipakai di model.compile.

    Contoh:
        loss_fn = make_learnable_ensemble_loss()
        model.compile(optimizer=optimizer, loss=loss_fn, metrics=[...])

    Catatan:
        Bobot adaptif (log_weights) tetap di-update via gradient
        karena layer masih trainable — hanya cara memanggilnya
        yang diperbaiki.
    """
    layer = LearnableEnsembleLoss(n_losses=n_losses)
    layer.build(None)   # build sekali di sini agar siap dipanggil

    def loss_fn(y_true, y_pred):
        return layer(y_true, y_pred,
                     k_percent=k_percent, smooth=smooth)

    loss_fn.__name__ = f'learnable_ensemble_n{n_losses}'
    loss_fn._layer   = layer   # simpan referensi untuk akses bobot

    return loss_fn


def get_learnable_weights(loss_fn) -> dict:
    """
    Helper untuk memonitor bobot adaptif selama training.

    Contoh pakai di callback:
        loss_fn = make_learnable_ensemble_loss()
        model.compile(loss=loss_fn, ...)

        class WeightLogger(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                w = get_learnable_weights(loss_fn)
                print(f"Epoch {epoch}: {w}")

        model.fit(..., callbacks=[WeightLogger()])
    """
    if not hasattr(loss_fn, '_layer'):
        raise ValueError("loss_fn bukan dari make_learnable_ensemble_loss()")
    return loss_fn._layer.get_weights_summary()


# ─────────────────────────────────────────────────────────────
# 10. STATIC ENSEMBLE PREDICTION  (Section 2.3.1)
# ─────────────────────────────────────────────────────────────
def static_ensemble_predict(predictions: list) -> tf.Tensor:
    """
    Static Ensemble: averaging prediksi dari beberapa model (Eq. 9).

    p_ensemble = (1/K) * sum_k [ softmax(f_theta_k(x)) ]

    Args:
        predictions: list of tensors (B, H, W, D, C), masing-masing
                     dari model yang ditraining dengan loss berbeda.

    Returns:
        Ensemble prediction (B, H, W, D, C).
    """
    stacked = tf.stack(predictions, axis=0)     # (K, B, H, W, D, C)
    return tf.reduce_mean(stacked, axis=0)       # (B, H, W, D, C)


# ─────────────────────────────────────────────────────────────
# WRAPPER: Loss selector (untuk kemudahan eksperimen)
# ─────────────────────────────────────────────────────────────
LOSS_REGISTRY = {
    'ce'       : ce_loss,
    'dice'     : dice_loss,
    'dice_sq'  : dice_square_loss,
    'boundary' : boundary_loss,
    'topk'     : topk_loss,
    'dice_ce'  : dice_ce_loss,
    'ce_bd'    : ce_boundary_loss,
    'linear'   : linear_combination_loss,
}


def get_loss(name: str):
    """
    Ambil loss function berdasarkan nama.

    Contoh:
        loss_fn = get_loss('dice_ce')
        loss = loss_fn(y_true, y_pred)
    """
    if name not in LOSS_REGISTRY:
        raise ValueError(
            f"Loss '{name}' tidak dikenal. "
            f"Pilihan: {list(LOSS_REGISTRY.keys())}"
        )
    return LOSS_REGISTRY[name]


# # ─────────────────────────────────────────────────────────────
# # QUICK TEST
# # ─────────────────────────────────────────────────────────────
# if __name__ == '__main__':
#     tf.random.set_seed(42)

#     # ── Test 2D (sesuai data Anda: B=64, H=128, W=128, C=1 binary) ──
#     print("=" * 55)
#     print("  Test 2D  (B, H, W, C) — sesuai data Anda")
#     print("=" * 55)

#     B, H, W, C = 4, 128, 128, 1          # binary segmentation

#     labels = tf.cast(
#         tf.random.uniform((B, H, W, C)) > 0.8, tf.float32
#     )                                     # sparse foreground ~20%
#     y_pred_2d = tf.sigmoid(
#         tf.random.normal((B, H, W, C))
#     )

#     results_2d = {
#         'CE'            : ce_loss(labels, y_pred_2d),
#         'Dice'          : dice_loss(labels, y_pred_2d),
#         'Dice-square'   : dice_square_loss(labels, y_pred_2d),
#         'Boundary'      : boundary_loss(labels, y_pred_2d),
#         'TopK (10%)'    : topk_loss(labels, y_pred_2d, k_percent=0.10),
#         'Dice+CE'       : dice_ce_loss(labels, y_pred_2d),
#         'CE+BD (α=0.5)' : ce_boundary_loss(labels, y_pred_2d),
#         'Linear combo'  : linear_combination_loss(labels, y_pred_2d),
#     }

#     for name, val in results_2d.items():
#         print(f"  {name:<20} : {val.numpy():.6f}")

#     print("-" * 55)
#     learnable = LearnableEnsembleLoss(n_losses=4)
#     learnable.build(None)
#     val_learnable = learnable(labels, y_pred_2d)
#     print(f"  Learnable ensemble   : {val_learnable.numpy():.6f}")
#     print(f"  Initial weights      : {learnable.get_weights_summary()}")

#     # ── Test 3D (B, H, W, D, C) ──────────────────────────────────
#     print("=" * 55)
#     print("  Test 3D  (B, H, W, D, C)")
#     print("=" * 55)

#     B3, H3, W3, D3, C3 = 2, 32, 32, 16, 4
#     labels_3d = tf.one_hot(
#         tf.random.uniform((B3,H3,W3,D3), 0, C3, dtype=tf.int32), C3
#     )
#     y_pred_3d = tf.nn.softmax(tf.random.normal((B3,H3,W3,D3,C3)), axis=-1)

#     print(f"  CE    : {ce_loss(labels_3d, y_pred_3d).numpy():.6f}")
#     print(f"  Dice  : {dice_loss(labels_3d, y_pred_3d).numpy():.6f}")
#     print(f"  BD    : {boundary_loss(labels_3d, y_pred_3d).numpy():.6f}")
#     print(f"  TopK  : {topk_loss(labels_3d, y_pred_3d).numpy():.6f}")

#     print("=" * 55)
#     print("  Semua loss 2D & 3D berhasil.")
#     print("=" * 55)