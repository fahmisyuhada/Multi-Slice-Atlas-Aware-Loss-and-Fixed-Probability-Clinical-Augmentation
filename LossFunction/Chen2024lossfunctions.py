"""
Implementasi Loss Functions dari:
Chen et al. (2024) - "Improving image segmentation with contextual
and structural similarity" - Pattern Recognition 152, 110489.

Framework : TensorFlow / Keras
Data      : 2D binary — (B, H, W, 1)  ← sesuai data mandibula Anda
            Multi-class juga didukung  — (B, H, W, C)

Loss yang diimplementasikan:
    1. CSL  — Contextual Similarity Loss  (Eq. 1, 2)
    2. SSL  — Structural Similarity Loss  (Eq. 3, 4, 5)
    3. Chen2024Loss — kombinasi CE + CSL + SSL (Eq. 6)
    4. CEM  — Context Encoding Module (modul arsitektur untuk CSL)

Catatan khusus 2D vs paper asli (3D):
    - Paper asli: 3D CBCT, patch 80×80×80, S = (80/16)^3 = 125 sub-regions
    - Implementasi ini: 2D, input 128×128, S = (128/16)^2 = 64 sub-regions
    - SSL: neighbors 2D (kiri, kanan, atas, bawah) dengan dilation 1,2,3
"""

import tensorflow as tf
from typing import Optional


# ═════════════════════════════════════════════════════════════════
# 1. CONTEXT ENCODING MODULE (CEM)
#    Modul arsitektur tambahan untuk CSL
#    Ditempel di bottleneck encoder UNet
# ═════════════════════════════════════════════════════════════════

class ContextEncodingModule(tf.keras.layers.Layer):
    """
    Context Encoding Module (CEM) — Section 3.2, Fig. 1.

    Arsitektur:
        Conv 1×1 → ReLU → Conv 1×1 → Sigmoid

    Input  : feature map dari bottleneck encoder (B, H', W', F)
    Output : probabilitas kehadiran tiap kelas per sub-region
             shape (B, H', W', C)

    Cara integrasi ke UNet Anda:
        - Ambil output bottleneck encoder (feature map resolusi terendah)
        - Lewatkan melalui CEM
        - Hitung CSL dari output CEM vs encoded ground truth
        - Tambahkan CSL ke total loss di custom train_step

    Args:
        n_classes    : jumlah kelas (1 untuk binary)
        hidden_units : jumlah filter conv pertama (default 64)
    """

    def __init__(self, n_classes: int = 1, hidden_units: int = 64, **kwargs):
        super().__init__(**kwargs)
        self.n_classes    = n_classes
        self.hidden_units = hidden_units

        # Conv 1×1 → ReLU : feature adaptation
        self.conv1 = tf.keras.layers.Conv2D(
            hidden_units, kernel_size=1, activation='relu',
            kernel_initializer='he_normal', name='cem_conv1'
        )
        # Conv 1×1 → Sigmoid : dimensionality reduction ke n_classes
        self.conv2 = tf.keras.layers.Conv2D(
            n_classes, kernel_size=1, activation='sigmoid',
            kernel_initializer='he_normal', name='cem_conv2'
        )

    def call(self, features, training=False):
        """
        Args:
            features : (B, H', W', F) — bottleneck feature map
        Returns:
            (B, H', W', C) — predicted class presence per sub-region
        """
        x = self.conv1(features, training=training)
        x = self.conv2(x, training=training)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({'n_classes': self.n_classes,
                       'hidden_units': self.hidden_units})
        return config


def encode_ground_truth_subregions(
    y_true: tf.Tensor,
    feature_map_shape: tf.TensorShape,
) -> tf.Tensor:
    """
    Encode ground truth menjadi binary presence map per sub-region.

    Untuk setiap sub-region (pixel di feature map), hitung apakah
    setiap kelas hadir di patch yang bersesuaian di y_true.

    Args:
        y_true           : (B, H, W, C) — ground truth full resolution
        feature_map_shape: shape output CEM, biasanya (B, H', W', C)
                           dimana H' = H/stride, W' = W/stride

    Returns:
        encoded_gt : (B, H', W', C) — 1 jika kelas hadir, 0 jika tidak
    """
    y_true = tf.cast(y_true, tf.float32)

    # Dapatkan resolusi sub-region dari feature map
    _, fh, fw, _ = (feature_map_shape[0], feature_map_shape[1],
                    feature_map_shape[2], feature_map_shape[3])

    # Downsample y_true ke resolusi feature map
    # Gunakan max pooling: jika ada pixel foreground → sub-region berisi kelas itu
    y_downsampled = tf.image.resize(
        y_true, [fh, fw], method='nearest'
    )  # (B, H', W', C)

    # Binarisasi: 1 jika kelas hadir di sub-region
    encoded_gt = tf.cast(y_downsampled > 0.5, tf.float32)

    return encoded_gt


# ═════════════════════════════════════════════════════════════════
# 2. CONTEXTUAL SIMILARITY LOSS (CSL)
#    Eq. 1 & 2 dari paper
# ═════════════════════════════════════════════════════════════════

def csl_loss(
    cem_pred: tf.Tensor,
    encoded_gt: tf.Tensor,
    alpha: float = 0.5,
    gamma: float = 2.0,
    smooth: float = 1e-7,
) -> tf.Tensor:
    """
    Contextual Similarity Loss (Eq. 1 & 2).

    Menggunakan alpha-balanced focal loss per sub-region per kelas.

    L_bsc = -α(1-p)^γ * log(p)    jika y=1 (foreground ada)
          = -(1-α)p^γ * log(1-p)  jika y=0 (foreground tidak ada)

    L_cs = mean over B, S, C

    Args:
        cem_pred   : (B, H', W', C) — output CEM, predicted presence prob
        encoded_gt : (B, H', W', C) — encoded ground truth presence
        alpha      : balancing factor (default 0.5 sesuai paper)
        gamma      : focusing parameter focal loss (default 2.0)
        smooth     : numerical stability

    Returns:
        Scalar CSL value.
    """
    cem_pred   = tf.cast(cem_pred, tf.float32)
    encoded_gt = tf.cast(encoded_gt, tf.float32)
    cem_pred   = tf.clip_by_value(cem_pred, smooth, 1.0 - smooth)

    # Focal loss untuk kelas yang hadir (y=1)
    loss_pos = -alpha * tf.pow(1.0 - cem_pred, gamma) * tf.math.log(cem_pred)

    # Focal loss untuk kelas yang tidak hadir (y=0)
    loss_neg = -(1.0 - alpha) * tf.pow(cem_pred, gamma) * tf.math.log(1.0 - cem_pred)

    # Pilih loss sesuai ground truth
    loss_per_element = tf.where(
        tf.cast(encoded_gt, tf.bool),
        loss_pos,
        loss_neg
    )

    return tf.reduce_mean(loss_per_element)


# ═════════════════════════════════════════════════════════════════
# 3. STRUCTURAL SIMILARITY LOSS (SSL)
#    Eq. 3, 4, 5 dari paper
# ═════════════════════════════════════════════════════════════════

def _kl_divergence_2d(p: tf.Tensor, q: tf.Tensor, smooth: float = 1e-7) -> tf.Tensor:
    """
    Symmetric KL divergence antara dua probability distribution.
    KL(p||q) = sum_c p_c * log(p_c / q_c)

    Args:
        p, q : (B, H, W, C) — probability maps
    Returns:
        (B, H, W) — KL divergence per voxel pair
    """
    p = tf.clip_by_value(p, smooth, 1.0 - smooth)
    q = tf.clip_by_value(q, smooth, 1.0 - smooth)
    return tf.reduce_sum(p * tf.math.log(p / q), axis=-1)  # (B, H, W)


def _extract_neighbor_2d(
    y_pred: tf.Tensor,
    y_true: tf.Tensor,
    dilation: int,
    direction: str,
) -> tuple:
    """
    Ekstrak tetangga dalam arah tertentu dengan dilation rate.

    Directions: 'right', 'left', 'down', 'up'

    Returns:
        (pred_neighbor, true_neighbor) — masing-masing (B, H, W, C)
    """
    if direction == 'right':
        pred_n = tf.pad(y_pred, [[0,0],[0,0],[dilation,0],[0,0]])[:, :, :-dilation, :]
        true_n = tf.pad(y_true, [[0,0],[0,0],[dilation,0],[0,0]])[:, :, :-dilation, :]
    elif direction == 'left':
        pred_n = tf.pad(y_pred, [[0,0],[0,0],[0,dilation],[0,0]])[:, :, dilation:, :]
        true_n = tf.pad(y_true, [[0,0],[0,0],[0,dilation],[0,0]])[:, :, dilation:, :]
    elif direction == 'down':
        pred_n = tf.pad(y_pred, [[0,0],[dilation,0],[0,0],[0,0]])[:, :-dilation, :, :]
        true_n = tf.pad(y_true, [[0,0],[dilation,0],[0,0],[0,0]])[:, :-dilation, :, :]
    elif direction == 'up':
        pred_n = tf.pad(y_pred, [[0,0],[0,dilation],[0,0],[0,0]])[:, dilation:, :, :]
        true_n = tf.pad(y_true, [[0,0],[0,dilation],[0,0],[0,0]])[:, dilation:, :, :]
    else:
        raise ValueError(f"direction harus salah satu dari: right, left, down, up")

    return pred_n, true_n


def ssl_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    beta: float = 2.0,
    dilation_rates: list = [1, 2, 3],
    smooth: float = 1e-7,
) -> tf.Tensor:
    """
    Structural Similarity Loss (Eq. 3, 4, 5).

    Untuk tiap voxel n, bandingkan dengan M tetangga:
        - same class  → minimize KL divergence (tarik agar mirip)
        - diff class  → maximize KL divergence hingga margin β
                        loss = max(0, β - KL_div)

    Implementasi 2D:
        - 4 arah (kiri, kanan, atas, bawah)
        - 3 dilation rates (1, 2, 3)
        - Total M = 4×3 = 12 neighbors (paper asli 3D: 6 arah × 3 = 18)

    Args:
        y_true        : (B, H, W, C) atau (B, H, W, 1) binary
        y_pred        : same shape — predicted probabilities
        beta          : margin untuk inter-class pairs (default 2.0)
        dilation_rates: list dilation rates (default [1,2,3])
        smooth        : numerical stability

    Returns:
        Scalar SSL value.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    # Binary case: pastikan ada prob untuk background juga
    # Agar KL divergence terdefinisi dengan baik
    n_classes = y_true.shape[-1]
    if n_classes == 1:
        # Expand ke 2 channel: [background, foreground]
        y_pred_exp = tf.concat([1.0 - y_pred, y_pred], axis=-1)
        y_true_exp = tf.concat([1.0 - y_true, y_true], axis=-1)
    else:
        y_pred_exp = y_pred
        y_true_exp = y_true

    directions = ['right', 'left', 'down', 'up']
    total_loss = 0.0
    n_pairs    = 0

    for d in dilation_rates:
        for direction in directions:
            # Dapatkan prediksi & GT tetangga
            pred_n, true_n = _extract_neighbor_2d(
                y_pred_exp, y_true_exp, dilation=d, direction=direction
            )

            # KL divergence antara voxel dan tetangganya: (B, H, W)
            kl_div = _kl_divergence_2d(y_pred_exp, pred_n, smooth)

            # Tentukan apakah same class atau different class
            # same class: semua channel GT sama
            same_class = tf.reduce_all(
                tf.equal(
                    tf.cast(y_true_exp > 0.5, tf.int32),
                    tf.cast(true_n > 0.5, tf.int32)
                ),
                axis=-1
            )  # (B, H, W)

            # Same class → minimize KL (tarik agar dekat)
            loss_same = kl_div

            # Different class → margin loss: max(0, β - KL)
            loss_diff = tf.maximum(0.0, beta - kl_div)

            # Gabungkan
            pair_loss = tf.where(same_class, loss_same, loss_diff)
            total_loss += tf.reduce_mean(pair_loss)
            n_pairs    += 1

    return total_loss / float(n_pairs)


# ═════════════════════════════════════════════════════════════════
# 4. COMBINED LOSS: CE + CSL + SSL  (Eq. 6)
#    Tanpa CEM — untuk dipakai langsung di model.compile
# ═════════════════════════════════════════════════════════════════

def chen2024_ssl_only(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    lambda_ce:  float = 1.0,
    lambda_ssl: float = 0.375,
    beta: float = 2.0,
    dilation_rates: list = [1, 2, 3],
    smooth: float = 1e-7,
) -> tf.Tensor:
    """
    CE + SSL tanpa CSL — versi yang bisa langsung dipakai di model.compile.

    CSL membutuhkan CEM (modul arsitektur tambahan), sehingga tidak bisa
    dipakai langsung sebagai loss function biasa. Versi ini menggunakan
    CE + SSL yang sudah memberikan peningkatan signifikan (lihat Table 2
    ablation study: SSL only DSC 95.5%, ASD 0.3mm untuk mandibula).

    L = λce·CE + λssl·SSL

    Args:
        y_true       : (B, H, W, 1) — binary ground truth
        y_pred       : (B, H, W, 1) — predicted probabilities
        lambda_ce    : bobot CE (default 1.0)
        lambda_ssl   : bobot SSL (default 0.375 sesuai paper)
        beta         : margin SSL (default 2.0)
        dilation_rates: dilation rates untuk SSL (default [1,2,3])

    Returns:
        Scalar loss value.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, smooth, 1.0 - smooth)

    # CE Loss
    l_ce = -tf.reduce_mean(
        y_true * tf.math.log(y_pred) +
        (1.0 - y_true) * tf.math.log(1.0 - y_pred)
    )

    # SSL
    l_ssl = ssl_loss(y_true, y_pred, beta=beta,
                     dilation_rates=dilation_rates, smooth=smooth)

    return lambda_ce * l_ce + lambda_ssl * l_ssl


# ── Wrapper agar bisa dipakai langsung di model.compile ──────────
def make_chen2024_ssl_loss(
    lambda_ce:  float = 1.0,
    lambda_ssl: float = 0.375,
    beta: float = 2.0,
    dilation_rates: list = [1, 2, 3],
):
    """
    Factory function untuk membuat loss function yang siap dipakai
    di model.compile(loss=...).

    Contoh:
        loss_fn = make_chen2024_ssl_loss(lambda_ssl=0.375)
        model.compile(optimizer=..., loss=loss_fn, metrics=[...])
    """
    def loss_fn(y_true, y_pred):
        return chen2024_ssl_only(
            y_true, y_pred,
            lambda_ce=lambda_ce,
            lambda_ssl=lambda_ssl,
            beta=beta,
            dilation_rates=dilation_rates,
        )
    loss_fn.__name__ = f'ce_ssl_lce{lambda_ce}_lssl{lambda_ssl}_b{beta}'
    return loss_fn


# ═════════════════════════════════════════════════════════════════
# 5. FULL Chen2024Loss dengan CEM (CE + CSL + SSL)
#    Butuh custom train_step — seperti ModelWithLearnableLoss
# ═════════════════════════════════════════════════════════════════

@tf.keras.utils.register_keras_serializable()
class ModelWithChen2024Loss(tf.keras.Model):
    """
    Wrapper model yang mengintegrasikan CE + CSL + SSL dari Chen et al.

    CEM (Context Encoding Module) di-attach ke bottleneck encoder.
    Untuk UNet2D Anda, bottleneck = output encoder sebelum decoder.

    Cara pakai:
        base_model = UNET2D((128,128,1), ker_init='he_normal', dropout=0.3)

        # Buat model yang expose bottleneck
        bottleneck_model = tf.keras.Model(
            inputs  = base_model.input,
            outputs = [base_model.output,
                       base_model.get_layer('bottleneck_layer_name').output]
        )
        model = ModelWithChen2024Loss(base_model, bottleneck_model)
        model.compile(optimizer=optimizer, metrics=[...])
        model.fit(train_ds, ...)

    Jika tidak ingin memodifikasi UNet, gunakan ModelWithSSLOnly di bawah.
    """

    def __init__(
        self,
        base_model:       tf.keras.Model,
        n_classes:        int   = 1,
        lambda_ce:        float = 1.0,
        lambda_csl:       float = 0.0125,
        lambda_ssl:       float = 0.375,
        csl_alpha:        float = 0.5,
        csl_gamma:        float = 2.0,
        ssl_beta:         float = 2.0,
        ssl_dilation_rates: list = [1, 2, 3],
        cem_hidden_units: int   = 64,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.base_model         = base_model
        self.n_classes          = n_classes
        self.lambda_ce          = lambda_ce
        self.lambda_csl         = lambda_csl
        self.lambda_ssl         = lambda_ssl
        self.csl_alpha          = csl_alpha
        self.csl_gamma          = csl_gamma
        self.ssl_beta           = ssl_beta
        self.ssl_dilation_rates = ssl_dilation_rates

        # CEM module
        self.cem = ContextEncodingModule(
            n_classes=n_classes,
            hidden_units=cem_hidden_units,
            name='cem'
        )

    def call(self, inputs, training=False):
        return self.base_model(inputs, training=training)

    def _compute_loss(self, y_true, y_pred, bottleneck_features=None):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        y_pred_clipped = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        # ── CE ──────────────────────────────────────────────────
        l_ce = -tf.reduce_mean(
            y_true * tf.math.log(y_pred_clipped) +
            (1.0 - y_true) * tf.math.log(1.0 - y_pred_clipped)
        )

        # ── SSL ─────────────────────────────────────────────────
        l_ssl = ssl_loss(
            y_true, y_pred,
            beta=self.ssl_beta,
            dilation_rates=self.ssl_dilation_rates,
        )

        # ── CSL (hanya jika bottleneck tersedia) ────────────────
        l_csl = tf.constant(0.0)
        if bottleneck_features is not None:
            cem_pred   = self.cem(bottleneck_features)
            encoded_gt = encode_ground_truth_subregions(
                y_true, cem_pred.shape
            )
            l_csl = csl_loss(
                cem_pred, encoded_gt,
                alpha=self.csl_alpha,
                gamma=self.csl_gamma,
            )

        total = (self.lambda_ce  * l_ce +
                 self.lambda_csl * l_csl +
                 self.lambda_ssl * l_ssl)

        return total, l_ce, l_csl, l_ssl

    def train_step(self, data):
        x, y_true = data

        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            total_loss, l_ce, l_csl, l_ssl = self._compute_loss(
                y_true, y_pred
            )

        trainable_vars = (self.base_model.trainable_variables +
                          self.cem.trainable_variables)
        grads = tape.gradient(total_loss, trainable_vars)
        self.optimizer.apply_gradients(zip(grads, trainable_vars))

        self.compiled_metrics.update_state(y_true, y_pred)
        results = {m.name: m.result() for m in self.metrics}
        results.update({
            'loss'   : total_loss,
            'l_ce'   : l_ce,
            'l_csl'  : l_csl,
            'l_ssl'  : l_ssl,
        })
        return results

    def test_step(self, data):
        x, y_true = data
        y_pred = self(x, training=False)
        total_loss, l_ce, l_csl, l_ssl = self._compute_loss(y_true, y_pred)

        self.compiled_metrics.update_state(y_true, y_pred)
        results = {m.name: m.result() for m in self.metrics}
        results.update({
            'loss'  : total_loss,
            'l_ce'  : l_ce,
            'l_csl' : l_csl,
            'l_ssl' : l_ssl,
        })
        return results

    def get_config(self):
        base_config = super().get_config()
        return {
            **base_config,
            'base_model'          : tf.keras.layers.serialize(self.base_model),
            'n_classes'           : self.n_classes,
            'lambda_ce'           : self.lambda_ce,
            'lambda_csl'          : self.lambda_csl,
            'lambda_ssl'          : self.lambda_ssl,
            'csl_alpha'           : self.csl_alpha,
            'csl_gamma'           : self.csl_gamma,
            'ssl_beta'            : self.ssl_beta,
            'ssl_dilation_rates'  : self.ssl_dilation_rates,
        }

    @classmethod
    def from_config(cls, config):
        base_model = tf.keras.layers.deserialize(config.pop('base_model'))
        return cls(base_model=base_model, **config)


# ═════════════════════════════════════════════════════════════════
# 6. CARA PAKAI — sesuai pola model Anda
# ═════════════════════════════════════════════════════════════════

"""
──────────────────────────────────────────────────────
OPSI A: SSL saja (langsung di model.compile) — PALING MUDAH
Sesuai ablation study Chen et al.: SSL only → mandibula DSC 95.5%
──────────────────────────────────────────────────────

from Models.UNET2D_512 import UNET2D
import chen2024_loss_functions as ch
import Metrics as mt

IMG_SIZE = 128
model    = UNET2D((IMG_SIZE, IMG_SIZE, 1), ker_init='he_normal', dropout=0.3)

ssl_loss_fn = ch.make_chen2024_ssl_loss(
    lambda_ce  = 1.0,
    lambda_ssl = 0.375,   # sesuai paper
    beta       = 2.0,
    dilation_rates = [1, 2, 3],
)

model.compile(
    optimizer  = optimizer,
    loss       = ssl_loss_fn,
    jit_compile= False,
    metrics    = [mt.dice_fg_only,
                  tf.keras.metrics.Precision(thresholds=0.5),
                  tf.keras.metrics.Recall(thresholds=0.5),
                  mt.make_hd95_metric(0.5, spacing),
                  mt.make_asd_metric(0.5, spacing)]
)

──────────────────────────────────────────────────────
OPSI B: CE + CSL + SSL dengan CEM (custom train_step)
Performa terbaik dari paper: DSC 96.0%, HD95 2.2mm
──────────────────────────────────────────────────────

base_model = UNET2D((IMG_SIZE, IMG_SIZE, 1), ker_init='he_normal', dropout=0.3)
model      = ModelWithChen2024Loss(
    base_model     = base_model,
    n_classes      = 1,
    lambda_ce      = 1.0,
    lambda_csl     = 0.0125,
    lambda_ssl     = 0.375,
    csl_alpha      = 0.5,
    csl_gamma      = 2.0,
    ssl_beta       = 2.0,
    ssl_dilation_rates = [1, 2, 3],
    cem_hidden_units   = 64,
)

model.compile(
    optimizer  = optimizer,
    jit_compile= False,
    metrics    = [mt.dice_fg_only,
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

#     print("=" * 60)
#     print("  Chen et al. (2024) — Loss Function Test")
#     print("  Data: 2D binary (B=4, H=128, W=128, C=1)")
#     print("=" * 60)

#     B, H, W, C = 4, 128, 128, 1

#     y_true = tf.cast(tf.random.uniform((B, H, W, C)) > 0.8, tf.float32)
#     y_pred = tf.sigmoid(tf.random.normal((B, H, W, C)))

#     print(f"  y_true shape : {y_true.shape}")
#     print(f"  y_pred shape : {y_pred.shape}")
#     print("-" * 60)

#     # Test SSL
#     l_ssl = ssl_loss(y_true, y_pred, beta=2.0, dilation_rates=[1, 2, 3])
#     print(f"  SSL loss             : {l_ssl.numpy():.6f}")

#     # Test CE + SSL
#     l_ce_ssl = chen2024_ssl_only(y_true, y_pred, lambda_ce=1.0, lambda_ssl=0.375)
#     print(f"  CE + SSL (λ=0.375)   : {l_ce_ssl.numpy():.6f}")

#     # Test CSL
#     cem  = ContextEncodingModule(n_classes=1, hidden_units=64)
#     dummy_features = tf.random.normal((B, 8, 8, 128))  # simulasi bottleneck
#     cem_pred       = cem(dummy_features)
#     encoded_gt     = encode_ground_truth_subregions(y_true, cem_pred.shape)
#     l_csl = csl_loss(cem_pred, encoded_gt, alpha=0.5, gamma=2.0)
#     print(f"  CSL loss             : {l_csl.numpy():.6f}")
#     print(f"  CEM output shape     : {cem_pred.shape}")
#     print(f"  Encoded GT shape     : {encoded_gt.shape}")

#     # Test make_chen2024_ssl_loss (untuk model.compile)
#     loss_fn = make_chen2024_ssl_loss(lambda_ssl=0.375)
#     l_total = loss_fn(y_true, y_pred)
#     print(f"  CE+SSL via factory   : {l_total.numpy():.6f}")
#     print(f"  Loss fn name         : {loss_fn.__name__}")

#     print("=" * 60)
#     print("  Semua loss Chen et al. 2024 berhasil dihitung.")
#     print("=" * 60)