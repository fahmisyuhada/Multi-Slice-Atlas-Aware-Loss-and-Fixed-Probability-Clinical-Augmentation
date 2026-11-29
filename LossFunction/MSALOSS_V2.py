"""
MSALossV2 - MSA-Loss dengan suku konteks multi-slice yang BENAR-BENAR aktif.

Masalah di MSALoss (v1): Surface, Neighbor, Gradient dan Consensus hanya dihitung bila
`sample_weight` berupa dict. Keras 3 tidak meneruskan sample_weight ke call(), dan
DataGenerator hanya mengeluarkan (X, y), sehingga keempat suku itu selalu 0.

Perbaikan: DataGenerator_V1_5_2 (batch_size=1) mengeluarkan SATU VOLUME per langkah:
64 slice berurutan (z = 0..63) dari satu pasien, dengan transformasi augmentasi yang sama.
Tetangga slice karena itu diambil dari tensor prediksi yang SAMA di dalam batch
(pergeseran sepanjang sumbu batch). Gradien mengalir ke slice target dan slice tetangga.

Perlakuan tepi volume (untuk offset k): hanya target dengan KEDUA tetangga (z-k dan z+k)
di dalam volume yang dihitung, yaitu S-2k target per volume. Tidak ada padding.
Jadi untuk K=2: Neighbor offset-1 memakai z=1..62, offset-2 memakai z=2..61;
Gradient memakai z=1..62; Consensus (jendela 2K+1=5 slice) memakai z=2..61.
"""
import numpy as np
import tensorflow as tf

try:
    from LossFunction.MSALOSS import MSALoss
except ImportError:                       # saat diuji dari folder yang sama
    from MSALOSS import MSALoss


@tf.keras.utils.register_keras_serializable(package="CustomLosses")
class MSALossV2(MSALoss):

    def __init__(self, vol_slices=64, use_sdf=True, **kwargs):
        super().__init__(**kwargs)
        self.vol_slices = int(vol_slices)
        self.use_sdf = bool(use_sdf)

    # ---------------- SDF dari y_true (2D per slice) ----------------
    @staticmethod
    def _sdf_np(m):
        from scipy.ndimage import distance_transform_edt as edt
        m = np.asarray(m) > 0.5
        out = np.zeros(m.shape, np.float32)
        for i in range(m.shape[0]):
            a = m[i, ..., 0]
            if a.any() and (~a).any():
                out[i, ..., 0] = (edt(~a) - edt(a)).astype(np.float32)   # + di luar, - di dalam
        return out

    def _sdf(self, y_true):
        phi = tf.numpy_function(self._sdf_np, [y_true], tf.float32)
        phi.set_shape(y_true.shape)
        return phi

    def _surface_loss_v2(self, y_true, y_pred):
        """L_Surface = mean( |phi~| * |yhat - y| ), phi~ = |phi| / max|phi| per slice (rentang 0..1)."""
        phi = tf.abs(self._sdf(y_true))
        phi = phi / (tf.reduce_max(phi, axis=[1, 2, 3], keepdims=True) + 1e-7)
        return tf.reduce_mean(phi * tf.abs(y_pred - y_true))

    # ---------------- bantu: bentuk volume ----------------
    def _vol(self, t):
        """(B*S,H,W,1) -> (V,S,H,W,1) ; B harus kelipatan vol_slices."""
        sh = tf.shape(t)
        return tf.reshape(t, [-1, self.vol_slices, sh[1], sh[2], sh[3]])

    def call(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.float32)
        if self.from_logits:
            y_pred = tf.nn.sigmoid(y_pred)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        S, K, d = self.vol_slices, self.n_context_slices, self.slice_decay
        roi = self._get_roi(y_true)                     # dilatasi 5 piksel dalam bidang
        p5, r5 = self._vol(y_pred), self._vol(roi)
        g5 = self._vol(self._sobel_gradient(y_pred))

        # Group 1-2 dan 5 (tidak bergantung pada konteks)
        l_ft = self._focal_tversky_loss(y_true, y_pred)
        l_wbce = self._weighted_bce_loss(y_true, y_pred)
        l_bd = self._boundary_dice_loss(y_true, y_pred)
        l_fp = self._far_fp_penalty(y_true, y_pred)
        l_prior = self._shape_prior_loss(y_pred, roi)
        l_hem = self._hard_example_mining_loss(y_true, y_pred)

        # Group 3: Surface + Neighbor
        l_surface = self._surface_loss_v2(y_true, y_pred) if self.use_sdf else tf.constant(0.0)
        l_neighbor = tf.constant(0.0)
        for k in range(1, K + 1):
            cur = p5[:, k:S - k]
            below, above = p5[:, 0:S - 2 * k], p5[:, 2 * k:S]
            r = r5[:, k:S - k]
            diff = (tf.abs(cur - below) + tf.abs(cur - above)) * r
            l_neighbor += (d ** k) * tf.reduce_sum(diff) / (tf.reduce_sum(r) + 1e-7)

        # Group 4: Gradient (k=1) + Consensus (jendela 2K+1)
        r1 = r5[:, 1:S - 1]
        gc, gb, ga = g5[:, 1:S - 1], g5[:, 0:S - 2], g5[:, 2:S]
        l_grad = tf.reduce_sum((tf.abs(gc - gb) + tf.abs(gc - ga)) * r1) / (tf.reduce_sum(r1) + 1e-7)

        win = tf.stack([p5[:, K + o:S - K + o] for o in range(-K, K + 1)], axis=0)   # (2K+1,V,S-2K,H,W,1)
        var = tf.math.reduce_variance(win, axis=0)      # variansi lintas slice, per piksel
        rc = r5[:, K:S - K]
        var_roi = tf.reduce_sum(var * rc) / (tf.reduce_sum(rc) + 1e-7)
        l_consensus = tf.maximum(var_roi - self.consensus_tau, 0.0)

        return (self.w1 * l_ft + self.w2 * l_wbce + self.w3 * l_bd + self.w4 * l_fp
                + self.w5 * l_surface + self.w6 * l_hem + self.w7 * l_neighbor
                + self.w8 * l_consensus + self.w9 * l_grad + self.w10 * l_prior)

    def components(self, y_true, y_pred):
        """Nilai tiap suku (tanpa bobot) - untuk uji dan pelaporan."""
        names = ["ft", "wbce", "bd", "fp", "surface", "hem", "neighbor", "consensus", "grad", "prior"]
        out = {}
        # isolasi satu suku: bobot suku itu = 1, lainnya = 0
        saved = [getattr(self, f"w{i}") for i in range(1, 11)]
        for i, n in enumerate(names, 1):
            for j in range(1, 11):
                setattr(self, f"w{j}", 1.0 if j == i else 0.0)
            out[n] = float(self.call(y_true, y_pred))
        for j, w in enumerate(saved, 1):
            setattr(self, f"w{j}", w)
        return out

    def get_config(self):
        c = super().get_config()
        c.update({"vol_slices": self.vol_slices, "use_sdf": self.use_sdf})
        return c