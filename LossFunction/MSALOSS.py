import tensorflow as tf
import numpy as np

@tf.keras.utils.register_keras_serializable(package="CustomLosses")
class MSALoss(tf.keras.losses.Loss):
    """
    Multi-Slice Atlas-aware Loss (MSA-Loss)
    
    Sesuai dengan paper:
    L_MSA = w1*L_FT + w2*L_WBCE + w3*L_BD + w4*L_FP
          + w5*L_Surface + w6*L_HEM
          + w7*L_Neighbor + w8*L_Consensus
          + w9*L_Grad + w10*L_Prior
    
    Bobot:
        w1=0.35 (Focal Tversky)
        w2=0.20 (Weighted BCE)
        w3=0.15 (Boundary Dice)
        w4=0.10 (Far FP Penalty)
        w5=0.10 (Surface Loss)
        w6=0.05 (Hard Example Mining)
        w7=0.05 (Neighbor Consistency)
        w8=0.03 (Consensus Bonus)
        w9=0.04 (Gradient Consistency)
        w10=0.03 (Shape Prior)
    Sum = 1.10 (tidak dinormalisasi ke 1.0, sesuai paper)
    
    Parameter Focal Tversky:
        alpha=0.30 (penalti FP)
        beta=0.70 (penalti FN)
        gamma=0.75 (focal effect)
    
    Foreground max positive weight: 6.0
    Far FP penalty radius: 5 voxels
    Multi-slice context: K=2, decay=0.8
    Hard example mining ratio: 0.10
    Consensus variance threshold tau: ditentukan empiris
    """

    def __init__(
        self,
        from_logits=False,
        # Focal Tversky params
        alpha=0.30,
        beta=0.70,
        gamma=0.75,
        # Foreground weight cap
        max_pos_weight=6.0,
        # Boundary Dice weight factor
        boundary_weight=2.0,
        # Far FP penalty radius
        far_radius=5,
        # Hard Example Mining
        hem_ratio=0.10,
        # Multi-slice context
        n_context_slices=2,
        slice_decay=0.8,
        # Consensus threshold
        consensus_tau=0.05,
        # Atlas prior
        atlas_prior=None,
        defect_safe=True,
        # Loss component weights
        w1=0.35,   # Focal Tversky
        w2=0.20,   # Weighted BCE
        w3=0.15,   # Boundary Dice
        w4=0.10,   # Far FP Penalty
        w5=0.10,   # Surface Loss
        w6=0.05,   # Hard Example Mining
        w7=0.05,   # Neighbor Consistency
        w8=0.03,   # Consensus Bonus
        w9=0.04,   # Gradient Consistency
        w10=0.03,  # Shape Prior
        **kwargs
    ):
        super().__init__(**kwargs)
        self.from_logits = from_logits

        # Focal Tversky
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        # WBCE
        self.max_pos_weight = max_pos_weight

        # Boundary Dice
        self.boundary_weight = boundary_weight

        # Far FP
        self.far_radius = far_radius

        # HEM
        self.hem_ratio = hem_ratio

        # Multi-slice
        self.n_context_slices = n_context_slices
        self.slice_decay = slice_decay

        # Consensus
        self.consensus_tau = consensus_tau

        # Atlas prior
        if atlas_prior is not None:
            self.atlas_prior = tf.cast(atlas_prior, tf.float32)
        else:
            self.atlas_prior = None
        self.defect_safe = defect_safe

        # Weights
        self.w1  = w1
        self.w2  = w2
        self.w3  = w3
        self.w4  = w4
        self.w5  = w5
        self.w6  = w6
        self.w7  = w7
        self.w8  = w8
        self.w9  = w9
        self.w10 = w10

    # ------------------------------------------------------------------
    # Helper: boundary extraction (morphological)
    # ------------------------------------------------------------------
    def _get_boundary(self, mask):
        mask = tf.cast(mask > 0.5, tf.float32)
        dilated = tf.nn.max_pool2d(mask, ksize=3, strides=1, padding="SAME")
        eroded  = -tf.nn.max_pool2d(-mask, ksize=3, strides=1, padding="SAME")
        return tf.clip_by_value(dilated - eroded, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Helper: dilation
    # ------------------------------------------------------------------
    def _dilate(self, mask, radius):
        ksize = 2 * radius + 1
        return tf.nn.max_pool2d(mask, ksize=ksize, strides=1, padding="SAME")

    # ------------------------------------------------------------------
    # Helper: Sobel gradient magnitude
    # ------------------------------------------------------------------
    def _sobel_gradient(self, img):
        sobel_x = tf.constant(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=tf.float32
        )
        sobel_y = tf.constant(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=tf.float32
        )
        sobel_x = tf.reshape(sobel_x, [3, 3, 1, 1])
        sobel_y = tf.reshape(sobel_y, [3, 3, 1, 1])
        gx = tf.nn.conv2d(img, sobel_x, strides=[1,1,1,1], padding="SAME")
        gy = tf.nn.conv2d(img, sobel_y, strides=[1,1,1,1], padding="SAME")
        return tf.sqrt(gx**2 + gy**2 + 1e-7)

    # ------------------------------------------------------------------
    # ROI mask: 5-voxel dilation of ground truth
    # ------------------------------------------------------------------
    def _get_roi(self, y_true):
        return self._dilate(y_true, 5)

    # ==================================================================
    # GROUP 1: Dice-Imbalance
    # ==================================================================

    def _focal_tversky_loss(self, y_true, y_pred):
        """
        L_FT = (1 - (TP+eps)/(TP + alpha*FP + beta*FN + eps))^(1/gamma)
        alpha=0.30, beta=0.70, gamma=0.75
        """
        eps = 1e-7
        axes = [1, 2, 3]
        tp = tf.reduce_sum(y_true * y_pred, axis=axes)
        fp = tf.reduce_sum((1.0 - y_true) * y_pred, axis=axes)
        fn = tf.reduce_sum(y_true * (1.0 - y_pred), axis=axes)
        tversky_index = (tp + eps) / (
            tp + self.alpha * fp + self.beta * fn + eps
        )
        focal_tversky = tf.pow(1.0 - tversky_index, 1.0 / self.gamma)
        return tf.reduce_mean(focal_tversky)

    def _weighted_bce_loss(self, y_true, y_pred):
        """
        L_WBCE = -1/N * sum[ w_pos * y * log(yhat) + (1-y) * log(1-yhat) ]
        w_pos = min(bg_pixels / fg_pixels, max_pos_weight)
        Sesuai paper: cap 6.0
        """
        eps = 1e-7
        fg = tf.reduce_sum(y_true) + eps
        bg = tf.reduce_sum(1.0 - y_true) + eps
        w_pos = tf.minimum(bg / fg, self.max_pos_weight)
        bce = -(
            w_pos * y_true * tf.math.log(y_pred + eps)
            + (1.0 - y_true) * tf.math.log(1.0 - y_pred + eps)
        )
        return tf.reduce_mean(bce)

    # ==================================================================
    # GROUP 2: Boundary-HD95
    # ==================================================================

    def _boundary_dice_loss(self, y_true, y_pred):
        """
        L_BD = 1 - (2*sum(B_true*B_pred)+eps) / (sum(B_true)+sum(B_pred)+eps)
        B_pred: soft boundary dari probabilitas prediksi
        B_true: boundary dari ground truth binary
        """
        eps = 1e-7
        b_true = self._get_boundary(y_true)
        # Soft boundary untuk pred: gunakan gradient magnitude
        b_pred = self._sobel_gradient(y_pred)
        b_pred = b_pred / (tf.reduce_max(b_pred) + eps)

        num = 2.0 * tf.reduce_sum(b_true * b_pred) + eps
        den = tf.reduce_sum(b_true) + tf.reduce_sum(b_pred) + eps
        return 1.0 - num / den

    def _far_fp_penalty(self, y_true, y_pred):
        """
        L_FP = sum(yhat * 1[i not in D_true]) / (sum(yhat) + eps)
        D_true: dilated ground truth dengan radius 5 voxels
        """
        eps = 1e-7
        d_true = self._dilate(y_true, self.far_radius)
        outside = y_pred * (1.0 - d_true)
        return tf.reduce_sum(outside) / (tf.reduce_sum(y_pred) + eps)

    # ==================================================================
    # GROUP 3: Surface-Continuity
    # ==================================================================

    def _surface_loss(self, y_true, y_pred, sdf):
        """
        L_Surface = 1/N * sum(phi_i * |yhat_i - y_i|)
        phi_i: signed distance function value at voxel i
        Hanya aktif jika SDF tersedia via sample_weight
        """
        phi = tf.cast(sdf, tf.float32)
        return tf.reduce_mean(tf.abs(phi) * tf.abs(y_pred - y_true))

    def _neighbor_consistency_loss(self, y_pred, neighbor_slices, roi):
        """
        L_Neighbor = 1/|ROI| * sum_{i in ROI} sum_{k=1}^{K} delta^k |yhat_i - yhat_{i+-k}|
        K=2, delta=0.8
        Restricted to ROI (5-voxel dilation of GT)
        """
        roi_size = tf.reduce_sum(roi) + 1e-7
        total = 0.0
        for neighbor, k in neighbor_slices:
            weight = self.slice_decay ** k
            diff = tf.abs(y_pred - neighbor) * roi
            total += weight * tf.reduce_sum(diff) / roi_size
        return total

    # ==================================================================
    # GROUP 4: Consensus-Coherence
    # ==================================================================

    def _gradient_consistency_loss(self, y_pred, slice_below, slice_above, roi):
        """
        L_Grad = 1/|ROI| * sum_{i in ROI} (|grad(yhat_i) - grad(yhat_{i-1})|
                                          + |grad(yhat_i) - grad(yhat_{i+1})|)
        grad dihitung dengan Sobel operator
        """
        roi_size = tf.reduce_sum(roi) + 1e-7
        grad_curr  = self._sobel_gradient(y_pred)
        grad_below = self._sobel_gradient(slice_below)
        grad_above = self._sobel_gradient(slice_above)
        diff = (
            tf.abs(grad_curr - grad_below) * roi
            + tf.abs(grad_curr - grad_above) * roi
        )
        return tf.reduce_sum(diff) / roi_size

    def _consensus_bonus_loss(self, all_slices, roi):
        """
        L_Consensus = Var_{i in ROI}(yhat_i)  if Var > tau
                    = 0                         otherwise
        tau = self.consensus_tau (default 0.05, tuned on validation)
        Sesuai paper: penalty saat variance melebihi threshold
        """
        roi_size = tf.reduce_sum(roi) + 1e-7
        stacked = tf.stack(all_slices, axis=0)  # [N_slices, B, H, W, C]
        # Hitung variance per voxel di dalam ROI
        mean_pred = tf.reduce_mean(stacked, axis=0)
        variance  = tf.reduce_mean(
            tf.stack([tf.square(s - mean_pred) for s in all_slices], axis=0),
            axis=0
        )
        var_roi = tf.reduce_sum(variance * roi) / roi_size
        # Terapkan penalty hanya jika variance > tau
        return tf.maximum(var_roi - self.consensus_tau, 0.0)

    # ==================================================================
    # GROUP 5: Anatomy-Mining
    # ==================================================================

    def _shape_prior_loss(self, y_pred, roi):
        """
        Shape Prior Loss menggunakan atlas mandibula
        Defect-safe mode: hanya penalti prediksi di luar region anatomis plausible
        tanpa memaksakan bentuk normal yang rigid
        """
        if self.atlas_prior is None:
            return 0.0
        atlas = tf.image.resize(
            self.atlas_prior[tf.newaxis, :, :, tf.newaxis],
            tf.shape(y_pred)[1:3]
        )
        atlas = tf.squeeze(atlas, axis=0)
        if self.defect_safe:
            # Hanya penalti prediksi yang jauh di luar atlas (FP di luar region plausible)
            outside_atlas = y_pred * (1.0 - atlas)
            return tf.reduce_mean(outside_atlas)
        else:
            # Mode normal: dorong prediksi mendekati atlas
            return tf.reduce_mean(tf.abs(y_pred - atlas))

    def _hard_example_mining_loss(self, y_true, y_pred):
        """
        L_HEM: pilih top 10% pixel dengan error tertinggi per batch
        Fokus pembelajaran pada sample sulit yang mempengaruhi HD95
        """
        eps = 1e-7
        # Error per pixel
        pixel_loss = -(
            y_true * tf.math.log(y_pred + eps)
            + (1.0 - y_true) * tf.math.log(1.0 - y_pred + eps)
        )
        pixel_loss_flat = tf.reshape(pixel_loss, [-1])
        n_hard = tf.maximum(
            tf.cast(
                tf.cast(tf.shape(pixel_loss_flat)[0], tf.float32) * self.hem_ratio,
                tf.int32
            ),
            1
        )
        # Ambil top-k error tertinggi
        hard_losses, _ = tf.math.top_k(pixel_loss_flat, k=n_hard)
        return tf.reduce_mean(hard_losses)

    # ==================================================================
    # MAIN CALL
    # ==================================================================

    def call(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.float32)

        # Preprocessing: sigmoid + clipping
        if self.from_logits:
            y_pred = tf.nn.sigmoid(y_pred)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        # ROI untuk losses berbasis slice
        roi = self._get_roi(y_true)

        # ------ GROUP 1: Dice-Imbalance ------
        l_ft   = self._focal_tversky_loss(y_true, y_pred)
        l_wbce = self._weighted_bce_loss(y_true, y_pred)

        # ------ GROUP 2: Boundary-HD95 ------
        l_bd = self._boundary_dice_loss(y_true, y_pred)
        l_fp = self._far_fp_penalty(y_true, y_pred)

        # ------ GROUP 3: Surface-Continuity ------
        l_surface  = tf.constant(0.0)
        l_neighbor = tf.constant(0.0)

        neighbor_slices_list = []  # [(tensor, k), ...]
        all_slices_list      = [y_pred]

        if sample_weight is not None and isinstance(sample_weight, dict):
            # Surface Loss: aktif jika SDF tersedia
            if 'sdf' in sample_weight:
                l_surface = self._surface_loss(y_true, y_pred, sample_weight['sdf'])

            # Kumpulkan neighbor slices
            for k in range(1, self.n_context_slices + 1):
                for direction, key in [(-k, f'slice_below_{k}'), (k, f'slice_above_{k}')]:
                    if key in sample_weight:
                        s = tf.cast(sample_weight[key], tf.float32)
                        if self.from_logits:
                            s = tf.nn.sigmoid(s)
                        s = tf.clip_by_value(s, 1e-7, 1.0 - 1e-7)
                        neighbor_slices_list.append((s, abs(direction)))
                        all_slices_list.append(s)

            if neighbor_slices_list:
                l_neighbor = self._neighbor_consistency_loss(
                    y_pred, neighbor_slices_list, roi
                )

        # ------ GROUP 4: Consensus-Coherence ------
        l_grad      = tf.constant(0.0)
        l_consensus = tf.constant(0.0)

        if sample_weight is not None and isinstance(sample_weight, dict):
            has_below = 'slice_below_1' in sample_weight
            has_above = 'slice_above_1' in sample_weight

            if has_below and has_above:
                s_below = tf.cast(sample_weight['slice_below_1'], tf.float32)
                s_above = tf.cast(sample_weight['slice_above_1'], tf.float32)
                if self.from_logits:
                    s_below = tf.nn.sigmoid(s_below)
                    s_above = tf.nn.sigmoid(s_above)
                s_below = tf.clip_by_value(s_below, 1e-7, 1.0 - 1e-7)
                s_above = tf.clip_by_value(s_above, 1e-7, 1.0 - 1e-7)

                l_grad = self._gradient_consistency_loss(
                    y_pred, s_below, s_above, roi
                )

            if len(all_slices_list) >= 3:
                l_consensus = self._consensus_bonus_loss(all_slices_list, roi)

        # ------ GROUP 5: Anatomy-Mining ------
        l_prior = self._shape_prior_loss(y_pred, roi)
        l_hem   = self._hard_example_mining_loss(y_true, y_pred)

        # ------ TOTAL LOSS (sesuai paper, sum bobot = 1.10) ------
        total_loss = (
            self.w1  * l_ft       +   # 0.35
            self.w2  * l_wbce     +   # 0.20
            self.w3  * l_bd       +   # 0.15
            self.w4  * l_fp       +   # 0.10
            self.w5  * l_surface  +   # 0.10
            self.w6  * l_hem      +   # 0.05
            self.w7  * l_neighbor +   # 0.05
            self.w8  * l_consensus+   # 0.03
            self.w9  * l_grad     +   # 0.04
            self.w10 * l_prior        # 0.03
        )

        return total_loss

    def get_config(self):
        config = super().get_config()
        config.update({
            "from_logits":          self.from_logits,
            "alpha":                self.alpha,
            "beta":                 self.beta,
            "gamma":                self.gamma,
            "max_pos_weight":       self.max_pos_weight,
            "boundary_weight":      self.boundary_weight,
            "far_radius":           self.far_radius,
            "hem_ratio":            self.hem_ratio,
            "n_context_slices":     self.n_context_slices,
            "slice_decay":          self.slice_decay,
            "consensus_tau":        self.consensus_tau,
            "defect_safe":          self.defect_safe,
            "w1":  self.w1,  "w2":  self.w2,  "w3":  self.w3,
            "w4":  self.w4,  "w5":  self.w5,  "w6":  self.w6,
            "w7":  self.w7,  "w8":  self.w8,  "w9":  self.w9,
            "w10": self.w10,
        })
        return config


# # ==================================================================
# # Cara penggunaan — sesuai paper
# # ==================================================================
# if __name__ == "__main__":
#     import tensorflow as tf

#     loss_fn = MSALoss(
#         from_logits=False,
#         # Focal Tversky params (sesuai paper)
#         alpha=0.30,
#         beta=0.70,
#         gamma=0.75,
#         # WBCE cap (sesuai paper)
#         max_pos_weight=6.0,
#         # Far FP radius (sesuai paper)
#         far_radius=5,
#         # HEM ratio (sesuai paper)
#         hem_ratio=0.10,
#         # Multi-slice context (sesuai paper: K=2, decay=0.8)
#         n_context_slices=2,
#         slice_decay=0.8,
#         # Consensus threshold tau (tuned empiris)
#         consensus_tau=0.05,
#         # Atlas prior (opsional, isi dengan atlas mandibula Anda)
#         atlas_prior=None,
#         defect_safe=True,
#         # Bobot komponen (sesuai paper, sum=1.10)
#         w1=0.35, w2=0.20, w3=0.15, w4=0.10,
#         w5=0.10, w6=0.05, w7=0.05, w8=0.03,
#         w9=0.04, w10=0.03,
#     )

#     optimizer = tf.keras.optimizers.AdamW(
#         learning_rate=2e-4,
#         weight_decay=1e-5,   # sesuai paper: 1e-5
#         clipnorm=1.0
#     )

#     print("MSALoss berhasil diinisialisasi.")
#     print(f"Total bobot: {0.35+0.20+0.15+0.10+0.10+0.05+0.05+0.03+0.04+0.03:.2f}")