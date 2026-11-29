import os
import cv2
import gc
import numpy as np
import nibabel as nib
from skimage.transform import rotate
import keras

# Konstanta sesuai setup kamu
VOLUME_SLICES   = 128
VOLUME_START_AT = 60
TRAIN_DATASET_PATH = './nii_pddca_reslice_512_512_256/'
IMG_SIZE        = 128


class DataGenerator(keras.utils.Sequence):
    """
    list_IDs diasumsikan: list of (case_id, mode)
    contoh:
        ('0522c0555', 'none')
        ('0522c0555', 'rotate-axial-3')
    """
    def __init__(self, list_IDs, dim=(IMG_SIZE, IMG_SIZE),
                 batch_size=1, n_channels=1,
                 shuffle=True, propose='train',
                 window_prob=0.5):
        super().__init__()
        self.dim         = dim
        self.batch_size  = batch_size
        self.list_IDs    = list_IDs
        self.n_channels  = n_channels
        self.shuffle     = shuffle
        self.propose     = propose   # 'train' atau 'valid'
        self.window_prob = window_prob

        # ID yang perlu di-flip (seperti di kode lama)
        self.flip_ids = ['0522c0555', '0522c0328', '0522c0576']

        # Cache volume kecil 128x128x128 supaya tidak baca NIFTI berulang
        self.cache = {}
        self._build_small_cache()

        self.on_epoch_end()

    # ======================= BASIC UTILS =======================

    def __len__(self):
        """Jumlah batch per epoch"""
        return int(np.floor(len(self.list_IDs) / self.batch_size))

    def __getitem__(self, index):
        """Generate satu batch"""
        indexes   = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        Batch_ids = [self.list_IDs[k] for k in indexes]
        X, y      = self.__data_generation(Batch_ids)
        return X, y

    def on_epoch_end(self):
        """Update index setelah tiap epoch"""
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    # ======================= IMAGE HELPERS =======================

    def base_normalize(self, volume):
        """Min–max normalisasi 3D volume ke [0,1]"""
        volume = volume.astype(np.float32)
        v_min = np.min(volume)
        v_max = np.max(volume)
        if v_max > v_min:
            volume = (volume - v_min) / (v_max - v_min)
        else:
            volume = np.zeros_like(volume, dtype=np.float32)
        return volume

    def rotate_img(self, img2d, angle):
        """
        Rotasi 2D untuk image (order=1, bilinear)
        img2d: (H, W)
        """
        img0 = img2d.astype(np.float32)
        img1 = rotate(
            img0,
            angle=angle,
            resize=False,
            order=1,               # bilinear untuk citra
            mode='constant',
            cval=0.0,
            preserve_range=True,
            clip=True
        ).astype(np.float32)
        return img1

    def rotate_mask(self, mask2d, angle):
        """
        Rotasi 2D untuk mask (order=0, nearest)
        mask2d: (H, W)
        """
        m0 = mask2d.astype(np.float32)
        m1 = rotate(
            m0,
            angle=angle,
            resize=False,
            order=0,               # NEAREST for masks -> preserve discrete labels
            mode='constant',
            cval=0.0,
            preserve_range=True,
            clip=True
        ).astype(np.float32)
        return m1

    def random_bone_window_normalized(self, volume):
        """
        volume: diasumsikan sudah [0,1] (hasil base_normalize)
        Windowing tulang pseudo-HU (augmentasi intensitas).
        Ada satu preset (None, None) untuk 'no windowing'.
        """
        presets = [
            (1800, 400),
            (None, None)  # no windowing
        ]

        ww, wl = presets[np.random.randint(len(presets))]
        if ww is None:
            return volume  # tidak diapa-apakan

        # Asumsi HU range global, lalu transform ke domain [0,1]
        HU_MIN   = -1000.0
        HU_MAX   =  3000.0
        HU_RANGE = HU_MAX - HU_MIN

        ww_norm = ww / HU_RANGE
        wl_norm = (wl - HU_MIN) / HU_RANGE

        low  = wl_norm - ww_norm / 2.0
        high = wl_norm + ww_norm / 2.0
        low  = max(low, 0.0)
        high = min(high, 1.0)

        vol = np.clip(volume, low, high)
        vol = (vol - low) / (high - low + 1e-8)
        return vol

    # ======================= CACHE BUILDING =======================

    def _build_small_cache(self):
        """
        Untuk tiap case_id unik, load NIFTI sekali,
        normalize, ambil 128 slice, resize ke 128x128.
        Simpan di cache: (S, H, W).
        """
        unique_cases = sorted({case_id for case_id, _mode in self.list_IDs})

        for case_id in unique_cases:
            if case_id in self.cache:
                continue

            case_path = os.path.join(TRAIN_DATASET_PATH, case_id)
            img_path  = os.path.join(case_path, 'img.nii')
            seg_path  = os.path.join(case_path, 'Mandible.nii')

            # guard: pastikan file ada
            if not os.path.exists(img_path) or not os.path.exists(seg_path):
                print(f"[Warning] missing files for {case_id}: {img_path} or {seg_path} not found. Skipping.")
                continue

            # 1. load raw volume
            img_raw = nib.load(img_path).get_fdata().astype(np.float32)
            seg_raw = nib.load(seg_path).get_fdata().astype(np.float32)

            # 2. normalisasi citra
            img_raw = self.base_normalize(img_raw)

            # 3. ambil 128 slice mulai VOLUME_START_AT, resize ke 128x128
            img_slices = []
            seg_slices = []
            for j in range(VOLUME_SLICES):
                z = j + VOLUME_START_AT

                sl_img = cv2.resize(img_raw[:, :, z],
                                    (IMG_SIZE, IMG_SIZE))
                sl_seg = cv2.resize(seg_raw[:, :, z],
                                    (IMG_SIZE, IMG_SIZE),
                                    interpolation=cv2.INTER_NEAREST)

                img_slices.append(sl_img)
                seg_slices.append(sl_seg)

            img_slices = np.stack(img_slices, axis=0).astype(np.float32)  # (S, H, W)
            seg_slices = np.stack(seg_slices, axis=0).astype(np.float32)

            # mapping label (seperti kode lama)
            seg_slices[seg_slices == 2] = 1
            seg_slices[seg_slices == 4] = 3

            # buang raw besar, bebaskan RAM
            del img_raw, seg_raw
            gc.collect()

            self.cache[case_id] = {
                "img": img_slices,
                "seg": seg_slices
            }

    # ======================= MAIN DATA GENERATION =======================

    def __data_generation(self, Batch_ids):
        """
        Batch generator
        Asumsi batch_size kecil (di setup kamu = 1).
        Output:
            X: (batch_size * S, H, W, 1)
            Y: (batch_size * S, H, W, 1)
        """
        S = VOLUME_SLICES
        H, W = self.dim

        X = np.zeros((self.batch_size * S, H, W, self.n_channels), dtype=np.float32)
        y = np.zeros((self.batch_size * S, H, W), dtype=np.float32)

        for b_idx, (case_id, mode) in enumerate(Batch_ids):
            if case_id not in self.cache:
                # safety: skip if not cached
                print(f"[Warning] case_id {case_id} not in cache. Skipping.")
                continue

            cached = self.cache[case_id]
            img_vol = cached["img"].copy()  # (S, H, W)
            seg_vol = cached["seg"].copy()  # (S, H, W)

            # flip khusus ID tertentu (seperti di kode lama)
            if case_id in self.flip_ids:
                img_vol = img_vol[:, :, ::-1]
                seg_vol = seg_vol[:, :, ::-1]

            # -------------------- INTENSITY AUG (TRAIN ONLY) --------------------
            if self.propose == 'train':
                if np.random.rand() < self.window_prob:
                    img_vol = self.random_bone_window_normalized(img_vol)

            # -------------------- GEOMETRIC AUG (ROTATION MODES) ----------------
            # img_vol dan seg_vol saat ini shape: (S, H, W)
            img_aug = img_vol.copy()
            seg_aug = seg_vol.copy()

            # helper indeks ke batch global
            base = b_idx * S

            def apply_axial(angle):
                # rotasi di bidang axial (tiap slice 2D HxW)
                nonlocal img_aug, seg_aug
                for j in range(S):
                    img_aug[j] = self.rotate_img(img_aug[j], angle)
                    seg_aug[j] = self.rotate_mask(seg_aug[j], angle)

            def apply_sagittal(angle):
                # rotasi di bidang sagittal: (S, W) per baris H
                nonlocal img_aug, seg_aug
                for ii in range(H):
                    # rotate operates on 2D arrays; these are (S, W)
                    img_aug[:, ii, :] = self.rotate_img(img_aug[:, ii, :], angle)
                    seg_aug[:, ii, :] = self.rotate_mask(seg_aug[:, ii, :], angle)

            def apply_coronal(angle):
                # rotasi di bidang coronal: (S, H) per kolom W
                nonlocal img_aug, seg_aug
                for jj in range(W):
                    img_aug[:, :, jj] = self.rotate_img(img_aug[:, :, jj], angle)
                    seg_aug[:, :, jj] = self.rotate_mask(seg_aug[:, :, jj], angle)

            # mapping mode → fungsi rotasi
            if mode == 'none':
                pass
            elif mode == 'rotate-axial-3':
                apply_axial(+3)
            elif mode == 'rotate-axial-min-3':
                apply_axial(-3)
            elif mode == 'rotate-axial-5':
                apply_axial(+5)
            elif mode == 'rotate-axial-min-5':
                apply_axial(-5)
            elif mode == 'rotate-axial-8':
                apply_axial(+8)
            elif mode == 'rotate-axial-min-8':
                apply_axial(-8)

            elif mode == 'rotate-sagital-3':
                apply_sagittal(+3)
            elif mode == 'rotate-sagital-min-3':
                apply_sagittal(-3)
            elif mode == 'rotate-sagital-5':
                apply_sagittal(+5)
            elif mode == 'rotate-sagital-min-5':
                apply_sagittal(-5)
            elif mode == 'rotate-sagital-8':
                apply_sagittal(+8)
            elif mode == 'rotate-sagital-min-8':
                apply_sagittal(-8)

            elif mode == 'rotate-coronal-3':
                apply_coronal(+3)
            elif mode == 'rotate-coronal-min-3':
                apply_coronal(-3)
            elif mode == 'rotate-coronal-5':
                apply_coronal(+5)
            elif mode == 'rotate-coronal-min-5':
                apply_coronal(-5)
            elif mode == 'rotate-coronal-8':
                apply_coronal(+8)
            elif mode == 'rotate-coronal-min-8':
                apply_coronal(-8)
            else:
                # kalau ada mode yang tidak dikenal, kita biarkan apa adanya
                pass

            # masukkan ke batch
            for j in range(S):
                X[base + j, :, :, 0] = img_aug[j]
                y[base + j, :, :]    = seg_aug[j]

        # final expand dim untuk mask
        # ensure mask is discrete (0,1,3,...) — round and cast to float32
        y = np.rint(y).astype(np.float32)
        Y = np.expand_dims(y, axis=-1).astype(np.float32)

        # NOTE: removed batch-level normalization (relying on base_normalize earlier)

        return X, Y
