import os
import cv2
import gc
import numpy as np
import nibabel as nib
from skimage.transform import rotate
import keras
from scipy.ndimage import map_coordinates, gaussian_filter
import random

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
                 window_prob=0.5,
                 augment_prob=0.8,  # NEW: probability untuk semua augmentasi
                 use_smart_normalization=True,  # NEW: gunakan normalisasi cerdas
                 use_elastic_deformation=False):  # NEW: flag untuk elastic deformation
        super().__init__()
        self.dim         = dim
        self.batch_size  = batch_size
        self.list_IDs    = list_IDs
        self.n_channels  = n_channels
        self.shuffle     = shuffle
        self.propose     = propose   # 'train' atau 'valid'
        self.window_prob = window_prob
        self.augment_prob = augment_prob if propose == 'train' else 0.0
        self.use_smart_normalization = use_smart_normalization
        self.use_elastic_deformation = use_elastic_deformation if propose == 'train' else False

        # ID yang perlu di-flip (seperti di kode lama)
        self.flip_ids = ['0522c0555', '0522c0328', '0522c0576']

        # Cache volume kecil 128x128x128 supaya tidak baca NIFTI berulang
        self.cache = {}
        
        # NEW: Cache untuk statistics per case (untuk normalisasi yang konsisten)
        self.stats_cache = {}
        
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
        
        if self.propose == 'train':
            X, y, sample_weights = self.__data_generation(Batch_ids)
            return X, y, sample_weights
        else:
            X, y = self.__data_generation(Batch_ids)
            return X, y

    def on_epoch_end(self):
        """Update index setelah tiap epoch"""
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    # ======================= ENHANCED NORMALIZATION =======================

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

    def z_score_normalize(self, volume):
        """Z-score normalization dengan clipping outliers"""
        volume = volume.astype(np.float32)
        
        # Exclude outliers (2nd and 98th percentiles)
        p2, p98 = np.percentile(volume, [2, 98])
        volume = np.clip(volume, p2, p98)
        
        mean = np.mean(volume)
        std = np.std(volume)
        
        if std > 1e-8:
            volume = (volume - mean) / std
            # Normalize to [0, 1]
            v_min, v_max = np.min(volume), np.max(volume)
            if v_max > v_min:
                volume = (volume - v_min) / (v_max - v_min)
        
        return volume

    def smart_window_normalize(self, volume, case_id=None):
        """Adaptive windowing berdasarkan analisis histogram"""
        volume = volume.astype(np.float32)
        
        # Jika case_id diberikan dan sudah ada di cache, gunakan yang cached
        if case_id and case_id in self.stats_cache:
            window_low, window_high = self.stats_cache[case_id]
        else:
            # Analisis histogram (hanya pada voxel non-zero)
            nonzero_mask = volume > np.percentile(volume, 5)
            nonzero_voxels = volume[nonzero_mask]
            
            if len(nonzero_voxels) > 100:
                hist, bin_edges = np.histogram(nonzero_voxels, bins=256)
                if np.sum(hist) > 0:
                    cumulative = np.cumsum(hist) / np.sum(hist)
                    
                    # Temukan window yang capture 96% tissue density
                    low_idx = np.where(cumulative > 0.02)[0]
                    high_idx = np.where(cumulative > 0.98)[0]
                    
                    if len(low_idx) > 0 and len(high_idx) > 0:
                        window_low = bin_edges[low_idx[0]]
                        window_high = bin_edges[high_idx[0]]
                    else:
                        window_low, window_high = np.percentile(volume, [5, 95])
                else:
                    window_low, window_high = np.percentile(volume, [5, 95])
            else:
                window_low, window_high = np.percentile(volume, [5, 95])
            
            # Cache statistics untuk case ini (untuk konsistensi validasi)
            if case_id:
                self.stats_cache[case_id] = (window_low, window_high)
        
        # Apply windowing
        volume = np.clip(volume, window_low, window_high)
        if (window_high - window_low) > 1e-8:
            volume = (volume - window_low) / (window_high - window_low)
        else:
            volume = np.zeros_like(volume)
        
        return volume

    # ======================= ENHANCED AUGMENTATION =======================

    def apply_intensity_augmentations(self, img_slice):
        """Apply multiple intensity augmentations"""
        if self.propose != 'train' or np.random.rand() > self.augment_prob:
            return img_slice
        
        # Random brightness/contrast
        if np.random.rand() < 0.4:
            alpha = np.random.uniform(0.8, 1.2)  # contrast
            beta = np.random.uniform(-0.05, 0.05)  # brightness (kecil agar tidak merusak)
            img_slice = np.clip(alpha * img_slice + beta, 0, 1)
        
        # Random gamma correction
        if np.random.rand() < 0.3:
            gamma = np.random.uniform(0.8, 1.2)  # range lebih kecil untuk stabilitas
            img_slice = np.power(np.clip(img_slice, 1e-8, 1), gamma)
        
        # Random Gaussian noise (hanya untuk training)
        if np.random.rand() < 0.2:
            noise_std = np.random.uniform(0.005, 0.02)
            noise = np.random.normal(0, noise_std, img_slice.shape)
            img_slice = np.clip(img_slice + noise, 0, 1)
        
        # Random Gaussian blur (ringan)
        if np.random.rand() < 0.1:
            ksize = random.choice([3])
            if ksize % 2 == 1:  # Pastikan ganjil
                img_slice = cv2.GaussianBlur(img_slice, (ksize, ksize), 0)
        
        return img_slice

    def elastic_deformation_2d(self, image, mask, alpha=10, sigma=3):
        """Simple elastic deformation untuk 2D slice"""
        if not self.use_elastic_deformation or np.random.rand() > 0.05:
            return image, mask
        
        random_state = np.random.RandomState(None)
        shape = image.shape
        
        # Generate displacement fields
        dx = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
        dy = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
        
        # Create coordinate grid
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        
        # Apply deformation
        indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))
        
        # Interpolate
        distorted_image = map_coordinates(image, indices, order=1, mode='reflect').reshape(shape)
        distorted_mask = map_coordinates(mask, indices, order=0, mode='reflect').reshape(shape)
        
        return distorted_image, distorted_mask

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
        Enhanced windowing dengan lebih banyak preset dan probability
        """
        presets = [
            (1800, 400, 0.4),    # Bone window - 40% probability
            (400, 50, 0.3),      # Soft tissue - 30%
            (2500, 600, 0.2),    # Wide bone - 20%
            (None, None, 0.1)    # no windowing - 10%
        ]
        
        # Pilih preset berdasarkan probability
        rand_val = np.random.rand()
        cumulative_prob = 0
        for ww, wl, prob in presets:
            cumulative_prob += prob
            if rand_val <= cumulative_prob:
                break
        
        if ww is None:
            return volume

        # Asumsi HU range
        HU_MIN   = -1000.0
        HU_MAX   =  3000.0
        HU_RANGE = HU_MAX - HU_MIN

        ww_norm = ww / HU_RANGE
        wl_norm = (wl - HU_MIN) / HU_RANGE

        low  = max(wl_norm - ww_norm / 2.0, 0.0)
        high = min(wl_norm + ww_norm / 2.0, 1.0)

        vol = np.clip(volume, low, high)
        if (high - low) > 1e-8:
            vol = (vol - low) / (high - low)
        
        return vol

    # ======================= CACHE BUILDING =======================

    def _build_small_cache(self):
        """
        Untuk tiap case_id unik, load NIFTI sekali,
        normalize, ambil 128 slice, resize ke 128x128.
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

            # 2. normalisasi citra dengan metode terbaik
            if self.use_smart_normalization:
                img_raw = self.smart_window_normalize(img_raw, case_id)
            else:
                img_raw = self.base_normalize(img_raw)

            # 3. ambil 128 slice mulai VOLUME_START_AT, resize ke 128x128
            img_slices = []
            seg_slices = []
            for j in range(VOLUME_SLICES):
                z = j + VOLUME_START_AT

                sl_img = cv2.resize(img_raw[:, :, z],
                                    (IMG_SIZE, IMG_SIZE),
                                    interpolation=cv2.INTER_LINEAR)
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

            # Precompute class weights untuk case ini
            unique, counts = np.unique(seg_slices, return_counts=True)
            total = np.sum(counts)
            class_weights = {}
            for cls, count in zip(unique, counts):
                if count > 0:
                    # Inverse frequency weighting
                    class_weights[int(cls)] = total / (len(unique) * count)
            
            # buang raw besar, bebaskan RAM
            del img_raw, seg_raw
            gc.collect()

            self.cache[case_id] = {
                "img": img_slices,
                "seg": seg_slices,
                "class_weights": class_weights
            }

    # ======================= MAIN DATA GENERATION =======================

    def __data_generation(self, Batch_ids):
        """
        Batch generator dengan semua enhancement
        """
        S = VOLUME_SLICES
        H, W = self.dim

        X = np.zeros((self.batch_size * S, H, W, self.n_channels), dtype=np.float32)
        y = np.zeros((self.batch_size * S, H, W), dtype=np.float32)
        
        # NEW: Simpan sample weights untuk class imbalance
        sample_weights = np.ones((self.batch_size * S,), dtype=np.float32)

        for b_idx, (case_id, mode) in enumerate(Batch_ids):
            if case_id not in self.cache:
                print(f"[Warning] case_id {case_id} not in cache. Skipping.")
                continue

            cached = self.cache[case_id]
            img_vol = cached["img"].copy()  # (S, H, W)
            seg_vol = cached["seg"].copy()  # (S, H, W)
            class_weights = cached.get("class_weights", {})

            # flip khusus ID tertentu
            if case_id in self.flip_ids:
                img_vol = img_vol[:, :, ::-1]
                seg_vol = seg_vol[:, :, ::-1]

            # -------------------- ENHANCED INTENSITY AUG --------------------
            if self.propose == 'train':
                # Windowing dengan probability
                if np.random.rand() < self.window_prob:
                    img_vol = self.random_bone_window_normalized(img_vol)
                
                # Z-score normalization untuk beberapa case (meningkatkan generalisasi)
                if np.random.rand() < 0.2:  # 20% probability
                    for j in range(S):
                        img_slice = img_vol[j]
                        # Normalize slice secara individual untuk variasi
                        if np.std(img_slice) > 1e-8:
                            img_slice = (img_slice - np.mean(img_slice)) / np.std(img_slice)
                            # Rescale to [0, 1]
                            img_min, img_max = np.min(img_slice), np.max(img_slice)
                            if img_max > img_min:
                                img_vol[j] = (img_slice - img_min) / (img_max - img_min)

            # -------------------- GEOMETRIC AUG (ROTATION MODES) ----------------
            img_aug = img_vol.copy()
            seg_aug = seg_vol.copy()

            # helper indeks ke batch global
            base = b_idx * S

            # mapping mode → fungsi rotasi
            if mode.startswith('rotate-axial'):
                if 'min' in mode:
                    angle = -int(mode.split('-')[-1])
                else:
                    angle = int(mode.split('-')[-1])
                for j in range(S):
                    img_aug[j] = self.rotate_img(img_aug[j], angle)
                    seg_aug[j] = self.rotate_mask(seg_aug[j], angle)
                    
            elif mode.startswith('rotate-sagital'):
                if 'min' in mode:
                    angle = -int(mode.split('-')[-1])
                else:
                    angle = int(mode.split('-')[-1])
                for ii in range(H):
                    img_aug[:, ii, :] = self.rotate_img(img_aug[:, ii, :], angle)
                    seg_aug[:, ii, :] = self.rotate_mask(seg_aug[:, ii, :], angle)
                    
            elif mode.startswith('rotate-coronal'):
                if 'min' in mode:
                    angle = -int(mode.split('-')[-1])
                else:
                    angle = int(mode.split('-')[-1])
                for jj in range(W):
                    img_aug[:, :, jj] = self.rotate_img(img_aug[:, :, jj], angle)
                    seg_aug[:, :, jj] = self.rotate_mask(seg_aug[:, :, jj], angle)

            # NEW: Random additional augmentations (hanya untuk training)
            if self.propose == 'train' and np.random.rand() < self.augment_prob:
                for j in range(S):
                    # Apply intensity augmentations
                    img_aug[j] = self.apply_intensity_augmentations(img_aug[j])
                    
                    # Apply elastic deformation dengan probability rendah
                    if self.use_elastic_deformation and np.random.rand() < 0.03:
                        img_aug[j], seg_aug[j] = self.elastic_deformation_2d(
                            img_aug[j], seg_aug[j]
                        )

            # masukkan ke batch
            for j in range(S):
                X[base + j, :, :, 0] = img_aug[j]
                y[base + j, :, :] = seg_aug[j]
                
                # NEW: Calculate sample weight berdasarkan class distribution
                if class_weights and self.propose == 'train':
                    unique_classes = np.unique(seg_aug[j])
                    if len(unique_classes) > 0:
                        # Gunakan average weight dari semua classes di slice
                        weight_sum = 0
                        for cls in unique_classes:
                            weight_sum += class_weights.get(int(cls), 1.0)
                        sample_weights[base + j] = weight_sum / len(unique_classes)

        # Final processing
        y = np.rint(y).astype(np.float32)
        Y = np.expand_dims(y, axis=-1).astype(np.float32)

        # NEW: Untuk training, return juga sample weights jika diperlukan
        if self.propose == 'train':
            return X, Y, sample_weights
        else:
            return X, Y

    # NEW: Method untuk mendapatkan class weights untuk training
    def get_class_weights(self):
        """Calculate global class weights dari semua data"""
        all_counts = {}
        total_pixels = 0
        
        for case_id in self.cache:
            seg = self.cache[case_id]["seg"]
            unique, counts = np.unique(seg, return_counts=True)
            for cls, count in zip(unique, counts):
                all_counts[int(cls)] = all_counts.get(int(cls), 0) + count
                total_pixels += count
        
        if not all_counts:
            return {}
        
        # Calculate weights menggunakan inverse frequency
        n_classes = len(all_counts)
        class_weights = {}
        for cls, count in all_counts.items():
            if count > 0:
                class_weights[cls] = total_pixels / (n_classes * count)
        
        return class_weights


# ======================= SIMPLIFIED VERSION (jika ada masalah) =======================

class SimpleDataGenerator(keras.utils.Sequence):
    """Versi sederhana jika versi lengkap bermasalah"""
    def __init__(self, list_IDs, dim=(IMG_SIZE, IMG_SIZE),
                 batch_size=1, n_channels=1,
                 shuffle=True, propose='train',
                 window_prob=0.5):
        super().__init__()
        self.dim = dim
        self.batch_size = batch_size
        self.list_IDs = list_IDs
        self.n_channels = n_channels
        self.shuffle = shuffle
        self.propose = propose
        self.window_prob = window_prob
        
        self.flip_ids = ['0522c0555', '0522c0328', '0522c0576']
        self.cache = {}
        self._build_small_cache()
        self.on_epoch_end()
    
    def __len__(self):
        return int(np.floor(len(self.list_IDs) / self.batch_size))
    
    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        Batch_ids = [self.list_IDs[k] for k in indexes]
        X, y = self.__data_generation(Batch_ids)
        return X, y
    
    def on_epoch_end(self):
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle:
            np.random.shuffle(self.indexes)
    
    def base_normalize(self, volume):
        volume = volume.astype(np.float32)
        v_min = np.min(volume)
        v_max = np.max(volume)
        if v_max > v_min:
            volume = (volume - v_min) / (v_max - v_min)
        return volume
    
    def rotate_img(self, img2d, angle):
        img0 = img2d.astype(np.float32)
        img1 = rotate(img0, angle=angle, resize=False, order=1, 
                     mode='constant', cval=0.0, preserve_range=True, clip=True)
        return img1.astype(np.float32)
    
    def rotate_mask(self, mask2d, angle):
        m0 = mask2d.astype(np.float32)
        m1 = rotate(m0, angle=angle, resize=False, order=0,
                   mode='constant', cval=0.0, preserve_range=True, clip=True)
        return m1.astype(np.float32)
    
    def _build_small_cache(self):
        unique_cases = sorted({case_id for case_id, _mode in self.list_IDs})
        
        for case_id in unique_cases:
            if case_id in self.cache:
                continue
            
            case_path = os.path.join(TRAIN_DATASET_PATH, case_id)
            img_path = os.path.join(case_path, 'img.nii')
            seg_path = os.path.join(case_path, 'Mandible.nii')
            
            if not os.path.exists(img_path) or not os.path.exists(seg_path):
                continue
            
            img_raw = nib.load(img_path).get_fdata().astype(np.float32)
            seg_raw = nib.load(seg_path).get_fdata().astype(np.float32)
            
            img_raw = self.base_normalize(img_raw)
            
            img_slices, seg_slices = [], []
            for j in range(VOLUME_SLICES):
                z = j + VOLUME_START_AT
                sl_img = cv2.resize(img_raw[:, :, z], (IMG_SIZE, IMG_SIZE))
                sl_seg = cv2.resize(seg_raw[:, :, z], (IMG_SIZE, IMG_SIZE), 
                                   interpolation=cv2.INTER_NEAREST)
                img_slices.append(sl_img)
                seg_slices.append(sl_seg)
            
            img_slices = np.stack(img_slices, axis=0)
            seg_slices = np.stack(seg_slices, axis=0)
            
            seg_slices[seg_slices == 2] = 1
            seg_slices[seg_slices == 4] = 3
            
            self.cache[case_id] = {
                "img": img_slices.astype(np.float32),
                "seg": seg_slices.astype(np.float32)
            }
            
            del img_raw, seg_raw
            gc.collect()
    
    def __data_generation(self, Batch_ids):
        S = VOLUME_SLICES
        H, W = self.dim
        
        X = np.zeros((self.batch_size * S, H, W, self.n_channels), dtype=np.float32)
        y = np.zeros((self.batch_size * S, H, W), dtype=np.float32)
        
        for b_idx, (case_id, mode) in enumerate(Batch_ids):
            if case_id not in self.cache:
                continue
            
            cached = self.cache[case_id]
            img_vol = cached["img"].copy()
            seg_vol = cached["seg"].copy()
            
            if case_id in self.flip_ids:
                img_vol = img_vol[:, :, ::-1]
                seg_vol = seg_vol[:, :, ::-1]
            
            # Simple rotation based on mode
            if mode != 'none':
                if 'axial' in mode:
                    angle = int(mode.split('-')[-1])
                    if 'min' in mode:
                        angle = -angle
                    for j in range(S):
                        img_vol[j] = self.rotate_img(img_vol[j], angle)
                        seg_vol[j] = self.rotate_mask(seg_vol[j], angle)
            
            base = b_idx * S
            for j in range(S):
                X[base + j, :, :, 0] = img_vol[j]
                y[base + j, :, :] = seg_vol[j]
        
        y = np.rint(y).astype(np.float32)
        Y = np.expand_dims(y, axis=-1).astype(np.float32)
        
        return X, Y