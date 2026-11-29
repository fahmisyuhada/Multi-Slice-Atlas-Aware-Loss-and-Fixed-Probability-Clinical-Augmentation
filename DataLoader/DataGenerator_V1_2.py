import os
import cv2
import numpy as np
import nibabel as nib
from skimage.transform import rotate
import albumentations as A
import tensorflow as tf
from tensorflow import keras
from scipy.ndimage import rotate as rotate3d  # untuk 3D rotation

# Konfigurasi global
VOLUME_SLICES   = 128
VOLUME_START_AT = 60
IMG_SIZE        = 128

# Root data asli
TRAIN_DATASET_PATH = './nii_pddca_reslice_512_512_256/'


# -------------------------------------------------------------------
# Helper kecil
# -------------------------------------------------------------------
def find_nifti(base_path_without_ext):
    """
    Mencari file NIfTI dengan nama dasar tertentu.
    Misal base_path_without_ext = '/path/to/img'
    Akan mencari img.nii lalu img.nii.gz
    """
    for ext in ['.nii', '.nii.gz']:
        p = base_path_without_ext + ext
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"NIfTI file not found for base path: {base_path_without_ext}")


# -------------------------------------------------------------------
# Albumentations 2D slice-level
# -------------------------------------------------------------------
def get_medical_augmentations(p=0.25, advanced_mode=True):
    """
    Augmentasi slice 2D (1 channel) untuk CT/MRI dengan penambahan rotasi axial, sagital, dan koronal.
    """
    if not advanced_mode:
        return A.Compose([
            A.RandomBrightnessContrast(
                brightness_limit=0.1,
                contrast_limit=0.1,
                brightness_by_max=True,
                p=p
            ),
            A.RandomGamma(
                gamma_limit=(90, 110),
                p=p * 0.5
            ),
            A.GaussNoise(
                var_limit=(10.0, 50.0),
                p=p * 0.3
            ),
            A.GaussianBlur(
                blur_limit=(3, 3),
                sigma_limit=0.5,
                p=p * 0.2
            ),
            A.Rotate(
                limit=3,  # Kurangi hingga 3 derajat
                border_mode=cv2.BORDER_CONSTANT,
                p=p * 0.8,
                interpolation=cv2.INTER_LINEAR
            ),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.05,
                rotate_limit=2,
                border_mode=cv2.BORDER_CONSTANT,
                p=p * 0.7,
                interpolation=cv2.INTER_LINEAR
            )
        ], additional_targets={'mask': 'mask'})
    else:
        return A.Compose([
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=0.15,
                    contrast_limit=0.15,
                    brightness_by_max=True
                ),
                A.RandomGamma(gamma_limit=(85, 115)),
                A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8)),
            ], p=0.6),
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 80.0)),
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.3)),
                A.MultiplicativeNoise(multiplier=(0.9, 1.1)),
            ], p=0.4),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5)),
                A.MedianBlur(blur_limit=3),
                A.MotionBlur(blur_limit=(3, 7)),
            ], p=0.3),
            A.ShiftScaleRotate(
                shift_limit=0.08,
                scale_limit=0.08,
                rotate_limit=5,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.4,
                interpolation=cv2.INTER_LINEAR
            )
        ], additional_targets={'mask': 'mask'})


# -------------------------------------------------------------------
# DataGenerator dengan 3D rotation (axial, sagittal, coronal)
# -------------------------------------------------------------------
class DataGenerator(keras.utils.Sequence):
    def __init__(
        self,
        list_IDs,
        dim=(IMG_SIZE, IMG_SIZE),
        batch_size=1,
        n_channels=1,
        shuffle=True,
        augment=False,
        augment_prob=0.25,
        advanced_aug=False,
        mixup_alpha=0.0,
        cutmix_prob=0.0,
        use_3d_rotation=True,
        rotation3d_prob=0.3,
        class_balancing=True,
        progressive_size=None,
        debug_mode=False,
        use_simple_aug=True,
        fg_min_ratio=0.005,
        fg_fraction=0.7,
    ):
        self.list_IDs    = list_IDs
        self.dim         = dim
        self.batch_size  = batch_size
        self.n_channels  = n_channels
        self.shuffle     = shuffle
        self.augment     = augment
        self.augment_prob = augment_prob
        self.advanced_aug = advanced_aug
        self.mixup_alpha = mixup_alpha
        self.cutmix_prob = cutmix_prob
        self.use_3d_rotation = use_3d_rotation
        self.rotation3d_prob = rotation3d_prob
        self.class_balancing = class_balancing
        self.progressive_size = progressive_size or dim
        self.debug_mode  = debug_mode
        self.use_simple_aug = use_simple_aug
        self.fg_min_ratio = fg_min_ratio
        self.fg_fraction  = fg_fraction

        # FG/BG slice index untuk tiap case
        self.fg_slices = {}
        self.bg_slices = {}

        # Albumentations transform
        if augment and not use_simple_aug:
            self.transform = get_medical_augmentations(
                p=augment_prob,
                advanced_mode=advanced_aug
            )
        else:
            self.transform = None

        if self.class_balancing:
            self._precompute_fg_slices()

        self.on_epoch_end()

        print("DataGenerator initialized")
        print(f"  Cases: {len(list_IDs)}")
        print(f"  Batch size (volumes): {batch_size}")
        print(f"  Slices per batch: {batch_size * VOLUME_SLICES}")
        print(f"  Augmentation: {augment}")
        if augment:
            print(f"  Aug type: {'Simple' if use_simple_aug else 'Albumentations'}")
            print(f"  Aug prob: {augment_prob}")
        print(f"  3D rotation: {use_3d_rotation}, prob={rotation3d_prob}")

    # ---------------- FG slice precompute ----------------
    def _precompute_fg_slices(self):
        total_fg = 0
        total_bg = 0

        for case_id in self.list_IDs:
            case_dir = os.path.join(TRAIN_DATASET_PATH, case_id)
            sm_path_base = os.path.join(case_dir, 'Mandible')
            try:
                mask_path = find_nifti(sm_path_base)
            except FileNotFoundError as e:
                if self.debug_mode:
                    print(f"[FG precompute] {e}")
                continue

            mask_vol = nib.load(mask_path).get_fdata().astype(np.float32)
            depth = mask_vol.shape[2]

            fg_list = []
            bg_list = []

            for j in range(VOLUME_SLICES):
                slice_idx = j + VOLUME_START_AT
                if slice_idx >= depth:
                    break
                mask_slice = mask_vol[:, :, slice_idx]
                fg_ratio = np.mean(mask_slice > 0.5)
                if fg_ratio >= self.fg_min_ratio:
                    fg_list.append(j)
                    total_fg += 1
                else:
                    bg_list.append(j)
                    total_bg += 1

            if len(fg_list) == 0:
                bg_list = list(range(min(VOLUME_SLICES, max(0, depth - VOLUME_START_AT))))

            self.fg_slices[case_id] = fg_list
            self.bg_slices[case_id] = bg_list

        if self.debug_mode:
            total = max(1, total_fg + total_bg)
            print(f"[FG precompute] total FG slices: {total_fg}")
            print(f"[FG precompute] total BG slices: {total_bg}")
            print(f"[FG precompute] FG ratio: {total_fg / total:.3f}")

    def _select_slices(self, case_id, num_slices=VOLUME_SLICES):
        if not self.class_balancing or case_id not in self.fg_slices:
            return list(range(num_slices))

        fg_list = self.fg_slices.get(case_id, [])
        bg_list = self.bg_slices.get(case_id, [])

        if len(fg_list) == 0:
            return list(range(min(num_slices, len(bg_list))))

        n_fg = int(num_slices * self.fg_fraction)
        n_fg = min(n_fg, len(fg_list))
        n_bg = num_slices - n_fg

        chosen_fg = list(np.random.choice(fg_list, n_fg, replace=(n_fg > len(fg_list))))
        chosen_bg = []
        if len(bg_list) > 0 and n_bg > 0:
            chosen_bg = list(np.random.choice(bg_list, min(n_bg, len(bg_list)),
                                              replace=(n_bg > len(bg_list))))

        selected = chosen_fg + chosen_bg
        if len(selected) < num_slices:
            extra = list(range(VOLUME_SLICES))
            selected += list(np.random.choice(extra, num_slices - len(selected), replace=False))

        return selected[:num_slices]

    # ---------------- 3D rotation ala paper (axial/sagittal/coronal) ----------------
    def _apply_random_3d_rotation(self, ct_vol, mask_vol):
        """
        Rotasi 3D volume:
        - axis ∈ {axial, sagittal, coronal}
        - angle ∈ {-5, -3, 3, 5, 1, -1}
        """
        # Sudut rotasi yang dapat dipilih
        angle_choices = [1, 3, 5, -1, -3, -5]  # Sudut rotasi yang lebih halus
        angle = float(np.random.choice(angle_choices))

        # Pilih sumbu rotasi secara acak
        axis_choice = np.random.choice(['axial', 'sagittal', 'coronal'])
        
        # ct_vol shape: (H, W, D)
        if axis_choice == 'axial':
            # Rotasi pada sumbu H-W (horizontal-vertical)
            axes = (0, 1)
        elif axis_choice == 'sagittal':
            # Rotasi pada sumbu W-D (horizontal-depth)
            axes = (1, 2)
        else:  # coronal
            # Rotasi pada sumbu H-D (height-depth)
            axes = (0, 2)

        ct_rot  = rotate3d(ct_vol, angle=angle, axes=axes,
                        reshape=False, order=1,
                        mode='constant', cval=0.0)
        mask_rot = rotate3d(mask_vol, angle=angle, axes=axes,
                            reshape=False, order=0,
                            mode='constant', cval=0.0)

        if self.debug_mode:
            print(f"[3D ROT] axis={axis_choice}, angle={angle}")

        return ct_rot, mask_rot

    # ---------------- utilities lainnya ----------------
    def __len__(self):
        return int(np.floor(len(self.list_IDs) / self.batch_size))

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def normalize_ct(self, volume):
        WINDOW_LEVEL = 40
        WINDOW_WIDTH = 400
        min_val = WINDOW_LEVEL - WINDOW_WIDTH / 2.0
        max_val = WINDOW_LEVEL + WINDOW_WIDTH / 2.0
        volume_clipped = np.clip(volume, min_val, max_val)
        volume_normalized = (volume_clipped - min_val) / (max_val - min_val)
        return np.clip(volume_normalized, 0.0, 1.0)

    def _apply_simple_augmentation(self, img_slice, mask_slice):
        # Rotasi kecil (<= 2 derajat)
        if np.random.rand() < 0.25:
            angle = np.random.uniform(-2, 2)
            img_slice = rotate(img_slice, angle, mode='constant', cval=0, order=1, preserve_range=True)
            mask_slice = rotate(mask_slice, angle, mode='constant', cval=0, order=0, preserve_range=True)

        # Translasi kecil (max 3 piksel)
        if np.random.rand() < 0.2:
            shift_x = np.random.randint(-3, 3)
            shift_y = np.random.randint(-3, 3)
            M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            img_slice = cv2.warpAffine(img_slice, M, self.dim, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            mask_slice = cv2.warpAffine(mask_slice, M, self.dim, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)

        # Sedikit noise (±2 HU setelah normalisasi)
        if np.random.rand() < 0.15:
            noise = np.random.normal(0, 0.01, img_slice.shape).astype(np.float32)
            img_slice = img_slice + noise

        # Sedikit brightness/contrast (sangat kecil!)
        if np.random.rand() < 0.2:
            img_slice = img_slice * np.random.uniform(0.95, 1.05)
            img_slice = img_slice + np.random.uniform(-0.02, 0.02)

        return img_slice, mask_slice


    def _apply_mixup(self, X, y, alpha=0.2):
        if self.mixup_alpha > 0:
            alpha = self.mixup_alpha
        batch_size = X.shape[0]
        idx = np.random.permutation(batch_size)
        X2 = X[idx]
        y2 = y[idx]
        lam = np.random.beta(alpha, alpha, batch_size).astype(np.float32)
        lam = lam.reshape(-1, 1, 1, 1)
        X_mix = lam * X + (1.0 - lam) * X2
        y_mix = lam * y + (1.0 - lam) * y2
        return X_mix, y_mix

    def _apply_cutmix(self, X, y, beta=1.0):
        batch_size, H, W, C = X.shape
        for i in range(batch_size):
            if np.random.rand() < self.cutmix_prob:
                j = np.random.randint(batch_size)
                lam = np.random.beta(beta, beta)
                cut_ratio = np.sqrt(1.0 - lam)
                cut_w = int(W * cut_ratio)
                cut_h = int(H * cut_ratio)
                cx = np.random.randint(W)
                cy = np.random.randint(H)
                x1 = max(0, cx - cut_w // 2)
                y1 = max(0, cy - cut_h // 2)
                x2 = min(W, cx + cut_w // 2)
                y2 = min(H, cy + cut_h // 2)
                X[i, y1:y2, x1:x2, :] = X[j, y1:y2, x1:x2, :]
                y[i, y1:y2, x1:x2, :] = y[j, y1:y2, x1:x2, :]
        return X, y

    def __getitem__(self, index):
        indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch_ids = [self.list_IDs[k] for k in indexes]
        X, y = self.__data_generation(batch_ids)

        if self.augment and self.mixup_alpha > 0 and np.random.rand() < 0.5:
            X, y = self._apply_mixup(X, y)
        if self.augment and self.cutmix_prob > 0 and np.random.rand() < self.cutmix_prob:
            X, y = self._apply_cutmix(X, y)

        return X, y

    def __data_generation(self, batch_ids):
        X = np.zeros(
            (self.batch_size * VOLUME_SLICES, *self.progressive_size, self.n_channels),
            dtype=np.float32
        )
        y = np.zeros(
            (self.batch_size * VOLUME_SLICES, *self.progressive_size, 1),
            dtype=np.float32
        )

        slice_counter = 0
        mirror_cases = ['0522c0555', '0522c0328', '0522c0576']

        for case_id in batch_ids:
            case_dir = os.path.join(TRAIN_DATASET_PATH, case_id)

            ct_path = find_nifti(os.path.join(case_dir, 'img'))
            sm_path = find_nifti(os.path.join(case_dir, 'Mandible'))

            ct_vol = nib.load(ct_path).get_fdata().astype(np.float32)
            mask_vol = nib.load(sm_path).get_fdata().astype(np.float32)
            depth = ct_vol.shape[2]

            # 3D rotation di level volume (inspirasi lvl 1 paper)
            if self.use_3d_rotation and np.random.rand() < self.rotation3d_prob:
                ct_vol, mask_vol = self._apply_random_3d_rotation(ct_vol, mask_vol)

            selected_slices = self._select_slices(case_id)

            for j in selected_slices:
                slice_idx = j + VOLUME_START_AT
                if slice_idx >= depth:
                    continue

                img_slice = ct_vol[:, :, slice_idx]
                mask_slice = mask_vol[:, :, slice_idx]

                img_slice = cv2.resize(img_slice, self.progressive_size).astype(np.float32)
                mask_slice = cv2.resize(
                    mask_slice,
                    self.progressive_size,
                    interpolation=cv2.INTER_NEAREST
                ).astype(np.float32)

                if case_id in mirror_cases:
                    img_slice = cv2.flip(img_slice, 1)
                    mask_slice = cv2.flip(mask_slice, 1)

                
                img_slice = self.normalize_ct(img_slice)

                # slice-level augmentation
                if self.augment and np.random.rand() < self.augment_prob:
                    img_slice, mask_slice = self._apply_simple_augmentation(img_slice, mask_slice)


                # normalisasi ulang setelah augment
                img_slice = np.clip(img_slice, 0, 1)

                X[slice_counter, :, :, 0] = img_slice
                y[slice_counter, :, :, 0] = mask_slice
                slice_counter += 1

            del ct_vol
            del mask_vol

        X = X[:slice_counter]
        y = y[:slice_counter]

        # Binarisasi label
        y[y == 2] = 1
        y[y == 4] = 3
        y = (y > 0.5).astype(np.float32)

        return X, y


# -------------------------------------------------------------------
# Helper untuk membuat generator train/val
# -------------------------------------------------------------------
def create_generator(list_IDs, phase='train', use_simple_aug=True, **kwargs):
    """
    phase = 'train' atau 'val'
    """
    if phase == 'train':
        return DataGenerator(
            list_IDs,
            dim=(IMG_SIZE, IMG_SIZE),
            batch_size=1,
            shuffle=True,
            augment=True,
            augment_prob=0.35,
            advanced_aug=False if use_simple_aug else True,
            mixup_alpha=0.0,
            cutmix_prob=0.0,
            use_3d_rotation=True,      # 3D rotation ON
            rotation3d_prob=0.3,      # bisa kamu naikkan ke 0.5 kalau stabil
            class_balancing=True,
            use_simple_aug=use_simple_aug,
            debug_mode=False,
            **kwargs
        )
    else:
        return DataGenerator(
            list_IDs,
            dim=(IMG_SIZE, IMG_SIZE),
            batch_size=1,
            shuffle=False,
            augment=False,
            use_3d_rotation=False,
            class_balancing=False,
            use_simple_aug=True,
            debug_mode=False,
            **kwargs
        )
