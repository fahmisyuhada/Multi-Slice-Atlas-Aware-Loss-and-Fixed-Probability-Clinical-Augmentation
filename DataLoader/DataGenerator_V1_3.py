import os
import cv2
import numpy as np
import nibabel as nib
from skimage.transform import rotate
import albumentations as A
import tensorflow as tf
from tensorflow import keras
from scipy.ndimage import rotate as rotate3d, distance_transform_edt
import gc

# Konfigurasi global
VOLUME_SLICES   = 128
VOLUME_START_AT = 60
IMG_SIZE        = 128
TRAIN_DATASET_PATH = './nii_pddca_reslice_512_512_256/'

# -------------------------------------------------------------------
# Helper kecil
# -------------------------------------------------------------------
def find_nifti(base_path_without_ext):
    """Mencari file NIfTI dengan nama dasar tertentu."""
    for ext in ['.nii', '.nii.gz']:
        p = base_path_without_ext + ext
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"NIfTI file not found for base path: {base_path_without_ext}")

# -------------------------------------------------------------------
# Albumentations 2D slice-level
# -------------------------------------------------------------------
def get_medical_augmentations(p=0.25, advanced_mode=True):
    """Augmentasi slice 2D (1 channel) untuk CT/MRI."""
    if not advanced_mode:
        return A.Compose([
            A.RandomBrightnessContrast(
                brightness_limit=0.1, contrast_limit=0.1, brightness_by_max=True, p=p
            ),
            A.RandomGamma(gamma_limit=(90, 110), p=p * 0.5),
            A.GaussNoise(var_limit=(10.0, 50.0), p=p * 0.3),
            A.GaussianBlur(blur_limit=(3, 3), sigma_limit=0.5, p=p * 0.2),
            A.Rotate(limit=3, border_mode=cv2.BORDER_CONSTANT, p=p * 0.8, interpolation=cv2.INTER_LINEAR),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=2, border_mode=cv2.BORDER_CONSTANT, p=p * 0.7, interpolation=cv2.INTER_LINEAR)
        ], additional_targets={'mask': 'mask'})
    else:
        return A.Compose([
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, brightness_by_max=True),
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
                shift_limit=0.08, scale_limit=0.08, rotate_limit=5,
                border_mode=cv2.BORDER_CONSTANT, p=0.4, interpolation=cv2.INTER_LINEAR
            )
        ], additional_targets={'mask': 'mask'})

# -------------------------------------------------------------------
# DataGenerator UPGRADED untuk Dice 0.9 (FULLY FIXED)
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
        # UPGRADE PARAMETERS
        use_distance_map=True,
        focal_gamma=2.0,
        smart_sampling=True,
        use_3d_context=True,
        edge_aug_prob=0.4,
        return_weights=False,
    ):
        self.list_IDs = list_IDs
        self.dim = dim
        self.batch_size = batch_size
        self.n_channels = n_channels
        self.shuffle = shuffle
        self.augment = augment
        self.augment_prob = augment_prob
        self.advanced_aug = advanced_aug
        self.mixup_alpha = mixup_alpha
        self.cutmix_prob = cutmix_prob
        self.use_3d_rotation = use_3d_rotation
        self.rotation3d_prob = rotation3d_prob
        self.class_balancing = class_balancing
        self.progressive_size = progressive_size or dim
        self.debug_mode = debug_mode
        self.use_simple_aug = use_simple_aug
        self.fg_min_ratio = fg_min_ratio
        self.fg_fraction = fg_fraction
        
        # UPGRADE
        self.use_distance_map = use_distance_map
        self.focal_gamma = focal_gamma
        self.smart_sampling = smart_sampling
        self.use_3d_context = use_3d_context
        self.edge_aug_prob = edge_aug_prob
        self.return_weights = return_weights

        # FG/BG slice index
        self.fg_slices = {}
        self.bg_slices = {}

        # Albumentations
        if augment and not use_simple_aug:
            self.transform = get_medical_augmentations(p=augment_prob, advanced_mode=advanced_aug)
        else:
            self.transform = None

        if self.class_balancing:
            self._precompute_fg_slices()

        self.on_epoch_end()
        print("Enhanced DataGenerator initialized")
        print(f"  Distance map: {use_distance_map}, Smart sampling: {smart_sampling}, Weights: {return_weights}")

    def _precompute_fg_slices(self):
        total_fg = total_bg = 0
        for case_id in self.list_IDs:
            case_dir = os.path.join(TRAIN_DATASET_PATH, case_id)
            sm_path_base = os.path.join(case_dir, 'Mandible')
            try:
                mask_path = find_nifti(sm_path_base)
            except FileNotFoundError:
                continue

            mask_vol = nib.load(mask_path).get_fdata().astype(np.float32)
            depth = mask_vol.shape[2]

            fg_list = bg_list = []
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

            self.fg_slices[case_id] = fg_list
            self.bg_slices[case_id] = bg_list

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
        chosen_bg = list(np.random.choice(bg_list, min(n_bg, len(bg_list)), replace=(n_bg > len(bg_list))))

        selected = chosen_fg + chosen_bg
        if len(selected) < num_slices:
            extra = list(range(VOLUME_SLICES))
            selected += list(np.random.choice(extra, num_slices - len(selected), replace=False))

        return selected[:num_slices]

    def _smart_slice_selection(self, case_id, num_slices=VOLUME_SLICES):
        """Smart FG + boundary + hard negatives"""
        if not self.smart_sampling or case_id not in self.fg_slices:
            return self._select_slices(case_id, num_slices)

        fg_list = self.fg_slices.get(case_id, [])
        bg_list = self.bg_slices.get(case_id, [])
        
        # Boundary slices
        boundary_slices = []
        for fg_idx in fg_list:
            boundary_slices.extend([max(0,fg_idx-1), fg_idx, min(VOLUME_SLICES-1,fg_idx+1)])
        boundary_slices = list(set(boundary_slices))
        
        n_fg = int(num_slices * 0.7)
        n_easy_bg = int(num_slices * 0.2)
        n_hard_bg = num_slices - n_fg - n_easy_bg
        
        selected = (boundary_slices[:n_fg] + 
                   np.random.choice(bg_list or range(num_slices), n_easy_bg, replace=True).tolist() +
                   np.random.choice(bg_list or range(num_slices), n_hard_bg, replace=True).tolist())
        
        return selected[:num_slices]

    def _apply_random_3d_rotation(self, ct_vol, mask_vol):
        angle_choices = [-5, -3, 3, 5]
        angle = float(np.random.choice(angle_choices))
        axis_choice = np.random.choice(['axial', 'sagittal', 'coronal'])

        if axis_choice == 'axial':
            axes = (0, 1)
        elif axis_choice == 'sagittal':
            axes = (1, 2)
        else:  # coronal
            axes = (0, 2)

        ct_rot = rotate3d(ct_vol, angle=angle, axes=axes, reshape=False, order=1, mode='constant', cval=0.0)
        mask_rot = rotate3d(mask_vol, angle=angle, axes=axes, reshape=False, order=0, mode='constant', cval=0.0)
        return ct_rot, mask_rot

    def _create_distance_map(self, mask_slice):
        fg = (mask_slice > 0.5).astype(bool)
        dist = distance_transform_edt(~fg)
        edge_weight = 1.0 / (1.0 + dist / 10.0)
        return edge_weight.astype(np.float32)

    def _apply_3d_context_aug(self, ct_vol, mask_vol):
        if not self.use_3d_context or np.random.rand() > 0.3:
            return ct_vol, mask_vol
            
        depth = ct_vol.shape[2]
        center_slice = np.random.randint(VOLUME_START_AT, min(VOLUME_START_AT+VOLUME_SLICES, depth))
        
        slices = [
            ct_vol[:,:,max(0,center_slice-1)],
            ct_vol[:,:,center_slice],
            ct_vol[:,:,min(depth-1,center_slice+1)]
        ]
        context = np.stack(slices, axis=-1)
        
        blend_factor = 0.25
        ct_vol[:,:,center_slice] = (1-blend_factor) * ct_vol[:,:,center_slice] + \
                                   blend_factor * np.mean(context, axis=-1)
        return ct_vol, mask_vol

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
        if np.random.rand() < 0.5:
            alpha = 1.0 + np.random.uniform(-0.05, 0.05)
            beta = np.random.uniform(-5, 5)
            img_slice = alpha * img_slice + beta

        if np.random.rand() < 0.3:
            angle = np.random.uniform(-2, 2)
            img_slice = rotate(img_slice, angle, mode='constant', cval=0, preserve_range=True)
            mask_slice = rotate(mask_slice, angle, mode='constant', cval=0, order=0, preserve_range=True)
        
        if np.random.rand() < 0.2:
            shift_x = np.random.randint(-3, 3)
            shift_y = np.random.randint(-3, 3)
            M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            img_slice = cv2.warpAffine(img_slice, M, self.dim, flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask_slice = cv2.warpAffine(mask_slice, M, self.dim, flags=cv2.INTER_NEAREST,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if np.random.rand() < 0.2:
            noise = np.random.normal(0, 2, img_slice.shape).astype(np.float32)
            img_slice = img_slice + noise

        return img_slice, mask_slice

    def __getitem__(self, index):
        """FIXED: Handle return_weights correctly"""
        indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch_ids = [self.list_IDs[k] for k in indexes]
        
        if self.return_weights:
            X, y, w = self.__data_generation(batch_ids)
            return (X, y, w)
        else:
            X, y = self.__data_generation(batch_ids)
            return X, y

    def __data_generation(self, batch_ids):
        """FIXED: Conditional return based on return_weights"""
        max_slices = self.batch_size * VOLUME_SLICES
        
        if self.return_weights:
            X = np.zeros((max_slices, *self.progressive_size, self.n_channels), dtype=np.float32)
            y = np.zeros((max_slices, *self.progressive_size, 1), dtype=np.float32)
            w = np.zeros((max_slices, *self.progressive_size, 1), dtype=np.float32)
        else:
            X = np.zeros((max_slices, *self.progressive_size, self.n_channels), dtype=np.float32)
            y = np.zeros((max_slices, *self.progressive_size, 1), dtype=np.float32)

        slice_counter = 0
        mirror_cases = ['0522c0555', '0522c0328', '0522c0576']

        for case_id in batch_ids:
            case_dir = os.path.join(TRAIN_DATASET_PATH, case_id)
            ct_path = find_nifti(os.path.join(case_dir, 'img'))
            sm_path = find_nifti(os.path.join(case_dir, 'Mandible'))

            ct_vol = nib.load(ct_path).get_fdata().astype(np.float32)
            mask_vol = nib.load(sm_path).get_fdata().astype(np.float32)
            depth = ct_vol.shape[2]

            # 3D rotation
            if self.use_3d_rotation and np.random.rand() < self.rotation3d_prob:
                ct_vol, mask_vol = self._apply_random_3d_rotation(ct_vol, mask_vol)

            # 3D context aug
            if self.augment and self.use_3d_context:
                ct_vol, mask_vol = self._apply_3d_context_aug(ct_vol, mask_vol)

            # Smart slice selection
            selected_slices = (self._smart_slice_selection(case_id) if self.smart_sampling 
                             else self._select_slices(case_id))

            for j in selected_slices:
                slice_idx = j + VOLUME_START_AT
                if slice_idx >= depth:
                    continue

                img_slice = ct_vol[:, :, slice_idx]
                mask_slice = mask_vol[:, :, slice_idx]

                img_slice = cv2.resize(img_slice, self.progressive_size).astype(np.float32)
                mask_slice = cv2.resize(mask_slice, self.progressive_size, interpolation=cv2.INTER_NEAREST).astype(np.float32)

                if case_id in mirror_cases:
                    img_slice = cv2.flip(img_slice, 1)
                    mask_slice = cv2.flip(mask_slice, 1)

                # EDGE AUGMENTATION
                if self.augment and np.random.rand() < self.edge_aug_prob:
                    edges = cv2.Canny((img_slice*255).astype(np.uint8), 50, 150)
                    img_slice += 0.1 * edges.astype(np.float32) / 255.0

                # SLICE-LEVEL AUGMENTATION (FIXED INDENTATION)
                if self.augment and np.random.rand() < self.augment_prob:
                    if self.use_simple_aug:
                        img_slice, mask_slice = self._apply_simple_augmentation(img_slice, mask_slice)
                    elif self.transform is not None:
                        try:
                            img_min, img_max = img_slice.min(), img_slice.max()
                            if img_max > img_min:
                                img_norm = (img_slice - img_min) / (img_max - img_min)
                                img_uint8 = (img_norm * 255).astype(np.uint8)
                                mask_uint8 = mask_slice.astype(np.uint8)
                                augmented = self.transform(image=img_uint8, mask=mask_uint8)
                                img_aug = augmented['image'].astype(np.float32) / 255.0
                                mask_aug = augmented['mask'].astype(np.float32)
                                img_slice = img_aug * (img_max - img_min) + img_min
                                mask_slice = mask_aug
                        except Exception as e:
                            if self.debug_mode:
                                print(f"[AUG FAIL] {case_id} slice {j}: {e}")

                # NORMALIZE
                img_slice = self.normalize_ct(img_slice)

                X[slice_counter, :, :, 0] = img_slice
                y[slice_counter, :, :, 0] = mask_slice

                # DISTANCE MAP + FOCAL WEIGHTING
                if self.return_weights:
                    weight_map = self._create_distance_map(mask_slice)
                    focal_weight = np.power(1 - mask_slice, self.focal_gamma)
                    w[slice_counter, :, :, 0] = weight_map * focal_weight

                slice_counter += 1

            del ct_vol, mask_vol
            gc.collect()

        X = X[:slice_counter]
        y = y[:slice_counter]
        
        # Binarisasi label (SEBELUM weights)
        y[y == 2] = 1
        y[y == 4] = 3
        y = (y > 0.5).astype(np.float32)
        
        if self.return_weights:
            w = w[:slice_counter]
            return X, y, w  # 3 values untuk training
        else:
            return X, y     # 2 values untuk validation

# -------------------------------------------------------------------
# Helper untuk membuat generator
# -------------------------------------------------------------------
def create_generator(list_IDs, phase='train', use_simple_aug=True, **kwargs):
    """Optimal params untuk Dice 0.9"""
    base_kwargs = dict(
        fg_fraction=0.8,
        augment_prob=0.25,
        rotation3d_prob=0.15,
        use_distance_map=(phase=='train'),
        focal_gamma=2.0,
        smart_sampling=(phase=='train'),
        use_3d_context=(phase=='train'),
        edge_aug_prob=0.2,
        return_weights=(phase=='train')  # CRUCIAL: train=True, val=False
    )
    
    if phase == 'train':
        base_kwargs.update(dict(shuffle=True, augment=True, use_3d_rotation=True, class_balancing=True, use_simple_aug=use_simple_aug))
    else:
        base_kwargs.update(dict(shuffle=False, augment=False, use_3d_rotation=False, class_balancing=False))
    
    base_kwargs.update(kwargs)
    return DataGenerator(list_IDs, dim=(IMG_SIZE, IMG_SIZE), batch_size=1, **base_kwargs)
