import os
import cv2
import gc
import numpy as np
import nibabel as nib
from skimage.transform import rotate
import keras
from typing import List, Tuple, Dict, Optional, Union, Callable
import warnings
import random

# ======================= INTENSITY AUGMENTATION FUNCTIONS =======================

def augment_contrast(data_sample: np.ndarray,
                     contrast_range: Union[Tuple[float, float], Callable[[], float]] = (0.75, 1.25),
                     preserve_range: bool = True,
                     per_channel: bool = True,
                     p_per_channel: float = 1) -> np.ndarray:
    """
    Augment contrast of input data
    """
    if not per_channel:
        if callable(contrast_range):
            factor = contrast_range()
        else:
            if np.random.random() < 0.5 and contrast_range[0] < 1:
                factor = np.random.uniform(contrast_range[0], 1)
            else:
                factor = np.random.uniform(max(contrast_range[0], 1), contrast_range[1])

        for c in range(data_sample.shape[0]):
            if np.random.uniform() < p_per_channel:
                mn = data_sample[c].mean()
                if preserve_range:
                    minm = data_sample[c].min()
                    maxm = data_sample[c].max()

                data_sample[c] = (data_sample[c] - mn) * factor + mn

                if preserve_range:
                    data_sample[c][data_sample[c] < minm] = minm
                    data_sample[c][data_sample[c] > maxm] = maxm
    else:
        for c in range(data_sample.shape[0]):
            if np.random.uniform() < p_per_channel:
                if callable(contrast_range):
                    factor = contrast_range()
                else:
                    if np.random.random() < 0.5 and contrast_range[0] < 1:
                        factor = np.random.uniform(contrast_range[0], 1)
                    else:
                        factor = np.random.uniform(max(contrast_range[0], 1), contrast_range[1])

                mn = data_sample[c].mean()
                if preserve_range:
                    minm = data_sample[c].min()
                    maxm = data_sample[c].max()

                data_sample[c] = (data_sample[c] - mn) * factor + mn

                if preserve_range:
                    data_sample[c][data_sample[c] < minm] = minm
                    data_sample[c][data_sample[c] > maxm] = maxm
    return data_sample


def augment_brightness_additive(data_sample, mu:float, sigma:float , per_channel:bool=True, p_per_channel:float=1.):
    """
    Additive brightness augmentation
    """
    if not per_channel:
        rnd_nb = np.random.normal(mu, sigma)
        for c in range(data_sample.shape[0]):
            if np.random.uniform() <= p_per_channel:
                data_sample[c] += rnd_nb
    else:
        for c in range(data_sample.shape[0]):
            if np.random.uniform() <= p_per_channel:
                rnd_nb = np.random.normal(mu, sigma)
                data_sample[c] += rnd_nb
    return data_sample


def augment_brightness_multiplicative(data_sample, multiplier_range=(0.5, 2), per_channel=True):
    """
    Multiplicative brightness augmentation
    """
    if not per_channel:
        multiplier = np.random.uniform(multiplier_range[0], multiplier_range[1])
        data_sample *= multiplier
    else:
        for c in range(data_sample.shape[0]):
            multiplier = np.random.uniform(multiplier_range[0], multiplier_range[1])
            data_sample[c] *= multiplier
    return data_sample


def augment_gamma(data_sample, gamma_range=(0.5, 2), invert_image=False, epsilon=1e-7, per_channel=False,
                  retain_stats: Union[bool, Callable[[], bool]] = False):
    """
    Gamma correction augmentation
    """
    if invert_image:
        data_sample = - data_sample

    if not per_channel:
        retain_stats_here = retain_stats() if callable(retain_stats) else retain_stats
        if retain_stats_here:
            mn = data_sample.mean()
            sd = data_sample.std()
        if np.random.random() < 0.5 and gamma_range[0] < 1:
            gamma = np.random.uniform(gamma_range[0], 1)
        else:
            gamma = np.random.uniform(max(gamma_range[0], 1), gamma_range[1])
        minm = data_sample.min()
        rnge = data_sample.max() - minm
        data_sample = np.power(((data_sample - minm) / float(rnge + epsilon)), gamma) * rnge + minm
        if retain_stats_here:
            data_sample = data_sample - data_sample.mean()
            data_sample = data_sample / (data_sample.std() + 1e-8) * sd
            data_sample = data_sample + mn
    else:
        for c in range(data_sample.shape[0]):
            retain_stats_here = retain_stats() if callable(retain_stats) else retain_stats
            if retain_stats_here:
                mn = data_sample[c].mean()
                sd = data_sample[c].std()
            if np.random.random() < 0.5 and gamma_range[0] < 1:
                gamma = np.random.uniform(gamma_range[0], 1)
            else:
                gamma = np.random.uniform(max(gamma_range[0], 1), gamma_range[1])
            minm = data_sample[c].min()
            rnge = data_sample[c].max() - minm
            data_sample[c] = np.power(((data_sample[c] - minm) / float(rnge + epsilon)), gamma) * float(rnge + epsilon) + minm
            if retain_stats_here:
                data_sample[c] = data_sample[c] - data_sample[c].mean()
                data_sample[c] = data_sample[c] / (data_sample[c].std() + 1e-8) * sd
                data_sample[c] = data_sample[c] + mn
    if invert_image:
        data_sample = - data_sample
    return data_sample


# ======================= MODIFIED DATAGENERATOR CLASS =======================

class DataGenerator(keras.utils.Sequence):
    """
    DataGenerator dengan SEMUA augmentasi: Rotation + Windowing + Cropping + Intensity
    """
    
    def __init__(self, 
                 list_IDs: List[Tuple[str, str]], 
                 dim: Tuple[int, int] = (64, 64),
                 batch_size: int = 1, 
                 n_channels: int = 1,
                 shuffle: bool = True, 
                 purpose: str = 'train',
                 
                 # Spatial augmentations
                 rotation_prob: float = 0.7,
                 crop_prob: float = 0.5,
                 crop_size: Union[int, Tuple[int, int, int]] = 112,
                 crop_margins: Union[int, Tuple[int, int, int]] = (10, 10, 10),
                 crop_type: str = 'both',
                 
                 # Intensity augmentations
                 intensity_prob: float = 0.4,
                 contrast_range: Tuple[float, float] = (0.8, 1.2),
                 brightness_mu: float = 0.0,
                 brightness_sigma: float = 0.1,
                 brightness_multiplier_range: Tuple[float, float] = (0.9, 1.1),
                 gamma_range: Tuple[float, float] = (0.7, 1.3),
                 
                 # CT-specific augmentations
                 window_prob: float = 0.6,
                 adaptive_windowing: bool = True,
                 
                 # Research mode
                 research_mode: bool = True,
                 seed: Optional[int] = 42):
        
        super().__init__()
        
        # Set seed
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
            
        self.dim = dim
        self.batch_size = batch_size
        self.list_IDs = list_IDs
        self.n_channels = n_channels
        self.shuffle = shuffle
        self.purpose = purpose
        
        # Augmentation probabilities
        self.rotation_prob = rotation_prob
        self.crop_prob = crop_prob
        self.intensity_prob = intensity_prob
        self.window_prob = window_prob
        
        # Augmentation parameters
        self.adaptive_windowing = adaptive_windowing
        self.crop_size = crop_size
        self.crop_margins = crop_margins
        self.crop_type = crop_type
        
        # Intensity augmentation parameters
        self.contrast_range = contrast_range
        self.brightness_mu = brightness_mu
        self.brightness_sigma = brightness_sigma
        self.brightness_multiplier_range = brightness_multiplier_range
        self.gamma_range = gamma_range
        
        self.research_mode = research_mode
        
        # Validasi
        if purpose not in ['train', 'valid']:
            warnings.warn(f"Purpose '{purpose}' tidak dikenal, menggunakan 'train'")
            self.purpose = 'train'
            
        if crop_type not in ['random', 'center', 'both']:
            warnings.warn(f"Crop type '{crop_type}' tidak dikenal, menggunakan 'both'")
            self.crop_type = 'both'
            
        # ID yang perlu di-flip
        self.flip_ids = {'0522c0555', '0522c0328', '0522c0576'}
        
        # Windowing presets
        self.window_presets = {
            'bone_standard': {'ww': 1800, 'wl': 400},
            'bone_wide': {'ww': 2000, 'wl': 500},
            'bone_narrow': {'ww': 1500, 'wl': 300},
            'soft_tissue': {'ww': 400, 'wl': 50},
            'custom1': {'ww': 2200, 'wl': 600},
            'custom2': {'ww': 1600, 'wl': 350},
            'none': {'ww': None, 'wl': None}
        }
        
        self.bone_windows = ['bone_standard', 'bone_wide', 'bone_narrow', 'custom1', 'custom2']
        
        # RESEARCH TRACKING
        if research_mode:
            self.augmentation_stats = {
                'total_batches': 0,
                'total_samples': 0,
                'rotation_applied': 0,
                'windowing_applied': 0,
                'cropping_applied': 0,
                'intensity_applied': 0,
                'contrast_augmented': 0,
                'brightness_augmented': 0,
                'gamma_augmented': 0,
                'window_types': {
                    'bone_standard': 0,
                    'bone_wide': 0,
                    'bone_narrow': 0,
                    'soft_tissue': 0,
                    'custom1': 0,
                    'custom2': 0,
                    'none': 0,
                    'adaptive': 0
                },
                'rotation_angles': [],
                'rotation_planes': [],
                'crop_types': {
                    'random': 0,
                    'center': 0,
                    'none': 0
                },
                'crop_sizes': [],
                'original_sizes': [],
                'intensity_params': {
                    'contrast_factors': [],
                    'brightness_shifts': [],
                    'gamma_values': []
                }
            }
        
        # Rotasi modes
        self.rotation_modes = {
            'none': {'plane': None, 'angle': 0},
            'rotate-axial-3': {'plane': 'axial', 'angle': 3},
            'rotate-axial-min-3': {'plane': 'axial', 'angle': -3},
            'rotate-axial-5': {'plane': 'axial', 'angle': 5},
            'rotate-axial-min-5': {'plane': 'axial', 'angle': -5},
            'rotate-axial-8': {'plane': 'axial', 'angle': 8},
            'rotate-axial-min-8': {'plane': 'axial', 'angle': -8},
            'rotate-sagital-3': {'plane': 'sagittal', 'angle': 3},
            'rotate-sagital-min-3': {'plane': 'sagittal', 'angle': -3},
            'rotate-sagital-5': {'plane': 'sagittal', 'angle': 5},
            'rotate-sagital-min-5': {'plane': 'sagittal', 'angle': -5},
            'rotate-sagital-8': {'plane': 'sagittal', 'angle': 8},
            'rotate-sagital-min-8': {'plane': 'sagittal', 'angle': -8},
            'rotate-coronal-3': {'plane': 'coronal', 'angle': 3},
            'rotate-coronal-min-3': {'plane': 'coronal', 'angle': -3},
            'rotate-coronal-5': {'plane': 'coronal', 'angle': 5},
            'rotate-coronal-min-5': {'plane': 'coronal', 'angle': -5},
            'rotate-coronal-8': {'plane': 'coronal', 'angle': 8},
            'rotate-coronal-min-8': {'plane': 'coronal', 'angle': -8},
        }
        
        # Cache management
        self.cache = {}
        self._unique_cases = sorted({case_id for case_id, _ in list_IDs})
        
        # Convert crop_size ke tuple jika int
        if isinstance(self.crop_size, int):
            self.crop_size = (self.crop_size, self.crop_size, 128)  # VOLUME_SLICES
        
        # Convert crop_margins ke tuple jika int
        if isinstance(self.crop_margins, int):
            self.crop_margins = (self.crop_margins, self.crop_margins, self.crop_margins//2)
        
        # Initialize
        if batch_size > 0 and len(list_IDs) > 0:
            self._build_cache()
            
        self.on_epoch_end()
    
    # ======================= CACHE MANAGEMENT =======================
    
    def _build_cache(self):
        """Build cache untuk semua case unik"""
        for case_id in self._unique_cases:
            if case_id in self.cache:
                continue
                
            try:
                self._load_and_cache_case(case_id)
            except Exception as e:
                warnings.warn(f"Gagal load case {case_id}: {str(e)}")
                continue
    
    def _load_and_cache_case(self, case_id: str):
        """Load dan cache single case"""
        VOLUME_SLICES = 128
        VOLUME_START_AT = 60
        TRAIN_DATASET_PATH = './nii_pddca_reslice_512_512_256/'
        IMG_SIZE = 64
        
        case_path = os.path.join(TRAIN_DATASET_PATH, case_id)
        img_path = os.path.join(case_path, 'img.nii')
        seg_path = os.path.join(case_path, 'Mandible.nii')
        
        # Load data
        img_raw = nib.load(img_path).get_fdata().astype(np.float32)
        seg_raw = nib.load(seg_path).get_fdata().astype(np.float32)
        
        # Normalize ke [0, 1]
        img_min, img_max = np.min(img_raw), np.max(img_raw)
        if img_max > img_min:
            img_raw = (img_raw - img_min) / (img_max - img_min)
        else:
            img_raw = np.zeros_like(img_raw)
        
        # Extract dan resize slices
        img_slices = []
        seg_slices = []
        
        for j in range(VOLUME_SLICES):
            z = min(j + VOLUME_START_AT, img_raw.shape[2] - 1)
            
            img_slice = cv2.resize(img_raw[:, :, z], 
                                  (IMG_SIZE, IMG_SIZE))
            seg_slice = cv2.resize(seg_raw[:, :, z],
                                  (IMG_SIZE, IMG_SIZE),
                                  interpolation=cv2.INTER_NEAREST)
            
            img_slices.append(img_slice)
            seg_slices.append(seg_slice)
        
        # Stack slices
        img_vol = np.stack(img_slices, axis=0).astype(np.float32)
        seg_vol = np.stack(seg_slices, axis=0).astype(np.float32)
        
        # Process segmentation labels
        seg_vol[seg_vol == 2] = 1
        seg_vol[seg_vol == 4] = 3
        
        # Cache
        self.cache[case_id] = {
            'img': img_vol,
            'seg': seg_vol,
            'original_stats': {
                'mean': np.mean(img_vol),
                'std': np.std(img_vol),
                'min': np.min(img_vol),
                'max': np.max(img_vol)
            },
            'original_shape': img_vol.shape
        }
        
        # Cleanup
        del img_raw, seg_raw
        gc.collect()
    
    # ======================= AUGMENTATION METHODS =======================
    
    def apply_bone_windowing(self, 
                            volume: np.ndarray, 
                            window_type: str = 'random') -> np.ndarray:
        """
        Apply bone windowing dengan multiple strategies
        """
        if window_type == 'none':
            return volume
            
        # Pilih preset windowing
        if window_type == 'random':
            selected = random.choice(self.bone_windows)
            preset = self.window_presets[selected]
            
            if self.research_mode and selected in self.augmentation_stats['window_types']:
                self.augmentation_stats['window_types'][selected] += 1
                
        elif window_type == 'adaptive':
            return self._apply_adaptive_windowing(volume)
            
        else:
            if window_type in self.window_presets:
                preset = self.window_presets[window_type]
                
                if self.research_mode and window_type in self.augmentation_stats['window_types']:
                    self.augmentation_stats['window_types'][window_type] += 1
            else:
                preset = self.window_presets['bone_standard']
        
        # Apply windowing jika bukan 'none'
        if preset['ww'] is None:
            return volume
            
        # Convert from HU to normalized [0, 1]
        HU_MIN = -1000.0
        HU_MAX = 3000.0
        HU_RANGE = HU_MAX - HU_MIN
        
        ww_norm = preset['ww'] / HU_RANGE
        wl_norm = (preset['wl'] - HU_MIN) / HU_RANGE
        
        # Calculate window bounds
        low = wl_norm - ww_norm / 2.0
        high = wl_norm + ww_norm / 2.0
        
        # Clip to valid range
        low = np.clip(low, 0.0, 1.0)
        high = np.clip(high, 0.0, 1.0)
        
        # Apply windowing
        windowed = np.clip(volume, low, high)
        
        # Normalize within window
        if high > low:
            windowed = (windowed - low) / (high - low + 1e-8)
        
        return windowed
    
    def _apply_adaptive_windowing(self, volume: np.ndarray) -> np.ndarray:
        """
        ADAPTIVE WINDOWING: Automatically adjust WW/WL based on image statistics
        """
        # Calculate image statistics
        mean_val = np.mean(volume)
        std_val = np.std(volume)
        min_val = np.min(volume)
        max_val = np.max(volume)
        
        # Strategy 1: Adjust based on intensity distribution
        if std_val < 0.1:  # Low contrast
            ww = random.uniform(2000, 2500)
            wl = random.uniform(300, 500)
        elif mean_val > 0.7:  # Bright image
            ww = random.uniform(1500, 1800)
            wl = random.uniform(200, 400)
        elif mean_val < 0.3:  # Dark image
            ww = random.uniform(1800, 2200)
            wl = random.uniform(400, 600)
        else:
            ww = random.uniform(1700, 1900)
            wl = random.uniform(350, 450)
        
        # Convert to normalized space
        HU_MIN = -1000.0
        HU_MAX = 3000.0
        HU_RANGE = HU_MAX - HU_MIN
        
        ww_norm = ww / HU_RANGE
        wl_norm = (wl - HU_MIN) / HU_RANGE
        
        # Apply windowing
        low = wl_norm - ww_norm / 2.0
        high = wl_norm + ww_norm / 2.0
        
        low = np.clip(low, 0.0, 1.0)
        high = np.clip(high, 0.0, 1.0)
        
        windowed = np.clip(volume, low, high)
        
        if high > low:
            windowed = (windowed - low) / (high - low + 1e-8)
        
        if self.research_mode and 'adaptive' in self.augmentation_stats['window_types']:
            self.augmentation_stats['window_types']['adaptive'] += 1
        
        return windowed
    
    def apply_3d_rotation(self, 
                         volume: np.ndarray, 
                         mask: np.ndarray,
                         plane: str, 
                         angle: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply 3D rotation in specified plane
        """
        if angle == 0 or plane is None:
            return volume, mask
        
        # Track for research
        if self.research_mode:
            self.augmentation_stats['rotation_angles'].append(abs(angle))
            self.augmentation_stats['rotation_planes'].append(plane)
        
        if plane == 'axial':
            rotated_vol = np.array([self._rotate_slice(slice, angle) 
                                   for slice in volume])
            rotated_mask = np.array([self._rotate_slice(slice, angle) 
                                    for slice in mask])
            
        elif plane == 'sagittal':
            rotated_vol = np.zeros_like(volume)
            rotated_mask = np.zeros_like(mask)
            for h in range(volume.shape[1]):
                rotated_vol[:, h, :] = self._rotate_slice(volume[:, h, :], angle)
                rotated_mask[:, h, :] = self._rotate_slice(mask[:, h, :], angle)
                
        elif plane == 'coronal':
            rotated_vol = np.zeros_like(volume)
            rotated_mask = np.zeros_like(mask)
            for w in range(volume.shape[2]):
                rotated_vol[:, :, w] = self._rotate_slice(volume[:, :, w], angle)
                rotated_mask[:, :, w] = self._rotate_slice(mask[:, :, w], angle)
        
        else:
            return volume, mask
        
        return rotated_vol, rotated_mask
    
    def _rotate_slice(self, slice_data: np.ndarray, angle: float) -> np.ndarray:
        """Helper function untuk rotate 2D slice"""
        return rotate(
            slice_data,
            angle=angle,
            resize=False,
            order=1,
            mode='constant',
            cval=0.0,
            preserve_range=True
        ).astype(np.float32)
    
    # ======================= CROPPING METHODS =======================
    
    def apply_cropping(self, 
                      volume: np.ndarray, 
                      mask: np.ndarray,
                      crop_type: str = 'random') -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply cropping augmentation
        """
        if crop_type == 'both':
            crop_type = random.choice(['random', 'center'])
        
        # Track original size for research
        if self.research_mode:
            self.augmentation_stats['original_sizes'].append(volume.shape)
        
        if crop_type == 'random':
            return self._random_crop(volume, mask)
        elif crop_type == 'center':
            return self._center_crop(volume, mask)
        else:
            return volume, mask
    
    def _random_crop(self, 
                    volume: np.ndarray, 
                    mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply random crop dengan margins
        """
        d, h, w = volume.shape
        
        # Adjust crop size jika perlu
        crop_size_adj = list(self.crop_size)
        for i, (dim, csize) in enumerate(zip([d, h, w], self.crop_size)):
            if dim < csize:
                crop_size_adj[i] = dim
        
        crop_size_list = list(crop_size_adj)
        
        # Generate random crop boundaries
        lbs = []
        for i, (dim_size, crop_size_i, margin) in enumerate(zip([d, h, w], crop_size_list, self.crop_margins)):
            effective_margin = min(margin, (dim_size - crop_size_i) // 2)
            
            if dim_size - crop_size_i - effective_margin > effective_margin:
                lower_bound = np.random.randint(effective_margin, 
                                               dim_size - crop_size_i - effective_margin)
            else:
                lower_bound = (dim_size - crop_size_i) // 2
            
            lbs.append(lower_bound)
        
        # Apply crop
        cropped_vol = volume[lbs[0]:lbs[0] + crop_size_list[0],
                            lbs[1]:lbs[1] + crop_size_list[1],
                            lbs[2]:lbs[2] + crop_size_list[2]]
        
        cropped_mask = mask[lbs[0]:lbs[0] + crop_size_list[0],
                           lbs[1]:lbs[1] + crop_size_list[1],
                           lbs[2]:lbs[2] + crop_size_list[2]]
        
        # Resize kembali ke dimensi asli
        if tuple(cropped_vol.shape) != (d, h, w):
            resized_vol = np.zeros((d, h, w), dtype=np.float32)
            resized_mask = np.zeros((d, h, w), dtype=np.float32)
            
            for i in range(d):
                if i < cropped_vol.shape[0]:
                    vol_slice = cropped_vol[i, :, :] if i < cropped_vol.shape[0] else np.zeros((h, w))
                    mask_slice = cropped_mask[i, :, :] if i < cropped_mask.shape[0] else np.zeros((h, w))
                    
                    resized_vol[i] = cv2.resize(vol_slice, (w, h), interpolation=cv2.INTER_LINEAR)
                    resized_mask[i] = cv2.resize(mask_slice, (w, h), interpolation=cv2.INTER_NEAREST)
        
        # Track untuk research
        if self.research_mode:
            self.augmentation_stats['crop_types']['random'] += 1
            self.augmentation_stats['crop_sizes'].append(crop_size_list)
        
        return resized_vol, resized_mask
    
    def _center_crop(self, 
                    volume: np.ndarray, 
                    mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply center crop
        """
        d, h, w = volume.shape
        
        # Adjust crop size jika perlu
        crop_size_adj = list(self.crop_size)
        for i, (dim, csize) in enumerate(zip([d, h, w], self.crop_size)):
            if dim < csize:
                crop_size_adj[i] = dim
        
        crop_size_list = list(crop_size_adj)
        
        # Calculate center crop boundaries
        lbs = []
        for i, (dim_size, crop_size_i) in enumerate(zip([d, h, w], crop_size_list)):
            lbs.append((dim_size - crop_size_i) // 2)
        
        # Apply crop
        cropped_vol = volume[lbs[0]:lbs[0] + crop_size_list[0],
                            lbs[1]:lbs[1] + crop_size_list[1],
                            lbs[2]:lbs[2] + crop_size_list[2]]
        
        cropped_mask = mask[lbs[0]:lbs[0] + crop_size_list[0],
                           lbs[1]:lbs[1] + crop_size_list[1],
                           lbs[2]:lbs[2] + crop_size_list[2]]
        
        # Resize kembali ke dimensi asli
        if tuple(cropped_vol.shape) != (d, h, w):
            resized_vol = np.zeros((d, h, w), dtype=np.float32)
            resized_mask = np.zeros((d, h, w), dtype=np.float32)
            
            for i in range(d):
                if i < cropped_vol.shape[0]:
                    vol_slice = cropped_vol[i, :, :] if i < cropped_vol.shape[0] else np.zeros((h, w))
                    mask_slice = cropped_mask[i, :, :] if i < cropped_mask.shape[0] else np.zeros((h, w))
                    
                    resized_vol[i] = cv2.resize(vol_slice, (w, h), interpolation=cv2.INTER_LINEAR)
                    resized_mask[i] = cv2.resize(mask_slice, (w, h), interpolation=cv2.INTER_NEAREST)
        
        # Track untuk research
        if self.research_mode:
            self.augmentation_stats['crop_types']['center'] += 1
            self.augmentation_stats['crop_sizes'].append(crop_size_list)
        
        return resized_vol, resized_mask
    
    # ======================= INTENSITY AUGMENTATION METHODS =======================
    
    def _apply_intensity_augmentation(self, volume: np.ndarray) -> np.ndarray:
        """
        Apply intensity augmentations dengan probabilities terpisah
        """
        augmented = volume.copy()
        
        # Convert to [C, H, W] format untuk batchgenerators functions
        # Asumsi volume shape: [D, H, W] -> ubah ke [1, D, H, W]
        vol_for_aug = augmented[np.newaxis, ...]  # [1, D, H, W]
        
        # 1. CONTRAST AUGMENTATION (30% chance)
        if random.random() < 0.3:
            vol_for_aug = augment_contrast(
                data_sample=vol_for_aug,
                contrast_range=self.contrast_range,
                preserve_range=True,
                per_channel=False,
                p_per_channel=1.0
            )
            if self.research_mode:
                self.augmentation_stats['contrast_augmented'] += 1
                self.augmentation_stats['intensity_params']['contrast_factors'].append(
                    random.uniform(self.contrast_range[0], self.contrast_range[1])
                )
        
        # 2. BRIGHTNESS AUGMENTATION (30% chance)
        if random.random() < 0.3:
            if random.random() < 0.5:
                # Additive brightness
                vol_for_aug = augment_brightness_additive(
                    data_sample=vol_for_aug,
                    mu=self.brightness_mu,
                    sigma=self.brightness_sigma,
                    per_channel=False,
                    p_per_channel=1.0
                )
                if self.research_mode:
                    self.augmentation_stats['intensity_params']['brightness_shifts'].append(
                        np.random.normal(self.brightness_mu, self.brightness_sigma)
                    )
            else:
                # Multiplicative brightness
                vol_for_aug = augment_brightness_multiplicative(
                    data_sample=vol_for_aug,
                    multiplier_range=self.brightness_multiplier_range,
                    per_channel=False
                )
            
            if self.research_mode:
                self.augmentation_stats['brightness_augmented'] += 1
        
        # 3. GAMMA CORRECTION (20% chance)
        if random.random() < 0.2:
            vol_for_aug = augment_gamma(
                data_sample=vol_for_aug,
                gamma_range=self.gamma_range,
                invert_image=False,
                epsilon=1e-7,
                per_channel=False,
                retain_stats=True
            )
            if self.research_mode:
                self.augmentation_stats['gamma_augmented'] += 1
                self.augmentation_stats['intensity_params']['gamma_values'].append(
                    random.uniform(self.gamma_range[0], self.gamma_range[1])
                )
        
        # Kembalikan ke shape original [D, H, W]
        augmented = vol_for_aug[0]
        
        # Clip ke range yang valid
        augmented = np.clip(augmented, 0.0, 1.0)
        
        # Update intensity applied stats
        if self.research_mode and not np.array_equal(augmented, volume):
            self.augmentation_stats['intensity_applied'] += 1
        
        return augmented
    
    # ======================= MAIN DATA GENERATION =======================
    
    def __len__(self):
        return int(np.floor(len(self.list_IDs) / self.batch_size))
    
    def __getitem__(self, index):
        if index >= len(self):
            raise IndexError(f"Index {index} out of bounds")
            
        indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch_ids = [self.list_IDs[k] for k in indexes]
        X, y = self._data_generation(batch_ids)
        return X, y
    
    def _data_generation(self, batch_ids: List[Tuple[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Main data generation dengan SEMUA augmentasi termasuk intensity
        """
        S = 128  # VOLUME_SLICES
        H, W = self.dim
        
        X = np.zeros((self.batch_size * S, H, W, self.n_channels), dtype=np.float32)
        y = np.zeros((self.batch_size * S, H, W), dtype=np.float32)
        
        for b_idx, (case_id, mode) in enumerate(batch_ids):
            if case_id not in self.cache:
                continue
                
            # Get data dari cache
            cached = self.cache[case_id]
            img_vol = cached['img'].copy()
            seg_vol = cached['seg'].copy()
            
            # Apply flip untuk ID tertentu
            if case_id in self.flip_ids:
                img_vol = img_vol[:, :, ::-1]
                seg_vol = seg_vol[:, :, ::-1]
            
            # ========== AUGMENTATION PIPELINE ==========
            if self.purpose == 'train':
                # 1. CROPPING AUGMENTATION
                if random.random() < self.crop_prob:
                    img_vol, seg_vol = self.apply_cropping(
                        img_vol, seg_vol, 
                        crop_type=self.crop_type
                    )
                    
                    if self.research_mode:
                        self.augmentation_stats['cropping_applied'] += 1
                
                # 2. ROTATION AUGMENTATION
                if random.random() < self.rotation_prob:
                    if mode in self.rotation_modes:
                        mode_info = self.rotation_modes[mode]
                        img_vol, seg_vol = self.apply_3d_rotation(
                            img_vol, seg_vol,
                            mode_info['plane'],
                            mode_info['angle']
                        )
                        
                        if self.research_mode:
                            self.augmentation_stats['rotation_applied'] += 1
                
                # 3. INTENSITY AUGMENTATIONS
                if random.random() < self.intensity_prob:
                    img_vol = self._apply_intensity_augmentation(img_vol)
                
                # 4. WINDOWING AUGMENTATION
                if random.random() < self.window_prob:
                    if self.adaptive_windowing and random.random() < 0.3:
                        img_vol = self.apply_bone_windowing(img_vol, window_type='adaptive')
                    else:
                        img_vol = self.apply_bone_windowing(img_vol, window_type='random')
                    
                    if self.research_mode:
                        self.augmentation_stats['windowing_applied'] += 1
            
            # ========== POST-AUGMENTATION PROCESSING ==========
            
            # Final normalization
            img_min, img_max = np.min(img_vol), np.max(img_vol)
            if img_max > img_min:
                img_vol = (img_vol - img_min) / (img_max - img_min)
            
            # Handle numerical issues
            if np.any(np.isnan(img_vol)) or np.any(np.isinf(img_vol)):
                img_vol = np.nan_to_num(img_vol, nan=0.0, posinf=1.0, neginf=0.0)
            
            # Masukkan ke batch
            base_idx = b_idx * S
            X[base_idx:base_idx + S, :, :, 0] = img_vol
            y[base_idx:base_idx + S, :, :] = seg_vol
            
            # Update statistics
            if self.research_mode:
                self.augmentation_stats['total_samples'] += S
                self.augmentation_stats['total_batches'] += 1
        
        Y = np.expand_dims(y, axis=-1).astype(np.float32)
        return X, Y
    
    def on_epoch_end(self):
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle:
            np.random.shuffle(self.indexes)
    
    # ======================= RESEARCH METHODS =======================
    
    def get_augmentation_statistics(self) -> Dict:
        """
        Get detailed augmentation statistics termasuk intensity augmentations
        """
        if not self.research_mode:
            return {}
            
        stats = self.augmentation_stats.copy()
        
        # Hitung persentase
        total_windows = sum(stats['window_types'].values())
        if total_windows > 0:
            for window_type in list(stats['window_types'].keys()):
                count = stats['window_types'][window_type]
                stats['window_types'][f'{window_type}_pct'] = (count / total_windows * 100) if total_windows > 0 else 0
        
        # Hitung statistik rotasi
        if stats['rotation_angles']:
            stats['rotation_mean_angle'] = np.mean(stats['rotation_angles'])
            stats['rotation_std_angle'] = np.std(stats['rotation_angles'])
            stats['rotation_min_angle'] = np.min(stats['rotation_angles'])
            stats['rotation_max_angle'] = np.max(stats['rotation_angles'])
            
            # Count rotation planes
            plane_counts = {}
            for plane in stats['rotation_planes']:
                plane_counts[plane] = plane_counts.get(plane, 0) + 1
            stats['rotation_plane_distribution'] = plane_counts
        
        # Crop statistics
        if stats['crop_sizes']:
            crop_sizes_np = np.array(stats['crop_sizes'])
            stats['crop_mean_size'] = np.mean(crop_sizes_np, axis=0).tolist()
            stats['crop_std_size'] = np.std(crop_sizes_np, axis=0).tolist()
            
            # Crop type distribution
            total_crops = sum(stats['crop_types'].values())
            if total_crops > 0:
                for crop_type in list(stats['crop_types'].keys()):
                    count = stats['crop_types'][crop_type]
                    stats['crop_types'][f'{crop_type}_pct'] = (count / total_crops * 100)
        
        # Intensity statistics
        if stats['intensity_params']['contrast_factors']:
            stats['contrast_mean_factor'] = np.mean(stats['intensity_params']['contrast_factors'])
            stats['contrast_std_factor'] = np.std(stats['intensity_params']['contrast_factors'])
        
        if stats['intensity_params']['gamma_values']:
            stats['gamma_mean'] = np.mean(stats['intensity_params']['gamma_values'])
            stats['gamma_std'] = np.std(stats['intensity_params']['gamma_values'])
        
        # Overall percentages
        if stats['total_batches'] > 0:
            stats['windowing_pct'] = (stats['windowing_applied'] / stats['total_batches'] * 100)
            stats['rotation_pct'] = (stats['rotation_applied'] / stats['total_batches'] * 100)
            stats['cropping_pct'] = (stats['cropping_applied'] / stats['total_batches'] * 100)
            stats['intensity_pct'] = (stats['intensity_applied'] / stats['total_batches'] * 100)
        
        return stats
    
    def get_intensity_augmentation_info(self) -> Dict:
        """
        Get information about intensity augmentations
        """
        return {
            'intensity_probability': self.intensity_prob,
            'contrast_range': self.contrast_range,
            'brightness_mu': self.brightness_mu,
            'brightness_sigma': self.brightness_sigma,
            'brightness_multiplier_range': self.brightness_multiplier_range,
            'gamma_range': self.gamma_range,
            'description': 'Intensity-based augmentations for CT image variability'
        }
    
    