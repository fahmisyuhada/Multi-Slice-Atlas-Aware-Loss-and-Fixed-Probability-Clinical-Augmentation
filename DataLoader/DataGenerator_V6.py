import os
import cv2
import gc
import numpy as np
import nibabel as nib
from skimage.transform import rotate
import keras
from typing import List, Tuple, Dict, Optional
import warnings
import random

# Konstanta
VOLUME_SLICES = 128
VOLUME_START_AT = 60
TRAIN_DATASET_PATH = './nii_pddca_reslice_512_512_256/'
IMG_SIZE = 128

class DataGenerator(keras.utils.Sequence):
    """
    DataGenerator untuk segmentasi 3D dengan augmentasi canggih.
    
    Kontribusi Utama Q1: Windowing Augmentation Strategy untuk Bone Segmentation
    - Multiple bone window presets dengan variasi WW/WL
    - Adaptive windowing based on image statistics
    - Combined dengan rotasi 3D multi-plane (±3°, ±5°, ±8°)
    
    Args:
        list_IDs: List of (case_id, mode) tuples
        dim: Output dimensions (H, W)
        batch_size: Batch size
        n_channels: Number of input channels
        shuffle: Shuffle data each epoch
        purpose: 'train' or 'valid'
        rotation_prob: Probability of applying rotation augmentation
        window_prob: Probability of applying windowing augmentation
        adaptive_windowing: Use adaptive windowing based on image statistics
        research_mode: Track augmentation statistics for paper
        seed: Random seed for reproducibility
    """
    
    def __init__(self, 
                 list_IDs: List[Tuple[str, str]], 
                 dim: Tuple[int, int] = (IMG_SIZE, IMG_SIZE),
                 batch_size: int = 1, 
                 n_channels: int = 1,
                 shuffle: bool = True, 
                 purpose: str = 'train',
                 rotation_prob: float = 0.7,
                 window_prob: float = 0.6,
                 adaptive_windowing: bool = True,
                 research_mode: bool = True,
                 seed: Optional[int] = 42):
        
        super().__init__()
        
        # Set seed untuk reproducibility
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
            
        self.dim = dim
        self.batch_size = batch_size
        self.list_IDs = list_IDs
        self.n_channels = n_channels
        self.shuffle = shuffle
        self.purpose = purpose
        self.rotation_prob = rotation_prob
        self.window_prob = window_prob
        self.adaptive_windowing = adaptive_windowing
        self.research_mode = research_mode
        
        # Validasi
        if purpose not in ['train', 'valid']:
            warnings.warn(f"Purpose '{purpose}' tidak dikenal, menggunakan 'train'")
            self.purpose = 'train'
            
        # ID yang perlu di-flip
        self.flip_ids = {'0522c0555', '0522c0328', '0522c0576'}
        
        # Windowing presets untuk augmentasi
        # KONTRIBUSI Q1: Multiple bone window strategies
        self.window_presets = {
            # Standard bone window (klasik)
            'bone_standard': {'ww': 1800, 'wl': 400},
            
            # Wide bone window (melihat struktur tulang besar)
            'bone_wide': {'ww': 2000, 'wl': 500},
            
            # Narrow bone window (detail trabekular)
            'bone_narrow': {'ww': 1500, 'wl': 300},
            
            # Soft tissue window (sebagai contrast)
            'soft_tissue': {'ww': 400, 'wl': 50},
            
            # Custom variations
            'custom1': {'ww': 2200, 'wl': 600},
            'custom2': {'ww': 1600, 'wl': 350},
            
            # No windowing (original)
            'none': {'ww': None, 'wl': None}
        }
        
        # Daftar bone-related windows untuk random selection
        self.bone_windows = ['bone_standard', 'bone_wide', 'bone_narrow', 'custom1', 'custom2']
        
        # RESEARCH TRACKING (untuk paper)
        if research_mode:
            self.augmentation_stats = {
                'total_batches': 0,
                'total_samples': 0,
                'rotation_applied': 0,
                'windowing_applied': 0,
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
                'rotation_planes': []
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
            }
        }
        
        # Cleanup
        del img_raw, seg_raw
        gc.collect()
    
    # ======================= AUGMENTATION METHODS =======================
    
    def apply_bone_windowing(self, 
                            volume: np.ndarray, 
                            window_type: str = 'random') -> np.ndarray:
        """
        KONTRIBUSI Q1: Apply bone windowing dengan multiple strategies
        
        Args:
            volume: Normalized volume [0, 1]
            window_type: Type of window to apply ('random', 'adaptive', or specific preset)
            
        Returns:
            Windowed volume [0, 1]
        """
        if window_type == 'none':
            return volume
            
        # Pilih preset windowing
        if window_type == 'random':
            # Random selection dari bone-related windows
            selected = random.choice(self.bone_windows)
            preset = self.window_presets[selected]
            
            if self.research_mode and selected in self.augmentation_stats['window_types']:
                self.augmentation_stats['window_types'][selected] += 1
                
        elif window_type == 'adaptive':
            # ADAPTIVE WINDOWING: Berdasarkan statistics image
            return self._apply_adaptive_windowing(volume)
            
        else:
            # Specific preset
            if window_type in self.window_presets:
                preset = self.window_presets[window_type]
                
                if self.research_mode and window_type in self.augmentation_stats['window_types']:
                    self.augmentation_stats['window_types'][window_type] += 1
            else:
                # Fallback to standard bone window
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
        
        Ini adalah kontribusi methodological untuk paper Q1
        """
        # Calculate image statistics
        mean_val = np.mean(volume)
        std_val = np.std(volume)
        min_val = np.min(volume)
        max_val = np.max(volume)
        
        # Strategy 1: Adjust based on intensity distribution
        if std_val < 0.1:  # Low contrast
            # Use wider window to enhance contrast
            ww = random.uniform(2000, 2500)
            wl = random.uniform(300, 500)
        elif mean_val > 0.7:  # Bright image
            # Shift window to lower values
            ww = random.uniform(1500, 1800)
            wl = random.uniform(200, 400)
        elif mean_val < 0.3:  # Dark image
            # Shift window to higher values
            ww = random.uniform(1800, 2200)
            wl = random.uniform(400, 600)
        else:
            # Default bone window with small random variations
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
            # Rotate each axial slice
            rotated_vol = np.array([self._rotate_slice(slice, angle) 
                                   for slice in volume])
            rotated_mask = np.array([self._rotate_slice(slice, angle) 
                                    for slice in mask])
            
        elif plane == 'sagittal':
            # Rotate sagittal planes
            rotated_vol = np.zeros_like(volume)
            rotated_mask = np.zeros_like(mask)
            for h in range(volume.shape[1]):
                rotated_vol[:, h, :] = self._rotate_slice(volume[:, h, :], angle)
                rotated_mask[:, h, :] = self._rotate_slice(mask[:, h, :], angle)
                
        elif plane == 'coronal':
            # Rotate coronal planes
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
        Main data generation dengan augmentasi canggih
        """
        S = VOLUME_SLICES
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
            
            # 1. WINDOWING AUGMENTATION (KONTRIBUSI Q1)
            if self.purpose == 'train' and random.random() < self.window_prob:
                if self.adaptive_windowing and random.random() < 0.3:
                    # 30% chance untuk adaptive windowing
                    img_vol = self.apply_bone_windowing(img_vol, window_type='adaptive')
                else:
                    # Random bone window
                    img_vol = self.apply_bone_windowing(img_vol, window_type='random')
                
                if self.research_mode:
                    self.augmentation_stats['windowing_applied'] += 1
            
            # 2. ROTATION AUGMENTATION
            if self.purpose == 'train' and random.random() < self.rotation_prob:
                if mode in self.rotation_modes:
                    mode_info = self.rotation_modes[mode]
                    img_vol, seg_vol = self.apply_3d_rotation(
                        img_vol, seg_vol,
                        mode_info['plane'],
                        mode_info['angle']
                    )
                    
                    if self.research_mode:
                        self.augmentation_stats['rotation_applied'] += 1
            
            # ========== VALIDATION ==========
            
            # Ensure valid range [0, 1]
            img_min, img_max = np.min(img_vol), np.max(img_vol)
            if img_max > img_min:
                img_vol = (img_vol - img_min) / (img_max - img_min)
            
            # Check for NaN/Inf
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
        
        # Final processing
        Y = np.expand_dims(y, axis=-1).astype(np.float32)
        
        return X, Y
    
    def on_epoch_end(self):
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle:
            np.random.shuffle(self.indexes)
    
    # ======================= RESEARCH METHODS =======================
    
    def get_augmentation_statistics(self) -> Dict:
        """
        Get detailed augmentation statistics untuk paper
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
        
        # Overall percentages
        if stats['total_batches'] > 0:
            stats['windowing_pct'] = (stats['windowing_applied'] / 
                                     stats['total_batches'] * 100)
            stats['rotation_pct'] = (stats['rotation_applied'] / 
                                    stats['total_batches'] * 100)
        
        return stats
    
    def get_window_presets_info(self) -> Dict:
        """
        Get information about window presets untuk methodology section
        """
        return {
            'presets': self.window_presets,
            'adaptive_windowing': self.adaptive_windowing,
            'window_probability': self.window_prob,
            'description': 'Multiple bone window strategies for CT image augmentation'
        }
    
    def generate_methodology_text(self) -> str:
        """
        Generate text untuk methodology section paper
        """
        stats = self.get_augmentation_statistics()
        
        methodology = """
## Data Augmentation Strategy

### Windowing Augmentation (Bone-Specific)
For CT bone segmentation, we developed a specialized windowing augmentation strategy:
1. **Standard Bone Window**: WW=1800, WL=400 (clinical standard)
2. **Wide Bone Window**: WW=2000, WL=500 (for large bone structures)
3. **Narrow Bone Window**: WW=1500, WL=300 (for trabecular detail)
4. **Adaptive Windowing**: Automatically adjusts WW/WL based on image statistics
5. **Soft Tissue Window**: WW=400, WL=50 (for contrast enhancement)

### Rotation Augmentation
3D rotations applied in three anatomical planes:
- **Axial Plane**: ±3°, ±5°, ±8°
- **Sagittal Plane**: ±3°, ±5°, ±8°
- **Coronal Plane**: ±3°, ±5°, ±8°

### Implementation Details
- Windowing probability: {window_prob:.1%}
- Rotation probability: {rotation_prob:.1%}
- Adaptive windowing: {adaptive}
- Batch size: {batch_size}
- Image size: {img_size}
        """.format(
            window_prob=self.window_prob,
            rotation_prob=self.rotation_prob,
            adaptive='Enabled' if self.adaptive_windowing else 'Disabled',
            batch_size=self.batch_size,
            img_size=self.dim
        )
        
        return methodology
    
    def save_augmentation_report(self, filename: str = "augmentation_report.txt"):
        """
        Save augmentation report untuk supplementary materials
        """
        stats = self.get_augmentation_statistics()
        
        with open(filename, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("AUGMENTATION STRATEGY REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("WINDOWING STRATEGIES (Bone-Specific):\n")
            f.write("-" * 40 + "\n")
            for name, params in self.window_presets.items():
                if params['ww'] is not None:
                    f.write(f"{name}: WW={params['ww']}, WL={params['wl']}\n")
                else:
                    f.write(f"{name}: No windowing\n")
            
            f.write(f"\nAdaptive windowing: {'ENABLED' if self.adaptive_windowing else 'DISABLED'}\n")
            f.write(f"Windowing probability: {self.window_prob:.1%}\n\n")
            
            f.write("ROTATION ANGLES:\n")
            f.write("-" * 40 + "\n")
            f.write("Axial: ±3°, ±5°, ±8°\n")
            f.write("Sagittal: ±3°, ±5°, ±8°\n")
            f.write("Coronal: ±3°, ±5°, ±8°\n")
            f.write(f"Rotation probability: {self.rotation_prob:.1%}\n\n")
            
            f.write("STATISTICS:\n")
            f.write("-" * 40 + "\n")
            if stats:
                f.write(f"Total samples augmented: {stats.get('total_samples', 0)}\n")
                f.write(f"Windowing applied: {stats.get('windowing_applied', 0)} "
                       f"({stats.get('windowing_pct', 0):.1f}% of batches)\n")
                f.write(f"Rotation applied: {stats.get('rotation_applied', 0)} "
                       f"({stats.get('rotation_pct', 0):.1f}% of batches)\n")
                
                if 'window_types' in stats:
                    f.write("\nWindow type distribution:\n")
                    for wtype in self.window_presets.keys():
                        if wtype in stats['window_types']:
                            count = stats['window_types'][wtype]
                            pct_key = f'{wtype}_pct'
                            pct = stats['window_types'].get(pct_key, 0)
                            f.write(f"  {wtype}: {count} ({pct:.1f}%)\n")
        
        print(f"Augmentation report saved to {filename}")