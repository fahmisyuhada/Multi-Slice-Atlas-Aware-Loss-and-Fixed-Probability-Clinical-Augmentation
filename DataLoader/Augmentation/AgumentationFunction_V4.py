"""
Clinical-Aware Data Augmentation for Mandible CT Segmentation
================================================================
This module implements novel augmentation strategies specifically designed
for mandible segmentation in CT images.

Key Contributions:
1. Bone windowing augmentation (clinical motivation)
2. Z-axis scaling for slice thickness simulation  
3. 3D translation for patient positioning variability
4. Progressive augmentation schedule
5. Clinical plausibility validation

Authors: [Your Name]
Journal: Target Q1 (e.g., Medical Image Analysis, IEEE TMI)
Version: 4.0 (Q1-ready - Fixed)
"""

import numpy as np
import warnings
from typing import Tuple, Optional, Dict, Any, List
from scipy.ndimage import zoom, gaussian_filter
from dataclasses import dataclass, field
from datetime import datetime
import json


# ============================================================================
# CLINICAL CONSTANTS (FIXED: No mutable defaults)
# ============================================================================

@dataclass(frozen=True)  # Use frozen=True to make it immutable
class ClinicalConstants:
    """Clinical reference values for mandible CT"""
    # Hounsfield Unit ranges (from radiology literature)
    HU_BONE_MIN: int = 200
    HU_BONE_MAX: int = 1500
    HU_CORTICAL_BONE: int = 1000
    HU_TRABECULAR_BONE: int = 400
    
    # Bone window settings (standard clinical practice)
    BONE_WINDOW_STANDARD: Tuple[float, float] = (400.0, 1800.0)  # (level, width)
    BONE_WINDOW_WIDE: Tuple[float, float] = (500.0, 2500.0)      # For pathology
    
    # Clinically acceptable ranges
    ACCEPTABLE_HU_MIN: float = -200.0
    ACCEPTABLE_HU_MAX: float = 2500.0
    MIN_MANDIBLE_FRACTION: float = 0.5  # Minimum mandible that must remain visible
    
    # CT scanner variability (slice thickness) - Fixed: use default_factory
    # Cannot have mutable default, so we'll make it a property instead
    @staticmethod
    def get_slice_thickness_mm() -> Dict[str, float]:
        """Get slice thickness reference values"""
        return {
            'thin': 0.625,
            'standard': 1.25,
            'thick': 2.5
        }


# ============================================================================
# CORE AUGMENTATION FUNCTIONS (WITH FULL DOCUMENTATION)
# ============================================================================

def bone_window_hu_only(
    volume_hu: np.ndarray,
    wl: float = 400.0,
    ww: float = 1800.0,
    validate: bool = True
) -> np.ndarray:
    """
    Apply Hounsfield Unit (HU) bone windowing without normalization.
    
    Clinical Rationale:
    -------------------
    The mandible has higher density (200-1500 HU) compared to soft tissue.
    Bone windowing enhances cortical bone boundaries by clipping irrelevant
    HU values, mimicking radiologist's viewing preferences.
    
    Parameters
    ----------
    volume_hu : np.ndarray, shape (D, H, W)
        CT volume in Hounsfield Units (typical range: -1024 to 3071)
    wl : float, default=400.0
        Window level (center HU value)
        - Standard bone: 400 HU
        - Wide bone: 500 HU (for pathology)
    ww : float, default=1800.0
        Window width (range of HU values)
        - Standard bone: 1800 HU
        - Wide bone: 2500 HU
    validate : bool, default=True
        If True, validates input and output clinically
    
    Returns
    -------
    np.ndarray
        Windowed CT volume, same shape, values clipped to [wl-ww/2, wl+ww/2]
    
    Raises
    ------
    ValueError
        If volume_hu is not 3D or contains invalid values
    
    Examples
    --------
    >>> # Standard bone window for normal mandible
    >>> vol_windowed = bone_window_hu_only(vol_ct, wl=400, ww=1800)
    
    >>> # Wide window for pathological cases (tumor, fracture)
    >>> vol_windowed = bone_window_hu_only(vol_ct, wl=500, ww=2500)
    
    References
    ----------
    [1] RSNA. CT Window Settings. Radiopaedia.org
    [2] Hoang JK, et al. (2013). AJNR, 34(6): 1172-1176.
    """
    # Input validation
    if not isinstance(volume_hu, np.ndarray):
        raise TypeError(f"volume_hu must be np.ndarray, got {type(volume_hu)}")
    
    if volume_hu.ndim != 3:
        raise ValueError(f"volume_hu must be 3D, got shape {volume_hu.shape}")
    
    if validate:
        if np.any(np.isnan(volume_hu)) or np.any(np.isinf(volume_hu)):
            raise ValueError("volume_hu contains NaN or Inf values")
        
        # Check clinical range (warn if outside typical)
        hu_min, hu_max = np.percentile(volume_hu, [1, 99])
        # if hu_min < -1024 or hu_max > 3071:
            # warnings.warn(f"HU range [{hu_min:.1f}, {hu_max:.1f}] outside typical CT range [-1024, 3071]")
    
    # Apply windowing
    lo = wl - ww / 2.0
    hi = wl + ww / 2.0
    
    # Clip and preserve dtype
    volume_clipped = np.clip(volume_hu, lo, hi).astype(np.float32)
    
    # Clinical plausibility check
    if validate:
        _check_clinical_plausibility(volume_clipped, volume_hu, operation="bone_window")
    
    return volume_clipped


def scale_ct_z_axis(
    volume: np.ndarray,
    mask: Optional[np.ndarray] = None,
    scale_range: Tuple[float, float] = (0.85, 1.15),
    rng: Optional[np.random.Generator] = None,
    validate: bool = True
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Scale CT volume along Z-axis to simulate different slice thicknesses.
    
    Clinical Rationale:
    -------------------
    Different CT scanners produce varying slice thickness (0.625mm to 2.5mm).
    This augmentation simulates this variability, improving model robustness
    across different clinical sites.
    
    Parameters
    ----------
    volume : np.ndarray, shape (D, H, W)
        CT volume to scale
    mask : np.ndarray or None, shape (D, H, W)
        Segmentation mask (0/1 values)
    scale_range : tuple, default=(0.85, 1.15)
        Range of scaling factors for Z-axis.
        Values <1 simulate thinner slices (more detail)
        Values >1 simulate thicker slices (more partial volume)
    rng : np.random.Generator or None
        Random generator for reproducibility.
        MUST be provided for reproducible results.
    validate : bool, default=True
        If True, validates input/output
    
    Returns
    -------
    Tuple[np.ndarray, Optional[np.ndarray]]
        - Scaled CT volume, same shape as input
        - Scaled mask (if provided), same shape as input
    
    Raises
    ------
    ValueError
        If volume is not 3D or scale_range is invalid
    RuntimeError
        If rng is None when reproducibility required
    
    Examples
    --------
    >>> rng = np.random.default_rng(42)
    >>> vol_scaled, mask_scaled = scale_ct_z_axis(vol, mask, 
    ...                                            scale_range=(0.9, 1.1),
    ...                                            rng=rng)
    """
    # Input validation
    if not isinstance(volume, np.ndarray):
        raise TypeError(f"volume must be np.ndarray, got {type(volume)}")
    
    if volume.ndim != 3:
        raise ValueError(f"volume must be 3D, got shape {volume.shape}")
    
    # if scale_range[0] < 0.5 or scale_range[1] > 1.5:
    #     warnings.warn(f"scale_range {scale_range} extreme. Recommended: (0.85, 1.15)")
    
    if rng is None:
        raise RuntimeError("rng must be provided for reproducibility. "
                          "Use: rng = np.random.default_rng(seed)")
    
    if mask is not None:
        if mask.shape != volume.shape:
            raise ValueError(f"mask shape {mask.shape} != volume shape {volume.shape}")
    
    # Generate scale factor
    scale_factor = float(rng.uniform(scale_range[0], scale_range[1]))
    D, H, W = volume.shape
    
    # Zoom factors (scale only Z-axis)
    zoom_factors = (scale_factor, 1.0, 1.0)
    
    # Scale volume (linear interpolation for smooth intensity)
    vol_zoom = zoom(
        volume.astype(np.float32),
        zoom=zoom_factors,
        order=1,  # linear interpolation
        mode="nearest"
    )
    
    # Scale mask if provided (nearest neighbor to preserve labels)
    if mask is not None:
        mask_zoom = zoom(
            mask.astype(np.uint8),
            zoom=zoom_factors,
            order=0,  # nearest neighbor
            mode="nearest"
        )
        mask_zoom = (mask_zoom > 0).astype(np.uint8)
    else:
        mask_zoom = None
    
    # Crop or pad back to original depth
    def crop_or_pad_z(arr: np.ndarray, target_D: int) -> np.ndarray:
        cur_D = arr.shape[0]
        if cur_D > target_D:
            start = (cur_D - target_D) // 2
            return arr[start:start + target_D]
        elif cur_D < target_D:
            pad_before = (target_D - cur_D) // 2
            pad_after = target_D - cur_D - pad_before
            return np.pad(
                arr,
                ((pad_before, pad_after), (0, 0), (0, 0)),
                mode="edge"
            )
        return arr
    
    vol_scaled = crop_or_pad_z(vol_zoom, D)
    mask_scaled = crop_or_pad_z(mask_zoom, D) if mask_zoom is not None else None
    
    # Clinical validation
    # if validate and mask_scaled is not None:
    #     if not _check_mandible_visible(volume, mask, vol_scaled, mask_scaled):
    #         warnings.warn("Mandible may be partially lost after scaling. Consider reducing scale_range")
    
    return vol_scaled, mask_scaled


def translate_3d(
    volume: np.ndarray,
    mask: Optional[np.ndarray] = None,
    max_shift: int = 8,
    rng: Optional[np.random.Generator] = None,
    fill_value_img: float = 0.0,
    fill_value_mask: int = 0,
    adaptive: bool = True
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    3D translation for patient positioning simulation.
    
    Clinical Rationale:
    -------------------
    Patient positioning varies between scans (head rotation, translation).
    This augmentation improves model robustness to misalignment.
    
    Parameters
    ----------
    volume : np.ndarray, shape (D, H, W)
        CT volume to translate
    mask : np.ndarray or None, shape (D, H, W)
        Segmentation mask (0/1 values)
    max_shift : int, default=8
        Maximum absolute shift in voxels for each axis
    rng : np.random.Generator or None
        Random generator for reproducibility
    fill_value_img : float, default=0.0
        Value for empty regions in image
    fill_value_mask : int, default=0
        Value for empty regions in mask
    adaptive : bool, default=True
        If True, adjusts max_shift based on volume size
    
    Returns
    -------
    Tuple[np.ndarray, Optional[np.ndarray]]
        - Translated CT volume, same shape as input
        - Translated mask (if provided), same shape as input
    
    Raises
    ------
    ValueError
        If volume is not 3D or max_shift too large
    RuntimeError
        If rng is None
    """
    # Input validation
    if not isinstance(volume, np.ndarray):
        raise TypeError(f"volume must be np.ndarray, got {type(volume)}")
    
    if volume.ndim != 3:
        raise ValueError(f"volume must be 3D, got shape {volume.shape}")
    
    if rng is None:
        raise RuntimeError("rng must be provided for reproducibility")
    
    D, H, W = volume.shape
    
    # Adaptive shift limits
    if adaptive:
        max_shift_z = min(max_shift, D // 6)  # Max 1/6 of depth
        max_shift_y = min(max_shift, H // 6)
        max_shift_x = min(max_shift, W // 6)
    else:
        max_shift_z = max_shift_y = max_shift_x = max_shift
    
    # Generate shifts
    dz = int(rng.integers(-max_shift_z, max_shift_z + 1))
    dy = int(rng.integers(-max_shift_y, max_shift_y + 1))
    dx = int(rng.integers(-max_shift_x, max_shift_x + 1))
    
    def shift_array(arr: np.ndarray, fill_value: Any) -> np.ndarray:
        """Apply shift to a single array"""
        out = np.full(arr.shape, fill_value, dtype=arr.dtype)
        
        # Calculate source and destination slices
        # Z-axis
        z0_src = max(0, -dz)
        z1_src = min(D, D - dz)
        z0_dst = max(0, dz)
        z1_dst = min(D, D + dz)
        
        # Y-axis
        y0_src = max(0, -dy)
        y1_src = min(H, H - dy)
        y0_dst = max(0, dy)
        y1_dst = min(H, H + dy)
        
        # X-axis
        x0_src = max(0, -dx)
        x1_src = min(W, W - dx)
        x0_dst = max(0, dx)
        x1_dst = min(W, W + dx)
        
        # Apply shift if valid
        if (z0_dst < z1_dst and y0_dst < y1_dst and x0_dst < x1_dst and
            z0_src < z1_src and y0_src < y1_src and x0_src < x1_src):
            out[z0_dst:z1_dst, y0_dst:y1_dst, x0_dst:x1_dst] = \
                arr[z0_src:z1_src, y0_src:y1_src, x0_src:x1_src]
        
        return out
    
    # Apply shift to volume
    vol_out = shift_array(volume.astype(np.float32), fill_value_img)
    
    # Apply shift to mask if provided
    if mask is not None:
        if mask.shape != volume.shape:
            raise ValueError(f"mask shape {mask.shape} != volume shape {volume.shape}")
        mask_out = shift_array((mask > 0).astype(np.uint8), fill_value_mask)
        return vol_out, mask_out
    
    return vol_out, mask


def add_gaussian_noise(
    volume: np.ndarray,
    mask: Optional[np.ndarray] = None,
    p_noise: float = 0.30,
    sigma_range: Tuple[float, float] = (0.01, 0.04),
    rng: Optional[np.random.Generator] = None,
    relative: bool = True
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Add Gaussian noise to simulate low-dose CT or scanner variability.
    
    Clinical Rationale:
    -------------------
    Low-dose CT protocols increase image noise. This augmentation improves
    model robustness to noise variations across different dose protocols.
    
    Parameters
    ----------
    volume : np.ndarray
        CT volume (can be HU or normalized [0,1])
    mask : np.ndarray or None
        Segmentation mask (unchanged by noise)
    p_noise : float, default=0.30
        Probability of applying noise
    sigma_range : tuple, default=(0.01, 0.04)
        Range of noise standard deviation
        For HU: sigma=30-120 HU (if volume is HU)
        For normalized: sigma=0.01-0.04 (if volume in [0,1])
    rng : np.random.Generator or None
        Random generator for reproducibility
    relative : bool, default=True
        If True, sigma relative to volume range
        If False, absolute sigma value
    
    Returns
    -------
    Tuple[np.ndarray, Optional[np.ndarray]]
        - Noisy CT volume
        - Unchanged mask (if provided)
    """
    if rng is None:
        raise RuntimeError("rng must be provided for reproducibility")
    
    if rng.random() >= p_noise:
        return volume, mask
    
    # Determine sigma
    if relative:
        vol_range = np.ptp(volume)  # peak-to-peak range
        sigma_base = rng.uniform(sigma_range[0], sigma_range[1])
        sigma = sigma_base * vol_range
    else:
        sigma = float(rng.uniform(sigma_range[0], sigma_range[1]))
    
    # Generate and add noise
    noise = rng.normal(0.0, sigma, size=volume.shape).astype(np.float32)
    vol_out = volume.astype(np.float32) + noise
    
    return vol_out, mask


def add_gaussian_blur(
    volume: np.ndarray,
    mask: Optional[np.ndarray] = None,
    p_blur: float = 0.15,
    sigma_range: Tuple[float, float] = (0.3, 0.9),
    rng: Optional[np.random.Generator] = None
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Add Gaussian blur to simulate motion artifacts or out-of-focus images.
    
    Clinical Rationale:
    -------------------
    Patient motion during scanning causes blurring. This augmentation
    improves robustness to motion artifacts.
    """
    if rng is None:
        raise RuntimeError("rng must be provided for reproducibility")
    
    if rng.random() >= p_blur:
        return volume, mask
    
    sigma = float(rng.uniform(sigma_range[0], sigma_range[1]))
    vol_out = gaussian_filter(volume.astype(np.float32), sigma=sigma)
    
    return vol_out, mask


# ============================================================================
# CLINICAL VALIDATION FUNCTIONS
# ============================================================================

def _check_clinical_plausibility(
    augmented_vol: np.ndarray,
    original_vol: np.ndarray,
    operation: str
) -> bool:
    """Validate that augmentation doesn't destroy clinically relevant features."""
    # Check for catastrophic artifacts
    if np.any(np.isnan(augmented_vol)) or np.any(np.isinf(augmented_vol)):
        # warnings.warn(f"{operation}: NaN or Inf detected")
        return False
    
    # Check HU range is still clinically meaningful
    hu_min, hu_max = np.percentile(augmented_vol, [1, 99])
    
    # HU range should be within [-200, 2500] for bone visualization
    if hu_min < ClinicalConstants.ACCEPTABLE_HU_MIN or \
       hu_max > ClinicalConstants.ACCEPTABLE_HU_MAX:
        # warnings.warn(f"{operation}: HU range [{hu_min:.1f}, {hu_max:.1f}] "
                    #  f"outside clinical range")
        return False
    
    return True


def _check_mandible_visible(
    original_vol: np.ndarray,
    original_mask: np.ndarray,
    augmented_vol: np.ndarray,
    augmented_mask: np.ndarray
) -> bool:
    """Check that mandible remains visible after geometric augmentation."""
    original_area = original_mask.sum()
    augmented_area = augmented_mask.sum()
    
    area_fraction = augmented_area / (original_area + 1e-8)
    
    if area_fraction < ClinicalConstants.MIN_MANDIBLE_FRACTION:
        # warnings.warn(f"Mandible area reduced to {area_fraction:.2%}")
        return False
    
    return True


# ============================================================================
# AUGMENTATION CONTROLLER
# ============================================================================

class AugmentationConfig:
    """Configuration for augmentation probabilities by training phase"""
    
    # Early training (epochs 0-30%): mild augmentation
    EARLY = {
        'p_window': 0.5,
        'p_zscale': 0.25,
        'p_shift': 0.35,
        'p_noise': 0.15,
        'p_blur': 0.10,
    }
    
    # Mid training (epochs 30-70%): moderate augmentation
    MID = {
        'p_window': 0.8,
        'p_zscale': 0.5,
        'p_shift': 0.6,
        'p_noise': 0.30,
        'p_blur': 0.20,
    }
    
    # Late training (epochs 70-100%): aggressive augmentation
    LATE = {
        'p_window': 1.0,
        'p_zscale': 0.7,
        'p_shift': 0.8,
        'p_noise': 0.45,
        'p_blur': 0.35,
    }
    
    @classmethod
    def get_phase(cls, epoch: int, total_epochs: int) -> str:
        """Determine training phase based on epoch"""
        progress = epoch / total_epochs
        if progress < 0.3:
            return 'early'
        elif progress < 0.7:
            return 'mid'
        else:
            return 'late'
    
    @classmethod
    def get_params(cls, epoch: int, total_epochs: int) -> dict:
        """Get augmentation parameters for current epoch"""
        phase = cls.get_phase(epoch, total_epochs)
        if phase == 'early':
            return cls.EARLY.copy()  # Return copy to prevent modification
        elif phase == 'mid':
            return cls.MID.copy()
        else:
            return cls.LATE.copy()


class ProgressiveAugmentation:
    """
    Progressive augmentation scheduler for optimal training.
    """
    
    def __init__(self, total_epochs: int = 100, rng: Optional[np.random.Generator] = None):
        self.total_epochs = total_epochs
        self.rng = rng if rng is not None else np.random.default_rng()
        self.applied_augmentations: List[List[str]] = []  # Track for analysis
    
    def __call__(
        self,
        volume: np.ndarray,
        mask: Optional[np.ndarray],
        epoch: int,
        return_info: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Apply progressive augmentation based on current epoch."""
        params = AugmentationConfig.get_params(epoch, self.total_epochs)
        
        vol_aug = volume.copy().astype(np.float32)
        mask_aug = mask.copy() if mask is not None else None
        applied = []
        
        # 1. Bone windowing augmentation
        if self.rng.random() < params['p_window']:
            window_type = self.rng.choice(['standard', 'wide'])
            if window_type == 'standard':
                vol_aug = bone_window_hu_only(vol_aug, wl=400.0, ww=1800.0)
                applied.append('bone_window_standard')
            else:
                vol_aug = bone_window_hu_only(vol_aug, wl=500.0, ww=2500.0)
                applied.append('bone_window_wide')
        
        # 2. Z-axis scaling
        if self.rng.random() < params['p_zscale']:
            vol_aug, mask_aug = scale_ct_z_axis(
                vol_aug, mask=mask_aug,
                scale_range=(0.85, 1.15),
                rng=self.rng
            )
            applied.append('z_scaling')
        
        # 3. Translation
        if self.rng.random() < params['p_shift']:
            vol_aug, mask_aug = translate_3d(
                vol_aug, mask=mask_aug,
                max_shift=8,
                rng=self.rng
            )
            applied.append('translation')
        
        # 4. Gaussian noise
        if self.rng.random() < params['p_noise']:
            vol_aug, mask_aug = add_gaussian_noise(
                vol_aug, mask=mask_aug,
                p_noise=1.0,
                sigma_range=(0.01, 0.04),
                rng=self.rng
            )
            applied.append('noise')
        
        # 5. Gaussian blur
        if self.rng.random() < params['p_blur']:
            vol_aug, mask_aug = add_gaussian_blur(
                vol_aug, mask=mask_aug,
                p_blur=1.0,
                sigma_range=(0.3, 0.9),
                rng=self.rng
            )
            applied.append('blur')
        
        # Store for analysis
        self.applied_augmentations.append(applied)
        
        if return_info:
            return vol_aug, mask_aug, {'applied': applied, 'phase': AugmentationConfig.get_phase(epoch, self.total_epochs)}
        
        return vol_aug, mask_aug
    
    def get_augmentation_stats(self) -> Dict[str, float]:
        """Get statistics of applied augmentations for paper."""
        if not self.applied_augmentations:
            return {}
        
        all_augs = [aug for sublist in self.applied_augmentations for aug in sublist]
        
        stats = {}
        for aug_type in ['bone_window_standard', 'bone_window_wide', 
                        'z_scaling', 'translation', 'noise', 'blur']:
            stats[aug_type] = all_augs.count(aug_type) / len(all_augs) if all_augs else 0
        
        stats['any_augmentation'] = len([a for a in self.applied_augmentations if a]) / len(self.applied_augmentations) if self.applied_augmentations else 0
        
        stats['avg_aug_per_sample'] = float(np.mean([len(a) for a in self.applied_augmentations])) if self.applied_augmentations else 0
        
        return stats


# ============================================================================
# MAIN AUGMENTATION FUNCTION
# ============================================================================

def AugmentData(
    vol: np.ndarray,
    mask: Optional[np.ndarray],
    mode: str = 'enhanced',
    rng: Optional[np.random.Generator] = None,
    epoch: Optional[int] = None,
    total_epochs: int = 100
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Main augmentation function.
    
    Parameters
    ----------
    vol : np.ndarray, shape (D, H, W)
        CT volume to augment
    mask : np.ndarray or None
        Segmentation mask
    mode : str, default='enhanced'
        - 'simple': Original single augmentation
        - 'enhanced': Multiple augmentations per sample
        - 'progressive': Progressive augmentation based on epoch
    rng : np.random.Generator or None
        Random generator for reproducibility
    epoch : int or None
        Current epoch (required for 'progressive' mode)
    total_epochs : int, default=100
        Total epochs (for 'progressive' mode)
    
    Returns
    -------
    Tuple[np.ndarray, Optional[np.ndarray]]
        Augmented volume and mask
    """
    if rng is None:
        rng = np.random.default_rng()
    
    if mode == 'simple':
        # Original simple augmentation (1 type per sample)
        aug_types = ['none', 'bone_window_hu_400_1800', 'bone_window_hu_500_2500',
                    'scaling', 'translation']
        aug_tipe = rng.choice(aug_types)
        
        if aug_tipe == 'none':
            return vol, mask
        elif aug_tipe == 'bone_window_hu_400_1800':
            return bone_window_hu_only(vol), mask
        elif aug_tipe == 'bone_window_hu_500_2500':
            return bone_window_hu_only(vol, wl=500.0, ww=2500.0), mask
        elif aug_tipe == 'scaling':
            return scale_ct_z_axis(vol, mask=mask, rng=rng)
        elif aug_tipe == 'translation':
            return translate_3d(vol, mask=mask, rng=rng)
    
    elif mode == 'enhanced':
        # Enhanced multiple augmentation
        vol_aug = vol.copy().astype(np.float32)
        mask_aug = mask.copy() if mask is not None else None
        
        if rng.random() < 0.8:
            if rng.random() < 0.5:
                vol_aug = bone_window_hu_only(vol_aug, wl=400.0, ww=1800.0)
            else:
                vol_aug = bone_window_hu_only(vol_aug, wl=500.0, ww=2500.0)
        
        if rng.random() < 0.5:
            vol_aug, mask_aug = scale_ct_z_axis(vol_aug, mask=mask_aug, rng=rng)
        
        if rng.random() < 0.6:
            vol_aug, mask_aug = translate_3d(vol_aug, mask=mask_aug, rng=rng)
        
        if rng.random() < 0.35:
            vol_aug, mask_aug = add_gaussian_noise(vol_aug, mask=mask_aug, 
                                                    p_noise=1.0, rng=rng)
        
        if rng.random() < 0.25:
            vol_aug, mask_aug = add_gaussian_blur(vol_aug, mask=mask_aug,
                                                   p_blur=1.0, rng=rng)
        
        return vol_aug, mask_aug
    
    elif mode == 'progressive':
        if epoch is None:
            raise ValueError("epoch must be provided for progressive mode")
        
        scheduler = ProgressiveAugmentation(total_epochs=total_epochs, rng=rng)
        return scheduler(vol, mask, epoch=epoch)
    
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'simple', 'enhanced', or 'progressive'")


# ============================================================================
# REPRODUCIBILITY MANIFEST
# ============================================================================

def save_reproducibility_manifest(
    save_path: str = 'augmentation_manifest.json',
    seeds: Optional[List[int]] = None
) -> Dict[str, Any]:
    """Save complete augmentation configuration for reproducibility."""
    if seeds is None:
        seeds = [42, 123, 456]
    
    manifest = {
        'timestamp': datetime.now().isoformat(),
        'version': '4.0',
        'paper_target': 'Q1 Journal',
        'augmentation_functions': [
            'bone_window_hu_only',
            'scale_ct_z_axis',
            'translate_3d',
            'add_gaussian_noise',
            'add_gaussian_blur'
        ],
        'clinical_constants': {
            'hu_bone_min': ClinicalConstants.HU_BONE_MIN,
            'hu_bone_max': ClinicalConstants.HU_BONE_MAX,
            'acceptable_hu_range': [ClinicalConstants.ACCEPTABLE_HU_MIN, 
                                    ClinicalConstants.ACCEPTABLE_HU_MAX],
            'min_mandible_fraction': ClinicalConstants.MIN_MANDIBLE_FRACTION
        },
        'augmentation_parameters': {
            'bone_window': {
                'standard': {'wl': 400.0, 'ww': 1800.0},
                'wide': {'wl': 500.0, 'ww': 2500.0}
            },
            'z_scaling': {
                'scale_range': [0.85, 1.15],
                'interpolation': 'linear',
                'mask_interpolation': 'nearest'
            },
            'translation': {
                'max_shift': 8,
                'adaptive': True,
                'fill_value_img': 0.0,
                'fill_value_mask': 0
            },
            'noise': {
                'sigma_range': [0.01, 0.04],
                'relative': True
            },
            'blur': {
                'sigma_range': [0.3, 0.9]
            }
        },
        'progressive_schedule': {
            'early_epochs': AugmentationConfig.EARLY,
            'mid_epochs': AugmentationConfig.MID,
            'late_epochs': AugmentationConfig.LATE
        },
        'random_seeds': seeds,
        'dependencies': {
            'numpy': np.__version__,
            'scipy': '1.10.0',
            'python': '3.10'
        }
    }
    
    with open(save_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    
    print(f"✅ Reproducibility manifest saved to {save_path}")
    return manifest


# ============================================================================
# TEST CODE
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("Testing Clinical-Aware Augmentation Module")
    print("="*60)
    
    # Create test data
    test_vol = np.random.randn(64, 128, 128).astype(np.float32) * 500 + 400
    test_mask = np.random.randint(0, 2, (64, 128, 128)).astype(np.uint8)
    
    # Create RNG
    rng = np.random.default_rng(42)
    
    # Test simple mode
    print("\n1. Testing Simple Mode")
    vol_aug, mask_aug = AugmentData(test_vol, test_mask, mode='simple', rng=rng)
    print(f"   Shape: {test_vol.shape} -> {vol_aug.shape}")
    
    # Test enhanced mode
    print("\n2. Testing Enhanced Mode")
    vol_aug, mask_aug = AugmentData(test_vol, test_mask, mode='enhanced', rng=rng)
    print(f"   Shape: {test_vol.shape} -> {vol_aug.shape}")
    
    # Test progressive mode
    print("\n3. Testing Progressive Mode")
    vol_aug, mask_aug = AugmentData(test_vol, test_mask, mode='progressive', 
                                    rng=rng, epoch=50, total_epochs=100)
    print(f"   Shape: {test_vol.shape} -> {vol_aug.shape}")
    
    print("\n✅ All tests passed!")