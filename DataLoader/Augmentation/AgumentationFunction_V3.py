import numpy as np
import random
from scipy.ndimage import zoom, gaussian_filter

def bone_window_hu_only(volume_hu, wl=400.0, ww=1800.0):
    """Apply bone windowing in HU space only (no normalization)."""
    lo = wl - ww / 2.0
    hi = wl + ww / 2.0
    return np.clip(volume_hu, lo, hi).astype(np.float32)

def scale_ct_z_axis(volume, mask=None, scale_range=(0.9, 1.1), rng=None):
    """Scale CT volume along Z-axis (slice direction only)."""
    if rng is None:
        rng = np.random.default_rng()
    
    scale_factor = float(rng.uniform(scale_range[0], scale_range[1]))
    D, H, W = volume.shape
    zoom_factors = (scale_factor, 1.0, 1.0)
    
    vol_zoom = zoom(volume.astype(np.float32), zoom=zoom_factors, order=1, mode="nearest")
    
    if mask is not None:
        mask_zoom = zoom(mask.astype(np.uint8), zoom=zoom_factors, order=0, mode="nearest")
        mask_zoom = (mask_zoom > 0).astype(np.uint8)
    else:
        mask_zoom = None
    
    def crop_or_pad_z(arr, target_D):
        cur_D = arr.shape[0]
        if cur_D > target_D:
            start = (cur_D - target_D) // 2
            return arr[start:start + target_D]
        elif cur_D < target_D:
            pad_before = (target_D - cur_D) // 2
            pad_after = target_D - cur_D - pad_before
            return np.pad(arr, ((pad_before, pad_after), (0, 0), (0, 0)), mode="edge")
        return arr
    
    vol_scaled = crop_or_pad_z(vol_zoom, D)
    mask_scaled = crop_or_pad_z(mask_zoom, D) if mask_zoom is not None else None
    
    return vol_scaled, mask_scaled

def translate_3d_fixed128(volume, mask=None, max_shift=8, rng=None,
                          fill_value_img=0.0, fill_value_mask=0):
    """3D translation for volumes with shape (D, H, W)."""
    D, H, W = volume.shape
    
    if rng is None:
        rng = np.random.default_rng()
    
    # Adjust max_shift based on volume size
    max_shift_z = min(max_shift, D // 4)
    max_shift_y = min(max_shift, H // 4)
    max_shift_x = min(max_shift, W // 4)
    
    dz = int(rng.integers(-max_shift_z, max_shift_z + 1))
    dy = int(rng.integers(-max_shift_y, max_shift_y + 1))
    dx = int(rng.integers(-max_shift_x, max_shift_x + 1))
    
    def shift_array(arr, fill_value):
        out = np.full(arr.shape, fill_value, dtype=arr.dtype)
        
        z0_src = max(0, -dz); z1_src = min(D, D - dz)
        z0_dst = max(0, dz); z1_dst = min(D, D + dz)
        y0_src = max(0, -dy); y1_src = min(H, H - dy)
        y0_dst = max(0, dy); y1_dst = min(H, H + dy)
        x0_src = max(0, -dx); x1_src = min(W, W - dx)
        x0_dst = max(0, dx); x1_dst = min(W, W + dx)
        
        out[z0_dst:z1_dst, y0_dst:y1_dst, x0_dst:x1_dst] = \
            arr[z0_src:z1_src, y0_src:y1_src, x0_src:x1_src]
        return out
    
    vol_out = shift_array(volume.astype(np.float32), fill_value_img)
    
    if mask is not None:
        mask_out = shift_array((mask > 0).astype(np.uint8), fill_value_mask)
        return vol_out, mask_out
    
    return vol_out, mask

def add_noise_with_prob(volume, p_noise=0.30, sigma_range=(0.01, 0.04), rng=None):
    """Add Gaussian noise with probability."""
    if rng is None:
        rng = np.random.default_rng()
    
    if rng.random() >= p_noise:
        return volume
    
    sigma = float(rng.uniform(sigma_range[0], sigma_range[1]))
    noise = rng.normal(0.0, sigma, size=volume.shape).astype(np.float32)
    return (volume + noise).astype(np.float32)

def add_blur_with_prob(volume, p_blur=0.15, sigma_range=(0.3, 0.9), rng=None):
    """Add Gaussian blur with probability."""
    if rng is None:
        rng = np.random.default_rng()
    
    if rng.random() >= p_blur:
        return volume
    
    sigma = float(rng.uniform(sigma_range[0], sigma_range[1]))
    return gaussian_filter(volume, sigma=sigma).astype(np.float32)

# ============ VERSION 1: Simple but Enhanced (Recommended for you) ============
def AugmentData(vol, mask, rng=None):
    """
    ENHANCED VERSION: Apply MULTIPLE augmentations per sample.
    
    Parameters:
    - vol: CT volume (64, 128, 128) in HU
    - mask: segmentation mask (64, 128, 128)
    - rng: random generator
    
    Returns augmented volume and mask
    """
    if rng is None:
        rng = np.random.default_rng()
    
    # Always make a copy
    vol_aug = vol.copy().astype(np.float32)
    mask_aug = mask.copy() if mask is not None else None
    
    # Track applied augmentations for analysis
    applied = []
    
    # 1. Bone Windowing (70% probability - high because very effective)
    if rng.random() < 0.7:
        window_type = rng.choice(['bone_window_400_1800', 'bone_window_500_2500', 'none'], 
                                  p=[0.4, 0.3, 0.3])
        if window_type == 'bone_window_400_1800':
            vol_aug = bone_window_hu_only(vol_aug, wl=400.0, ww=1800.0)
            applied.append('bone_window_400')
        elif window_type == 'bone_window_500_2500':
            vol_aug = bone_window_hu_only(vol_aug, wl=500.0, ww=2500.0)
            applied.append('bone_window_500')
    
    # 2. Z-axis Scaling (40% probability)
    if rng.random() < 0.4:
        vol_aug, mask_aug = scale_ct_z_axis(vol_aug, mask=mask_aug, 
                                            scale_range=(0.85, 1.15), rng=rng)
        applied.append('z_scaling')
    
    # 3. Translation (50% probability)
    if rng.random() < 0.5:
        vol_aug, mask_aug = translate_3d_fixed128(vol_aug, mask=mask_aug, 
                                                   max_shift=6, rng=rng)
        applied.append('translation')
    
    # 4. Gaussian Noise (30% probability)
    if rng.random() < 0.3:
        vol_aug = add_noise_with_prob(vol_aug, p_noise=1.0,  # Always add if selected
                                       sigma_range=(0.01, 0.03), rng=rng)
        applied.append('noise')
    
    # 5. Gaussian Blur (25% probability)
    if rng.random() < 0.25:
        vol_aug = add_blur_with_prob(vol_aug, p_blur=1.0,
                                      sigma_range=(0.3, 0.7), rng=rng)
        applied.append('blur')
    
    # Optional: Print augmentation applied (for debugging)
    # if applied:
    #     print(f"Applied: {applied}")
    
    return vol_aug, mask_aug


# ============ VERSION 2: Advanced with Progressive Augmentation ============
class ProgressiveAugmentation:
    """
    Augmentation that becomes stronger as training progresses.
    Use this for training >50 epochs.
    """
    
    def __init__(self, total_epochs=100):
        self.total_epochs = total_epochs
        self.current_epoch = 0
    
    def set_epoch(self, epoch):
        self.current_epoch = epoch
    
    def get_probabilities(self):
        """Returns probabilities based on current epoch"""
        progress = self.current_epoch / self.total_epochs
        
        if progress < 0.3:  # Early training - mild
            return {
                'p_window': 0.5,
                'p_zscale': 0.25,
                'p_shift': 0.35,
                'p_noise': 0.15,
                'p_blur': 0.1,
            }
        elif progress < 0.7:  # Mid training - moderate
            return {
                'p_window': 0.8,
                'p_zscale': 0.5,
                'p_shift': 0.6,
                'p_noise': 0.3,
                'p_blur': 0.2,
            }
        else:  # Late training - aggressive
            return {
                'p_window': 1.0,
                'p_zscale': 0.7,
                'p_shift': 0.8,
                'p_noise': 0.45,
                'p_blur': 0.35,
            }
    
    def __call__(self, vol, mask, rng=None):
        """Apply progressive augmentation"""
        if rng is None:
            rng = np.random.default_rng()
        
        probs = self.get_probabilities()
        vol_aug = vol.copy().astype(np.float32)
        mask_aug = mask.copy() if mask is not None else None
        
        # Bone windowing
        if rng.random() < probs['p_window']:
            window_type = rng.choice(['bone_window_400_1800', 'bone_window_500_2500'])
            if window_type == 'bone_window_400_1800':
                vol_aug = bone_window_hu_only(vol_aug, wl=400.0, ww=1800.0)
            else:
                vol_aug = bone_window_hu_only(vol_aug, wl=500.0, ww=2500.0)
        
        # Z-scaling
        if rng.random() < probs['p_zscale']:
            vol_aug, mask_aug = scale_ct_z_axis(vol_aug, mask=mask_aug, 
                                                scale_range=(0.85, 1.15), rng=rng)
        
        # Translation
        if rng.random() < probs['p_shift']:
            vol_aug, mask_aug = translate_3d_fixed128(vol_aug, mask=mask_aug, 
                                                       max_shift=8, rng=rng)
        
        # Noise
        if rng.random() < probs['p_noise']:
            sigma = rng.uniform(0.01, 0.04)
            noise = rng.normal(0.0, sigma, size=vol_aug.shape)
            vol_aug = vol_aug + noise
        
        # Blur
        if rng.random() < probs['p_blur']:
            sigma = rng.uniform(0.3, 0.9)
            vol_aug = gaussian_filter(vol_aug, sigma=sigma)
        
        return vol_aug.astype(np.float32), mask_aug


# ============ VERSION 3: Keep your existing API but enhance ============
# If you want to keep the same function signature, replace your AugmentData with:

def AugmentData(vol, mask, rng=None, mode='enhanced'):
    """
    Enhanced AugmentData with multiple augmentations per sample.
    
    Parameters:
    - mode: 'simple' (original, 1 augmentation) or 'enhanced' (multiple)
    """
    if mode == 'simple':
        # Your original code (for comparison)
        aug_tipe = random.choice(['none', 'bone_window_hu_400_1800', 
                                  'bone_window_hu_500_2500', 'scaling', 'translation'])
        if aug_tipe == 'none':
            return vol, mask    
        elif aug_tipe == 'bone_window_hu_400_1800':
            return bone_window_hu_only(vol), mask
        elif aug_tipe == 'bone_window_hu_500_2500':
            return bone_window_hu_only(vol, wl=500.0, ww=2500.0), mask
        elif aug_tipe == 'scaling':
            return scale_ct_z_axis(vol, mask=mask)
        elif aug_tipe == 'translation':
            return translate_3d_fixed128(vol, mask=mask)
    
    else:  # 'enhanced' mode - multiple augmentations
        if rng is None:
            rng = np.random.default_rng()
        
        vol_aug = vol.copy().astype(np.float32)
        mask_aug = mask.copy() if mask is not None else None
        
        # Apply multiple augmentations with higher probability
        # Bone window (always apply 80% of the time)
        if rng.random() < 0.8:
            if rng.random() < 0.5:
                vol_aug = bone_window_hu_only(vol_aug, wl=400.0, ww=1800.0)
            else:
                vol_aug = bone_window_hu_only(vol_aug, wl=500.0, ww=2500.0)
        
        # Geometric augmentations
        if rng.random() < 0.5:
            vol_aug, mask_aug = scale_ct_z_axis(vol_aug, mask=mask_aug, 
                                                scale_range=(0.9, 1.1), rng=rng)
        
        if rng.random() < 0.6:
            vol_aug, mask_aug = translate_3d_fixed128(vol_aug, mask=mask_aug, 
                                                       max_shift=6, rng=rng)
        
        # Intensity augmentations
        if rng.random() < 0.35:
            sigma = rng.uniform(0.01, 0.03)
            vol_aug = vol_aug + rng.normal(0.0, sigma, size=vol_aug.shape)
        
        if rng.random() < 0.25:
            sigma = rng.uniform(0.3, 0.7)
            vol_aug = gaussian_filter(vol_aug, sigma=sigma)
        
        return vol_aug.astype(np.float32), mask_aug