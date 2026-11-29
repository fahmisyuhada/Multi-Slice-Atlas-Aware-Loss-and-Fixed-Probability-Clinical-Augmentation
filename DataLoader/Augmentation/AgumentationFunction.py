import numpy as np
import random
from scipy.ndimage import zoom

def bone_window_hu_only(volume_hu, wl=400.0, ww=1800.0):
    """
    Apply bone windowing in HU space only (no normalization).

    Output remains in Hounsfield Units.
    """
    lo = wl - ww / 2.0
    hi = wl + ww / 2.0
    return np.clip(volume_hu, lo, hi).astype(np.float32)




def AugmentData(vol, mask):
    aug_tipe = random.choice(
                            ['none',
                             'bone_window_hu_400_1800', 
                             'bone_window_hu_500_2500',
                             'scaling',
                             'translation']
                            )
    print("augmented process")
    if aug_tipe == 'none':
        print("pass for augmentation...")
        return vol, mask    
    elif aug_tipe == 'bone_window_hu_400_1800':
        print('bone_window_hu_400_1800 Augmentation...')
        return bone_window_hu_only(vol), mask
    elif aug_tipe == 'bone_window_hu_500_2500':
        print('bone_window_hu_500_2500 Augmentation...')
        return bone_window_hu_only(vol, wl=500.0, ww=2500.0), mask
    elif aug_tipe == 'scaling':
        print('Scalling Augmentation...')
        return scale_ct_z_axis(vol, mask=mask)
    elif aug_tipe == 'translation':
        print('Translation Augmentation...')
        return translate_3d_fixed128(vol, mask=mask)
    



def scale_ct_z_axis(volume, mask=None, scale_range=(0.9, 1.1), rng=None):
    """
    Scale CT volume along Z-axis (slice direction only).

    Parameters
    ----------
    volume : np.ndarray
        CT volume, shape (D, H, W), float32 or HU.
    mask : np.ndarray or None
        Segmentation mask, shape (D, H, W), values 0/1.
    scale_range : tuple
        Range of scaling factor for Z-axis.
        Example: (0.9, 1.1)
    rng : np.random.Generator or None
        Random generator for reproducibility.

    Returns
    -------
    vol_scaled : np.ndarray
        Z-scaled CT volume, shape (D, H, W)
    mask_scaled : np.ndarray or None
        Z-scaled mask, shape (D, H, W)
    scale_factor : float
        Applied scaling factor.
    """
    if rng is None:
        rng = np.random.default_rng()

    scale_factor = float(rng.uniform(scale_range[0], scale_range[1]))

    D, H, W = volume.shape

    # Zoom factors: scale only Z
    zoom_factors = (scale_factor, 1.0, 1.0)

    # Scale image
    vol_zoom = zoom(
        volume.astype(np.float32),
        zoom=zoom_factors,
        order=1,          # linear interpolation
        mode="nearest"
    )

    # Scale mask if provided
    if mask is not None:
        mask_zoom = zoom(
            mask.astype(np.uint8),
            zoom=zoom_factors,
            order=0,      # nearest neighbor
            mode="nearest"
        )
        mask_zoom = (mask_zoom > 0).astype(np.uint8)
    else:
        mask_zoom = None

    # Crop or pad back to original D
    def crop_or_pad_z(arr, target_D):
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

    if mask_zoom is not None:
        mask_scaled = crop_or_pad_z(mask_zoom, D)
    else:
        mask_scaled = None

    return vol_scaled,mask_scaled


def translate_3d_fixed128(volume, mask=None, max_shift=8, rng=None,
                          fill_value_img=0.0, fill_value_mask=0):
    """
    3D translation for fixed shape (128,128,128) volumes.

    Assumes shape (D,H,W). Shifts are applied on:
      - z (axis 0): forward/backward
      - y (axis 1): up/down
      - x (axis 2): left/right

    Parameters
    ----------
    volume : np.ndarray
        shape (128,128,128)
    mask : np.ndarray or None
        shape (128,128,128), 0/1
    max_shift : int
        maximum absolute shift in voxels for each axis.
        Example: 8 means shift in [-8, +8].
    rng : np.random.Generator or None
        random generator
    fill_value_img : float
        padding value for image
    fill_value_mask : int
        padding value for mask

    Returns
    -------
    vol_out : np.ndarray float32
        shape (128,128,128)
    mask_out : np.ndarray uint8 or None
        shape (128,128,128)
    shifts : tuple
        (dz, dy, dx) applied
    """
    if volume.shape != (128, 128, 128):
        raise ValueError(f"Expected volume shape (128,128,128), got {volume.shape}")
    if mask is not None and mask.shape != (128, 128, 128):
        raise ValueError(f"Expected mask shape (128,128,128), got {mask.shape}")

    if rng is None:
        rng = np.random.default_rng()

    dz = int(rng.integers(-max_shift, max_shift + 1))
    dy = int(rng.integers(-max_shift, max_shift + 1))
    dx = int(rng.integers(-max_shift, max_shift + 1))

    def shift_array(arr, fill_value):
        out = np.full(arr.shape, fill_value, dtype=arr.dtype)

        # sumber (input) dan target (output) slicing
        z0_src = max(0, -dz); z1_src = min(128, 128 - dz)
        z0_dst = max(0,  dz); z1_dst = min(128, 128 + dz)

        y0_src = max(0, -dy); y1_src = min(128, 128 - dy)
        y0_dst = max(0,  dy); y1_dst = min(128, 128 + dy)

        x0_src = max(0, -dx); x1_src = min(128, 128 - dx)
        x0_dst = max(0,  dx); x1_dst = min(128, 128 + dx)

        out[z0_dst:z1_dst, y0_dst:y1_dst, x0_dst:x1_dst] = arr[z0_src:z1_src, y0_src:y1_src, x0_src:x1_src]
        return out

    vol = volume.astype(np.float32)
    vol_out = shift_array(vol, fill_value_img).astype(np.float32)

    if mask is not None:
        m = (mask > 0).astype(np.uint8)
        mask_out = shift_array(m, fill_value_mask).astype(np.uint8)
    else:
        mask_out = None

    return vol_out, mask_out