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
    # print("augmented process")
    if aug_tipe == 'none':
        # print("pass for augmentation...")
        return vol, mask    
    elif aug_tipe == 'bone_window_hu_400_1800':
        # print('bone_window_hu_400_1800 Augmentation...')
        return bone_window_hu_only(vol), mask
    elif aug_tipe == 'bone_window_hu_500_2500':
        # print('bone_window_hu_500_2500 Augmentation...')
        return bone_window_hu_only(vol, wl=500.0, ww=2500.0), mask
    elif aug_tipe == 'scaling':
        # print('Scalling Augmentation...')
        return scale_ct_z_axis(vol, mask=mask)
    elif aug_tipe == 'translation':
        # print('Translation Augmentation...')
        return translate_3d_fixed128(vol, mask=mask)
    
#  vol_hu, mask, rng,
#     p_window=1.0,
#     p_zscale=0.25,
#     p_shift=0.35,
#     p_noise=0.30,
#     p_blur=0.15,
#     p_thickz=0.10,

def augment_controller(
    vol_hu, mask, rng,
    p_window=1.0,
    p_zscale=0.25,
    p_shift=0.5,
    p_noise=0.30,
    p_blur=0.15,
    p_thickz=0.10,
):
    # print(vol_hu.shape)
    info = {}

    # 1) Windowing (selalu, tapi dengan preset/jitter)
    if rng.random() < p_window:
        # print("windowing")
        windowing_tipe = random.choice(
                            ['none',
                             'bone_window_hu_400_1800', 
                             'bone_window_hu_500_2500',])
        if windowing_tipe == 'none':
            # print("pass for augmentation...")
            pass   
        elif windowing_tipe == 'bone_window_hu_400_1800':
            # print('bone_window_hu_400_1800 Augmentation...')
            vol_hu = bone_window_hu_only(vol_hu)
        elif windowing_tipe == 'bone_window_hu_500_2500':
            # print('bone_window_hu_500_2500 Augmentation...')
            vol_hu = bone_window_hu_only(vol_hu, wl=500.0, ww=2500.0)


    if rng.random() < p_zscale:
        # print("p_zscale")
        vol_hu, mask = scale_ct_z_axis(vol_hu, mask=mask)


    if rng.random() < p_shift:
        # print("p_shift")
        vol_hu, mask = translate_3d_fixed128(vol_hu, mask=mask)

    if rng.random() < p_noise:
        # print("p_noise")
        vol_hu = add_noise_with_prob_01(
            vol_hu,
            p_noise=0.30,
            sigma_range=(0.01, 0.04),
            rng=rng
        )

    if rng.random() < p_blur:
        # print("p_blur")
        vol_hu = add_blur_with_prob_01(
            vol_hu,
            p_blur=0.15,
            sigma_range=(0.3, 0.9),
            rng=rng
        )

    # if rng.random() < p_thickz:
    #     print("p_thickz")
    #     vol_hu, mask = thick_slice_z_with_prob_01(
    #         vol_hu,
    #         mask=mask,
    #         p_thickz=0.10,
    #         factor_range=(0.85, 0.95),
    #         rng=rng
    #     )

    return vol_hu, mask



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
    3D translation for volumes with shape (D, H, W).
    
    Parameters
    ----------
    volume : np.ndarray
        shape (D, H, W) where D is depth (e.g., 64)
    mask : np.ndarray or None
        shape (D, H, W), 0/1
    max_shift : int
        maximum absolute shift in voxels for each axis
    rng : np.random.Generator or None
        random generator
    fill_value_img : float
        padding value for image
    fill_value_mask : int
        padding value for mask

    Returns
    -------
    vol_out : np.ndarray float32
        shape (D, H, W)
    mask_out : np.ndarray uint8 or None
        shape (D, H, W)
    """
    D, H, W = volume.shape
    
    if rng is None:
        rng = np.random.default_rng()

    dz = int(rng.integers(-max_shift, max_shift + 1))
    dy = int(rng.integers(-max_shift, max_shift + 1))
    dx = int(rng.integers(-max_shift, max_shift + 1))

    def shift_array(arr, fill_value):
        out = np.full(arr.shape, fill_value, dtype=arr.dtype)

        # Z-axis (depth)
        z0_src = max(0, -dz)
        z1_src = min(D, D - dz)
        z0_dst = max(0, dz)
        z1_dst = min(D, D + dz)

        # Y-axis (height)
        y0_src = max(0, -dy)
        y1_src = min(H, H - dy)
        y0_dst = max(0, dy)
        y1_dst = min(H, H + dy)

        # X-axis (width)
        x0_src = max(0, -dx)
        x1_src = min(W, W - dx)
        x0_dst = max(0, dx)
        x1_dst = min(W, W + dx)

        out[z0_dst:z1_dst, y0_dst:y1_dst, x0_dst:x1_dst] = \
            arr[z0_src:z1_src, y0_src:y1_src, x0_src:x1_src]
        return out

    vol = volume.astype(np.float32)
    vol_out = shift_array(vol, fill_value_img).astype(np.float32)

    if mask is not None:
        m = (mask > 0).astype(np.uint8)
        mask_out = shift_array(m, fill_value_mask).astype(np.uint8)
    else:
        mask_out = None

    return vol_out, mask_out

def add_noise_with_prob_01(
    volume_01,
    p_noise=0.30,
    sigma_range=(0.01, 0.04),
    rng=None,
    clip=True
):
    if volume_01.shape[1:] != (128, 128):  # Check H,W only, allow any D
        raise ValueError(f"Expected spatial dims (128,128), got {volume_01.shape}")

    if rng is None:
        rng = np.random.default_rng()

    vol = volume_01.astype(np.float32)

    # probability gate
    if rng.random() >= p_noise:
        return vol

    sigma = float(rng.uniform(sigma_range[0], sigma_range[1]))
    noise = rng.normal(0.0, sigma, size=vol.shape).astype(np.float32)
    vol_out = vol + noise

    

    return vol_out.astype(np.float32)


from scipy.ndimage import gaussian_filter

def add_blur_with_prob_01(volume_01, p_blur=0.15, sigma_range=(0.3, 0.9), rng=None, clip=True):
    if volume_01.shape[1:] != (128, 128):
        raise ValueError(f"Expected spatial dims (128,128), got {volume_01.shape}")

    if rng is None:
        rng = np.random.default_rng()

    vol = volume_01.astype(np.float32)

    if rng.random() >= p_blur:
        return vol

    sigma = float(rng.uniform(sigma_range[0], sigma_range[1]))
    vol_out = gaussian_filter(vol, sigma=sigma).astype(np.float32)

    
    return vol_out

from scipy.ndimage import zoom

def thick_slice_z_with_prob_01(volume_01, mask=None, p_thickz=0.10, 
                                factor_range=(0.85, 0.95), rng=None, clip=True):
    if volume_01.shape != (64, 128, 128):
        raise ValueError(f"Expected (64,128,128), got {volume_01.shape}")
    
    if rng is None:
        rng = np.random.default_rng()
    
    vol = volume_01.astype(np.float32)
    
    if rng.random() >= p_thickz:
        return vol, mask  # Fixed: return 2 values, not 3
    
    f = float(rng.uniform(factor_range[0], factor_range[1]))
    f = min(max(f, 0.5), 1.0)
    
    # Image processing
    vol_ds = zoom(vol, zoom=(f, 1.0, 1.0), order=1, mode="nearest")
    new_z = vol_ds.shape[0]
    vol_us = zoom(vol_ds, zoom=(64.0/new_z, 1.0, 1.0), order=1, mode="nearest")  # Fixed: back to 64
    
    if clip:
        vol_us = np.clip(vol_us, 0.0, 1.0)
    
    if mask is None:
        return vol_us.astype(np.float32), mask
    
    # Mask processing
    m = (mask > 0).astype(np.uint8)
    m_ds = zoom(m, zoom=(f, 1.0, 1.0), order=0, mode="nearest")
    m_us = zoom(m_ds, zoom=(64.0/new_z, 1.0, 1.0), order=0, mode="nearest")
    m_us = (m_us > 0).astype(np.uint8)
    
    return vol_us.astype(np.float32), m_us