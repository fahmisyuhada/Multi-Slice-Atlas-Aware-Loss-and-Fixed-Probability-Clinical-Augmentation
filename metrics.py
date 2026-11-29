import tensorflow as tf
import numpy as np
# Dice metric (thresholded) — stabil untuk reporting
def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred > 0.5, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    denom = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    return (2.0 * intersection + smooth) / (denom + smooth)

# Opsional: loss gabungan (sering outperform BCE/dice tunggal pada kelas minor)
def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    denom = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    return 1.0 - (2.0 * intersection + smooth) / (denom + smooth)

def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)


def dice_fg_only(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    yp = tf.cast(y_pred > 0.5, tf.float32)

    has_fg = tf.cast(tf.reduce_sum(y_true, axis=[1,2,3]) > 0, tf.float32)  # [B]
    inter  = tf.reduce_sum(y_true * yp, axis=[1,2,3])
    denom  = tf.reduce_sum(y_true, axis=[1,2,3]) + tf.reduce_sum(yp, axis=[1,2,3])
    dice_b = (2.0 * inter + smooth) / (denom + smooth)                     # [B]
    dice_b = dice_b * has_fg
    return tf.math.divide_no_nan(tf.reduce_sum(dice_b), tf.reduce_sum(has_fg))

def bce_tversky_ignore_empty(y_true, y_pred, alpha=0.3, beta=0.7, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # pengaman tambahan
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    has_fg = tf.cast(tf.reduce_sum(y_true, axis=[1,2,3]) > 0, tf.float32)  # [B]
    has_fg_b = tf.reshape(has_fg, [-1,1,1,1])

    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred) * has_fg_b
    bce = tf.math.divide_no_nan(tf.reduce_sum(bce), tf.reduce_sum(has_fg_b))

    tp = tf.reduce_sum(y_true * y_pred, axis=[1,2,3])
    fp = tf.reduce_sum((1.0 - y_true) * y_pred, axis=[1,2,3])
    fn = tf.reduce_sum(y_true * (1.0 - y_pred), axis=[1,2,3])
    t  = (tp + smooth) / (tp + alpha*fp + beta*fn + smooth)
    t  = t * has_fg
    t  = tf.math.divide_no_nan(tf.reduce_sum(t), tf.reduce_sum(has_fg))
    t_loss = 1.0 - t

    return 0.5*bce + 0.5*t_loss



def bce_tversky_ignore_empty_weight_v2(
    y_true, y_pred,
    alpha=0.3, beta=0.7, smooth=1e-6,
    bce_weight=0.4, tversky_weight=0.5, focal_weight=0.1,
    focal_alpha=0.25, focal_gamma=2.0
):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # ── Mask: hanya hitung loss untuk slice yang punya foreground ──
    fg_sum   = tf.reduce_sum(y_true, axis=[1, 2, 3])       # [B]
    has_fg   = tf.cast(fg_sum > 0, tf.float32)             # [B]
    n_fg     = tf.reduce_sum(has_fg) + smooth
    has_fg_b = tf.reshape(has_fg, [-1, 1, 1, 1])           # [B,1,1,1]

    # ── BCE ────────────────────────────────────────────────────────
    # binary_crossentropy returns [B, H, W] → mean across H,W per slice
    bce_map = tf.keras.losses.binary_crossentropy(y_true, y_pred)  # [B, H, W]
    bce_map = tf.expand_dims(bce_map, axis=-1)                     # [B, H, W, 1]
    bce     = tf.reduce_sum(bce_map * has_fg_b) / (
                  n_fg * tf.cast(tf.shape(y_true)[1] * tf.shape(y_true)[2], tf.float32))

    # ── Tversky ────────────────────────────────────────────────────
    tp = tf.reduce_sum(y_true * y_pred,         axis=[1, 2, 3])  # [B]
    fp = tf.reduce_sum((1.0 - y_true) * y_pred, axis=[1, 2, 3])
    fn = tf.reduce_sum(y_true * (1.0 - y_pred), axis=[1, 2, 3])

    tversky_per_slice = (tp + smooth) / (tp + alpha*fp + beta*fn + smooth)  # [B]
    t_loss = 1.0 - tf.reduce_sum(tversky_per_slice * has_fg) / n_fg

    # ── Focal BCE ──────────────────────────────────────────────────
    # Focal weight: (1-p)^gamma diterapkan per-pixel, lalu di-mask
    focal_map  = focal_alpha * tf.pow(1.0 - y_pred, focal_gamma) * bce_map
    focal_loss = tf.reduce_sum(focal_map * has_fg_b) / (
                     n_fg * tf.cast(tf.shape(y_true)[1] * tf.shape(y_true)[2], tf.float32))

    # ── Combine ────────────────────────────────────────────────────
    total = bce_weight * bce + tversky_weight * t_loss + focal_weight * focal_loss

    return tf.where(tf.math.is_nan(total), tf.zeros_like(total), total)

def bce_tversky_ignore_empty_weight(y_true, y_pred, alpha=0.3, beta=0.7, smooth=1e-6, bce_weight=0.5, tversky_weight=0.5, focal_alpha=0.25, focal_gamma=2.0):
    """
    A custom loss function that combines Binary Cross-Entropy (BCE) and Tversky loss.
    
    Args:
    - y_true: Ground truth labels
    - y_pred: Predicted probabilities
    - alpha: Weight for false positives in Tversky loss
    - beta: Weight for false negatives in Tversky loss
    - smooth: Smoothing term to avoid division by zero
    - bce_weight: Weight for BCE loss (default is 0.5)
    - tversky_weight: Weight for Tversky loss (default is 0.5)
    - focal_alpha: Focal loss factor to deal with class imbalance
    - focal_gamma: Focal loss focusing parameter (default is 2.0)
    
    Returns:
    - Weighted sum of BCE loss and Tversky loss
    """
    
    # Ensure that y_true and y_pred are float32
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    # Add safeguard for numerical stability in predictions
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # Check for presence of foreground (non-zero pixels)
    has_fg = tf.cast(tf.reduce_sum(y_true, axis=[1, 2, 3]) > 0, tf.float32)  # [B]
    has_fg_b = tf.reshape(has_fg, [-1, 1, 1, 1])

    # ---- Binary Cross-Entropy (BCE) loss ----
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred) * has_fg_b
    bce = tf.math.divide_no_nan(tf.reduce_sum(bce), tf.reduce_sum(has_fg_b))
    
    # ---- Tversky loss ----
    tp = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])  # True Positives
    fp = tf.reduce_sum((1.0 - y_true) * y_pred, axis=[1, 2, 3])  # False Positives
    fn = tf.reduce_sum(y_true * (1.0 - y_pred), axis=[1, 2, 3])  # False Negatives

    t = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    t = t * has_fg
    t = tf.math.divide_no_nan(tf.reduce_sum(t), tf.reduce_sum(has_fg))
    t_loss = 1.0 - t  # Tversky loss
    
    # ---- Focal Loss ---- (Optional, for handling hard-to-classify examples)
    focal_bce = focal_alpha * tf.pow((1 - y_pred), focal_gamma) * bce
    focal_bce = tf.reduce_mean(focal_bce)  # Weighted focal BCE

    # ---- Combine the losses ----
    # Weighted BCE and Tversky Loss
    combined_loss = bce_weight * bce + tversky_weight * t_loss

    # Optionally add the focal loss for further emphasis on hard-to-classify pixels
    total_loss = combined_loss + focal_bce

    return total_loss



def _extract_boundary(x, kernel_size=3):
    """Extract boundary using morphological gradient - FIXED for TF 2.x"""
    # Ensure x is 4D tensor
    if len(x.shape) == 3:
        x = tf.expand_dims(x, axis=-1)
    
    # Dilation2D requires 3D filter: [height, width, depth]
    kernel = tf.ones((kernel_size, kernel_size, 1), dtype=tf.float32)
    
    # Dilation - using correct 3D filter
    dilated = tf.nn.dilation2d(
        input=x,
        filters=kernel,
        strides=[1, 1, 1, 1],
        dilations=[1, 1, 1, 1],
        padding='SAME',
        data_format='NHWC'
    )
    
    # Erosion (dilation of negative)
    neg_x = 1.0 - x
    neg_dilated = tf.nn.dilation2d(
        input=neg_x,
        filters=kernel,
        strides=[1, 1, 1, 1],
        dilations=[1, 1, 1, 1],
        padding='SAME',
        data_format='NHWC'
    )
    eroded = 1.0 - neg_dilated
    
    # Morphological gradient
    boundary = dilated - eroded
    
    return boundary


def _distance_to_boundary(boundary, sigma=1.0):
    """Create distance transform weight map - FIXED VERSION"""
    # Convolve boundary with Gaussian kernel
    kernel_size = int(4 * sigma + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # Create Gaussian kernel
    x_coord = tf.range(kernel_size, dtype=tf.float32) - (kernel_size - 1) / 2
    gaussian_1d = tf.exp(-tf.pow(x_coord, 2) / (2 * tf.pow(sigma, 2)))
    gaussian_1d = gaussian_1d / tf.reduce_sum(gaussian_1d)
    
    # 2D Gaussian
    gaussian_2d = tf.tensordot(gaussian_1d, gaussian_1d, axes=0)
    gaussian_kernel = tf.reshape(gaussian_2d, (kernel_size, kernel_size, 1, 1))
    
    # Ensure boundary has correct shape
    if len(boundary.shape) == 3:
        boundary = tf.expand_dims(boundary, axis=-1)
    
    # Apply convolution
    distance_weight = tf.nn.conv2d(
        boundary,
        filters=gaussian_kernel,
        strides=[1, 1, 1, 1],
        padding='SAME'
    )
    
    # Normalize
    max_val = tf.reduce_max(distance_weight)
    distance_weight = distance_weight / (max_val + 1e-6)
    
    return distance_weight


def _boundary_aware_loss(y_true, y_pred, sigma=1.0, smooth=1e-6):
    """Boundary-aware loss - FIXED VERSION"""
    # Convert to binary
    y_true_bin = tf.cast(y_true > 0.5, tf.float32)
    y_pred_bin = tf.cast(y_pred > 0.5, tf.float32)
    
    # Extract boundary using morphological gradient
    boundary_true = _extract_boundary(y_true_bin)
    
    # Jika tidak ada boundary (empty mask), return 0
    has_boundary = tf.reduce_sum(boundary_true) > smooth
    if not has_boundary:
        return tf.constant(0.0, dtype=tf.float32)
    
    # Distance transform approximation
    distance_weight = _distance_to_boundary(boundary_true, sigma=sigma)
    
    # Boundary loss: weighted BCE near boundaries
    bce_near_boundary = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    
    # Expand dims if needed
    if len(distance_weight.shape) == 3:
        distance_weight = tf.expand_dims(distance_weight, axis=-1)
    
    weighted_bce = bce_near_boundary * tf.squeeze(distance_weight, axis=-1)
    
    # Additional: Hausdorff-like penalty
    fp = tf.clip_by_value(y_pred_bin - y_true_bin, 0, 1)
    fn = tf.clip_by_value(y_true_bin - y_pred_bin, 0, 1)
    
    hausdorff_penalty = tf.reduce_mean(fp * tf.squeeze(distance_weight, axis=-1)) + \
                        tf.reduce_mean(fn * tf.squeeze(distance_weight, axis=-1))
    
    boundary_loss = tf.reduce_mean(weighted_bce) + 0.5 * hausdorff_penalty
    
    return boundary_loss

def bce_tversky_boundary_simple(
    y_true, y_pred,
    alpha=0.3, beta=0.7, smooth=1e-6,
    bce_weight=0.4, tversky_weight=0.4, boundary_weight=0.2
):
    """SIMPLE BOUNDARY LOSS - NO Dilation2D, VERY STABLE"""
    
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
    
    # Check foreground
    has_fg = tf.cast(tf.reduce_sum(y_true, axis=[1, 2, 3]) > 0, tf.float32)
    has_fg_b = tf.reshape(has_fg, [-1, 1, 1, 1])
    
    # BCE
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred) * tf.squeeze(has_fg_b, axis=-1)
    bce = tf.math.divide_no_nan(tf.reduce_sum(bce), tf.reduce_sum(has_fg) + smooth)
    
    # Tversky
    tp = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    fp = tf.reduce_sum((1.0 - y_true) * y_pred, axis=[1, 2, 3])
    fn = tf.reduce_sum(y_true * (1.0 - y_pred), axis=[1, 2, 3])
    
    t = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    t = t * has_fg
    t = tf.math.divide_no_nan(tf.reduce_sum(t), tf.reduce_sum(has_fg) + smooth)
    tversky_loss = 1.0 - t
    
    # SIMPLE BOUNDARY: Gradient-based edge detection
    y_true_bin = tf.cast(y_true > 0.5, tf.float32)
    
    # Simple difference kernel
    kernel_x = tf.constant([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=tf.float32)
    kernel_y = tf.constant([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=tf.float32)
    
    kernel_x = tf.reshape(kernel_x, (3, 3, 1, 1))
    kernel_y = tf.reshape(kernel_y, (3, 3, 1, 1))
    
    grad_x = tf.nn.conv2d(y_true_bin, kernel_x, strides=[1, 1, 1, 1], padding='SAME')
    grad_y = tf.nn.conv2d(y_true_bin, kernel_y, strides=[1, 1, 1, 1], padding='SAME')
    
    edge_map = tf.sqrt(grad_x**2 + grad_y**2 + smooth)
    edge_map = tf.cast(edge_map > 0.05, tf.float32)
    
    # Only penalize errors near edges
    # edge_weight = edge_map * tf.squeeze(has_fg_b, axis=-1)
    # boundary_bce = tf.keras.losses.binary_crossentropy(y_true, y_pred) * edge_weight

    # Only penalize errors near edges
    edge_weight = edge_map * has_fg_b
    boundary_bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)


    # BCE output biasanya [B,H,W], jadi samakan rank dengan edge_weight
    boundary_bce = boundary_bce[..., tf.newaxis] * edge_weight
    
    boundary_loss = tf.math.divide_no_nan(
        tf.reduce_sum(boundary_bce),
        tf.reduce_sum(edge_weight) + smooth
    )
    
    # Combine
    total_loss = bce_weight * bce + tversky_weight * tversky_loss + boundary_weight * boundary_loss
    
    return total_loss

def combined_loss_with_boundary(y_true, y_pred):
    # Original loss Anda
    orig_loss = bce_tversky_ignore_empty_weight(y_true, y_pred)
    
    # Boundary loss (start with small weight)
    boundary_loss = bce_tversky_boundary_simple(
        y_true, y_pred,
        boundary_weight=0.15  # Start small
    )
    
    return orig_loss + boundary_loss

def bce_tversky_boundary_ignore_empty_weight(
    y_true, y_pred, 
    alpha=0.3, beta=0.7, smooth=1e-6, 
    bce_weight=0.3, tversky_weight=0.3, boundary_weight=0.2, focal_weight=0.2,
    focal_alpha=0.25, focal_gamma=2.0,
    boundary_sigma=1.0
):
    """Enhanced loss dengan boundary awareness - FIXED VERSION"""
    
    # Ensure float32
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
    
    # Check foreground presence
    has_fg = tf.cast(tf.reduce_sum(y_true, axis=[1, 2, 3]) > 0, tf.float32)
    has_fg_b = tf.reshape(has_fg, [-1, 1, 1, 1])
    
    # ========== 1. BCE Loss ==========
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred) * tf.squeeze(has_fg_b, axis=-1)
    bce = tf.math.divide_no_nan(tf.reduce_sum(bce), tf.reduce_sum(has_fg))
    
    # ========== 2. Tversky Loss ==========
    tp = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    fp = tf.reduce_sum((1.0 - y_true) * y_pred, axis=[1, 2, 3])
    fn = tf.reduce_sum(y_true * (1.0 - y_pred), axis=[1, 2, 3])
    
    t = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    t = t * has_fg
    t = tf.math.divide_no_nan(tf.reduce_sum(t), tf.reduce_sum(has_fg))
    tversky_loss = 1.0 - t
    
    # ========== 3. Boundary Loss ==========
    # Gunakan safe wrapper untuk boundary loss
    boundary_loss = tf.cond(
        tf.reduce_sum(has_fg) > 0,
        lambda: _boundary_aware_loss(y_true, y_pred, sigma=boundary_sigma, smooth=smooth),
        lambda: tf.constant(0.0, dtype=tf.float32)
    )
    boundary_loss = boundary_loss * tf.reduce_mean(has_fg)
    
    # ========== 4. Focal Loss ==========
    focal_bce = focal_alpha * tf.pow((1 - y_pred), focal_gamma) * bce
    focal_bce = tf.reduce_mean(focal_bce)
    
    # ========== Combine ==========
    total_loss = (
        bce_weight * bce + 
        tversky_weight * tversky_loss + 
        boundary_weight * boundary_loss +
        focal_weight * focal_bce
    )
    
    # Final safety check
    total_loss = tf.where(tf.math.is_nan(total_loss), tf.zeros_like(total_loss), total_loss)
    total_loss = tf.where(tf.math.is_inf(total_loss), tf.zeros_like(total_loss), total_loss)
    
    return total_loss

def enhanced_bce_tversky_loss(y_true, y_pred, alpha=0.3, beta=0.7, 
                             bce_weight=0.4, tversky_weight=0.6,
                             smooth=1e-3, gamma=1.5):
    """
    Enhanced BCE + Tversky Loss dengan improvements:
    - Dynamic weighting
    - Focal-style weighting untuk hard examples
    - Adaptive clip range
    - Entropy regularization
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    # Adaptive clip range
    pred_min = tf.reduce_min(y_pred)
    pred_max = tf.reduce_max(y_pred)
    clip_min = tf.maximum(1e-7, pred_min * 0.1)
    clip_max = tf.minimum(1.0 - 1e-7, pred_max * 1.1)
    y_pred = tf.clip_by_value(y_pred, clip_min, clip_max)
    
    # Check foreground presence
    fg_pixels = tf.reduce_sum(y_true, axis=[1, 2, 3])
    has_fg = tf.cast(fg_pixels > 1.0, tf.float32)
    has_fg_expanded = tf.reshape(has_fg, [-1, 1, 1, 1])
    
    # BCE dengan focal weighting
    bce_per_pixel = tf.keras.losses.binary_crossentropy(
        tf.expand_dims(y_true, axis=-1), 
        tf.expand_dims(y_pred, axis=-1)
    )
    
    # Focal weighting
    p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
    focal_weight = tf.pow(1 - p_t, gamma)
    focal_weight = tf.squeeze(focal_weight, axis=-1)
    
    weighted_bce = bce_per_pixel * focal_weight
    weighted_bce = tf.reduce_mean(weighted_bce, axis=[1, 2])
    weighted_bce = weighted_bce * has_fg
    
    bce_loss = tf.math.divide_no_nan(
        tf.reduce_sum(weighted_bce),
        tf.reduce_sum(has_fg) + smooth
    )
    
    # Tversky Loss dengan dynamic beta
    tp = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    fp = tf.reduce_sum((1.0 - y_true) * y_pred, axis=[1, 2, 3])
    fn = tf.reduce_sum(y_true * (1.0 - y_pred), axis=[1, 2, 3])
    
    # Dynamic beta berdasarkan class imbalance
    fg_ratio = fg_pixels / tf.cast(tf.size(y_true[0]), tf.float32)
    beta_dynamic = tf.where(
        fg_ratio < 0.01, 
        beta * 1.5,  # Lebih sensitif pada FN jika foreground kecil
        beta
    )
    
    tversky_numer = tp + smooth
    tversky_denom = tp + alpha * fp + beta_dynamic * fn + smooth
    tversky_index = tversky_numer / tversky_denom
    
    tversky_index = tversky_index * has_fg
    tversky_loss = 1.0 - tf.math.divide_no_nan(
        tf.reduce_sum(tversky_index),
        tf.reduce_sum(has_fg) + smooth
    )
    
    # Combine losses
    total_loss = bce_weight * bce_loss + tversky_weight * tversky_loss
    
    # Entropy regularization untuk mencegah overconfident
    entropy = - (y_pred * tf.math.log(y_pred + smooth) + 
                (1 - y_pred) * tf.math.log(1 - y_pred + smooth))
    entropy_reg = tf.reduce_mean(entropy) * 0.01
    
    return total_loss + entropy_reg




# def bce_tversky_ignore_empty(y_true, y_pred, alpha=0.3, beta=0.7, smooth=1e-6):
#     y_true = tf.cast(y_true, tf.float32)
#     y_pred = tf.cast(y_pred, tf.float32)

#     has_fg = tf.cast(tf.reduce_sum(y_true, axis=[1,2,3]) > 0, tf.float32)  # [B]
#     has_fg_b = tf.reshape(has_fg, [-1,1,1,1])  # broadcast

#     # BCE ditimbang nol jika slice kosong
#     bce = tf.keras.losses.binary_crossentropy(y_true, y_pred) * has_fg_b
#     bce = tf.math.divide_no_nan(tf.reduce_sum(bce), tf.reduce_sum(has_fg_b))

#     # Tversky (dirata-ratakan hanya pada batch yang punya FG)
#     tp = tf.reduce_sum(y_true * y_pred, axis=[1,2,3])
#     fp = tf.reduce_sum((1.0 - y_true) * y_pred, axis=[1,2,3])
#     fn = tf.reduce_sum(y_true * (1.0 - y_pred), axis=[1,2,3])
#     t  = (tp + smooth) / (tp + alpha*fp + beta*fn + smooth)
#     t  = t * has_fg
#     t  = tf.math.divide_no_nan(tf.reduce_sum(t), tf.reduce_sum(has_fg))
#     t_loss = 1.0 - t

#     return 0.5*bce + 0.5*t_loss


# --------- util jarak permukaan (NumPy/ SciPy) ---------
import scipy.ndimage as ndi  # <— pakai alias modul, bukan import nama lepas

def _surface_distances_numpy(y_true_bin, y_pred_bin, spacing=(1.0, 1.0)):
    y_true_bin = y_true_bin.astype(bool)
    y_pred_bin = y_pred_bin.astype(bool)

    H, W = y_true_bin.shape
    diag = np.linalg.norm(np.array([H*spacing[0], W*spacing[1]]), ord=2)

    if not y_true_bin.any() and not y_pred_bin.any():
        return np.array([], dtype=np.float32)
    if y_true_bin.any() and not y_pred_bin.any():
        return np.array([diag], dtype=np.float32)
    if y_pred_bin.any() and not y_true_bin.any():
        return np.array([diag], dtype=np.float32)

    struct = np.ones((3,3), dtype=bool)
    true_erode = ndi.binary_erosion(y_true_bin, structure=struct, border_value=0)
    pred_erode = ndi.binary_erosion(y_pred_bin, structure=struct, border_value=0)

    true_bd = y_true_bin ^ true_erode
    pred_bd = y_pred_bin ^ pred_erode
    if not true_bd.any():
        true_bd = y_true_bin
    if not pred_bd.any():
        pred_bd = y_pred_bin

    # EDT jarak ke complement boundary
    dt_true = ndi.distance_transform_edt(~true_bd, sampling=spacing)
    dt_pred = ndi.distance_transform_edt(~pred_bd, sampling=spacing)

    d_pred_to_true = dt_true[pred_bd]
    d_true_to_pred = dt_pred[true_bd]
    return np.concatenate([d_pred_to_true, d_true_to_pred]).astype(np.float32)

def _hd95_asd_batch_numpy(y_true, y_pred, threshold=0.5, spacing=(1.0, 1.0)):
    y_true = (y_true >= 0.5).astype(np.uint8)
    y_pred = (y_pred >= threshold).astype(np.uint8)
    hd_list, asd_list = [], []
    B = y_true.shape[0]
    for b in range(B):
        gt = y_true[b, ..., 0]
        pr = y_pred[b, ..., 0]
        dists = _surface_distances_numpy(gt, pr, spacing=spacing)
        if dists.size == 0:
            hd_list.append(0.0); asd_list.append(0.0)
        else:
            hd_list.append(np.percentile(dists, 95))
            asd_list.append(float(np.mean(dists)))
    return np.mean(hd_list).astype(np.float32), np.mean(asd_list).astype(np.float32)

def make_hd95_metric(threshold=0.5, spacing=(1.0, 1.0), name="hd95"):
    def hd95_metric(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        hd95, _ = tf.numpy_function(
            func=lambda yt, yp: _hd95_asd_batch_numpy(yt, yp, threshold, spacing),
            inp=[y_true, y_pred],
            Tout=(tf.float32, tf.float32)
        )
        hd95.set_shape(())
        return hd95
    hd95_metric.__name__ = name
    return hd95_metric

def make_asd_metric(threshold=0.5, spacing=(1.0, 1.0), name="asd"):
    def asd_metric(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        _, asd = tf.numpy_function(
            func=lambda yt, yp: _hd95_asd_batch_numpy(yt, yp, threshold, spacing),
            inp=[y_true, y_pred],
            Tout=(tf.float32, tf.float32)
        )
        asd.set_shape(())
        return asd
    asd_metric.__name__ = name
    return asd_metric