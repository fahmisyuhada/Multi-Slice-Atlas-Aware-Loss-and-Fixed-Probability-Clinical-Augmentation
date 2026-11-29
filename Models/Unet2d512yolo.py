import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, UpSampling2D, Dropout, concatenate,
    BatchNormalization, Multiply, Resizing, Lambda
)
from tensorflow.keras.models import Model
import numpy as np


# ============================================================================
# DETECTION HEAD (bergaya YOLO, 1 skala, ditempel di bottleneck)
# ============================================================================

def build_detection_head(feature_map, grid_size=8, name_prefix="det_head"):
    """
    feature_map: bottleneck U-Net (drop5), shape (B, 8, 8, 512) untuk IMG_SIZE=128
    Output:
    - objectness: (B, grid_size, grid_size, 1)  -> ada mandibula di cell ini?
    - bbox_pred : (B, grid_size, grid_size, 4)  -> (dx, dy, dw, dh) offset
    """
    x = Conv2D(64, 3, padding='same', activation='relu',
               name=f"{name_prefix}_conv1")(feature_map)
    x = BatchNormalization(name=f"{name_prefix}_bn1")(x)
    x = Conv2D(32, 3, padding='same', activation='relu',
               name=f"{name_prefix}_conv2")(x)

    # Bottleneck sudah 8x8 (untuk IMG_SIZE=128), jadi Resizing ini idealnya
    # no-op. Tetap disertakan untuk jaga-jaga kalau IMG_SIZE diganti nanti.
    x = Resizing(grid_size, grid_size, name=f"{name_prefix}_resize")(x)

    objectness = Conv2D(1, 1, activation='sigmoid',
                         name="det_head_objectness")(x)
    bbox_pred = Conv2D(4, 1, activation='linear',
                        name="det_head_bbox")(x)

    return objectness, bbox_pred


# ============================================================================
# ATTENTION GATE — objectness map dipakai untuk menggerbang skip-connection
# ============================================================================

def apply_detection_attention(skip_feature, objectness_map, name_prefix):
    """
    Upsample objectness_map (grid kecil) ke resolusi skip_feature, lalu
    dipakai sebagai RESIDUAL/ADDITIVE gate: skip_feature * (1 + attn).

    PERBAIKAN dari versi sebelumnya (skip_feature * (attn*0.9+0.1)):
    formula lama bersifat MULTIPLICATIVE MURNI — bahkan di awal training
    saat objectness map masih acak/belum akurat, sinyal skip connection
    tetap langsung DIKALIKAN TURUN (skala 0.1-1.0), sehingga bisa merusak
    fitur boundary sejak epoch 1 dan menurunkan Dice dibanding baseline
    (baseline U-Net biasa mencapai val_dice 0.90+, versi attention lama
    hanya ~0.87).

    Formula baru (1 + attn) bersifat ADDITIVE/RESIDUAL: area yang TIDAK
    terdeteksi tetap dapat skala 1.0 (sinyal asli utuh, sama seperti
    baseline), sementara area yang TERDETEKSI mendapat PENGUATAN ekstra
    (skala hingga 2.0). Jauh lebih aman di awal training karena attention
    yang belum akurat tidak bisa merusak sinyal, hanya gagal menguatkan.
    """
    target_h = skip_feature.shape[1]
    target_w = skip_feature.shape[2]

    attn = Resizing(target_h, target_w, interpolation='bilinear',
                     name=f"{name_prefix}_upsample")(objectness_map)
    attn_residual = Lambda(lambda t: 1.0 + t,
                            name=f"{name_prefix}_residual")(attn)

    gated = Multiply(name=f"{name_prefix}_gate")([skip_feature, attn_residual])
    return gated


# ============================================================================
# UNET2D + YOLO ATTENTION
# ============================================================================

def UNET2D(inputs, ker_init='he_normal', dropout=0.2,
           grid_size=8, use_detection_attention=True):
    """
    Parameter TAMBAHAN dari versi asli:
    - grid_size: ukuran grid detection head (default 8, cocok untuk
      IMG_SIZE=128 dengan 4x pooling -> bottleneck 8x8)
    - use_detection_attention: kalau False, model berperilaku PERSIS seperti
      UNET2D_512 original kamu (untuk perbandingan baseline vs proposed
      di eksperimen ablation)

    CATATAN DESAIN (v2, setelah evaluasi awal menunjukkan Dice turun
    dibanding baseline 0.90+):
    - Attention gate HANYA diterapkan di 2 level terdalam (conv3 16x16,
      conv2 32x32) yang dekat bottleneck. Level dangkal (conv_l2 64x64,
      conv1 128x128) yang membawa detail boundary dibiarkan identik
      dengan baseline, TIDAK digating.
    - Gating memakai formula residual/additive skip*(1+attn), bukan
      multiplicative skip*attn — supaya di awal training, saat objectness
      map belum akurat, sinyal skip connection tidak ikut tertekan.

    OUTPUT:
    - Kalau use_detection_attention=True  -> Model dengan 3 output:
        [segmentation_output, det_head_objectness, det_head_bbox]
      (perlu penyesuaian compile() dan DataGenerator, lihat catatan di bawah)
    - Kalau use_detection_attention=False -> Model 1 output, identik dengan
      UNET2D_512 original kamu (backward compatible)
    """

    input_layer = Input(inputs)

    conv1 = Conv2D(32, 3, activation='relu', padding='same', kernel_initializer=ker_init)(input_layer)
    conv1 = Conv2D(32, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv1)

    pool = MaxPooling2D(pool_size=(2, 2))(conv1)
    conv_l2 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer=ker_init)(pool)
    conv_l2 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv_l2)

    pool1 = MaxPooling2D(pool_size=(2, 2))(conv_l2)
    conv2 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer=ker_init)(pool1)
    conv2 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv2)

    pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)
    conv3 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer=ker_init)(pool2)
    conv3 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv3)

    pool4 = MaxPooling2D(pool_size=(2, 2))(conv3)
    conv5 = Conv2D(512, 3, activation='relu', padding='same', kernel_initializer=ker_init)(pool4)
    conv5 = Conv2D(512, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv5)
    drop5 = Dropout(dropout)(conv5)

    # ------------------------------------------------------------------
    # DETECTION HEAD disisipkan di bottleneck (drop5, sudah 8x8 untuk
    # IMG_SIZE=128 -> match langsung dengan grid_size default)
    # ------------------------------------------------------------------
    if use_detection_attention:
        objectness, bbox_pred = build_detection_head(drop5, grid_size=grid_size)

    up7 = Conv2D(256, 2, activation='relu', padding='same', kernel_initializer=ker_init)(UpSampling2D(size=(2, 2))(drop5))
    if use_detection_attention:
        conv3_gated = apply_detection_attention(conv3, objectness, name_prefix="attn_lvl3")
        merge7 = concatenate([conv3_gated, up7], axis=3)
    else:
        merge7 = concatenate([conv3, up7], axis=3)
    conv7 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer=ker_init)(merge7)
    conv7 = Conv2D(256, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv7)

    up8 = Conv2D(128, 2, activation='relu', padding='same', kernel_initializer=ker_init)(UpSampling2D(size=(2, 2))(conv7))
    if use_detection_attention:
        conv2_gated = apply_detection_attention(conv2, objectness, name_prefix="attn_lvl2")
        merge8 = concatenate([conv2_gated, up8], axis=3)
    else:
        merge8 = concatenate([conv2, up8], axis=3)
    conv8 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer=ker_init)(merge8)
    conv8 = Conv2D(128, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv8)

    up9 = Conv2D(64, 2, activation='relu', padding='same', kernel_initializer=ker_init)(UpSampling2D(size=(2, 2))(conv8))
    # PERBAIKAN: gating TIDAK diterapkan di level ini lagi. Level ini
    # (64x64, conv_l2) membawa detail boundary yang cukup halus; gating di
    # sini terbukti menurunkan Dice dibanding baseline. Skip connection
    # dibiarkan identik dengan U-Net original.
    merge9 = concatenate([conv_l2, up9], axis=3)
    conv9 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer=ker_init)(merge9)
    conv9 = Conv2D(64, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv9)

    up = Conv2D(32, 2, activation='relu', padding='same', kernel_initializer=ker_init)(UpSampling2D(size=(2, 2))(conv9))
    # PERBAIKAN: sama seperti di atas — level paling dangkal (128x128,
    # conv1) dibiarkan identik dengan baseline, tidak digating sama sekali.
    merge = concatenate([conv1, up], axis=3)
    conv_final = Conv2D(32, 3, activation='relu', padding='same', kernel_initializer=ker_init)(merge)
    conv_final = Conv2D(32, 3, activation='relu', padding='same', kernel_initializer=ker_init)(conv_final)

    prior_logit = np.log(0.001 / (1 - 0.001))
    seg_output = Conv2D(1, 1, activation='sigmoid',
                         bias_initializer=tf.keras.initializers.Constant(prior_logit),
                         name='segmentation_output')(conv_final)

    if use_detection_attention:
        return Model(inputs=input_layer,
                     outputs=[seg_output, objectness, bbox_pred],
                     name="UNET2D_YOLO_Attention")
    else:
        return Model(inputs=input_layer, outputs=seg_output, name="UNET2D_512")