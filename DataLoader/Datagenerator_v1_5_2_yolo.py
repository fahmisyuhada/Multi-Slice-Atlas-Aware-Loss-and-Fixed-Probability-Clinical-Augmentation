import os
import cv2
import glob
import PIL
import shutil
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from skimage import data
from skimage.util import montage
import skimage.transform as skTrans
from skimage.transform import rotate
from skimage.transform import resize
from PIL import Image, ImageOps


# neural imaging

import nibabel as nib
import warnings

import gc
# ml libs
import keras
import keras.backend as K
from keras.callbacks import CSVLogger
import tensorflow as tf
from tensorflow.keras.utils import plot_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras.models import *
from tensorflow.keras.layers import *
from tensorflow.keras.optimizers import *
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping, TensorBoard
# from tensorflow.keras.layers.experimental import preprocessing

from tensorflow.keras import layers

from DataLoader.Augmentation import AgumentationFunction_V4
import importlib
importlib.reload(AgumentationFunction_V4)
from DataLoader.Augmentation import AgumentationFunction_V4

import modul.reslicing as rs

def constrained_dilation(mask_small, mask_bound, dilation_size=5):
    # Kernel untuk dilatasi
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                       (dilation_size, dilation_size))

    dilated = cv2.dilate(mask_small.astype(np.uint8), kernel)

    # Batasi area: agar tidak keluar mandibula
    constrained = np.logical_and(dilated, mask_bound).astype(np.uint8)

    return constrained


def process_mandible_mask(path):
    nii = nib.load(path)
    mask = nii.get_fdata()  # shape (512, 512, N)
    mask = (mask > 0).astype(np.uint8)

    H, W, N = mask.shape
    processed = np.zeros((128, 128, N), dtype=np.uint8)

    for i in range(N):
        m = mask[:, :, i]

        # --- 1. Dilatasi per-slice dengan batasan sama (mandible slice itu sendiri) ---
        dilated = constrained_dilation(m, m, dilation_size=5)

        # --- 2. Resize ke 128x128 (nearest agar tidak hilang organ kecil) ---
        resized = cv2.resize(dilated, (128, 128), interpolation=cv2.INTER_NEAREST)

        processed[:, :, i] = resized

    return processed


def robust_normalize(volume):
    volume = volume.astype(np.float32)
    v_mean = np.mean(volume)
    v_std = np.std(volume)
    
    # Normalisasi menggunakan standar deviasi
    if v_std > 0:
        volume = (volume - v_mean) / v_std
    else:
        volume = np.zeros_like(volume, dtype=np.float32)  # jika tidak ada variasi (std = 0)

    # Setelah normalisasi ke distribusi standar (mean = 0, std = 1), normalisasi ke rentang [0, 1]
    v_min = np.min(volume)
    v_max = np.max(volume)
    
    if v_max > v_min:
        volume = (volume - v_min) / (v_max - v_min)  # Membawa data ke dalam rentang [0, 1]
    else:
        volume = np.zeros_like(volume, dtype=np.float32)  # Jika max = min, set volume ke 0

    return volume

def safe_resize_mask(mask_512, dilation_size=1, dilated = False):
    # if dilated:
    #     # STEP 1: Pertebal dulu
    #     kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
    #                                     (dilation_size, dilation_size))
    #     mask_512 = cv2.dilate(mask_512.astype(np.uint8), kernel)

    
    # STEP 2: Resize ke 128
    resized = cv2.resize(mask_512, (128,128), interpolation=cv2.INTER_NEAREST)

    return resized


# ============================================================================
# BARU: GENERATE TARGET DETEKSI (YOLO-style) DARI SATU SLICE MASK
# ============================================================================
def mask_to_bbox_targets_single(mask_slice, grid_size=8, img_size=128):
    """
    Konversi SATU slice mask (H, W) biner (>0 = foreground) menjadi target
    grid ala YOLO:
    - objectness_target: (grid_size, grid_size, 1) -> 1 jika grid cell itu
      memuat center bounding box foreground, 0 jika tidak.
    - bbox_target: (grid_size, grid_size, 4) -> (dx, dy, dw, dh), HANYA
      valid di cell yang objectness=1.

    Dipanggil per-slice setelah augmentasi (rotasi dll) selesai, supaya
    target bbox selalu konsisten dengan mask yang SUDAH diaugmentasi
    (bukan mask original sebelum rotasi).
    """
    cell_size = img_size / grid_size
    objectness_target = np.zeros((grid_size, grid_size, 1), dtype=np.float32)
    bbox_target = np.zeros((grid_size, grid_size, 4), dtype=np.float32)

    ys, xs = np.where(mask_slice > 0)
    if len(ys) == 0:
        return objectness_target, bbox_target

    y_min, y_max = ys.min(), ys.max()
    x_min, x_max = xs.min(), xs.max()
    box_cx = (x_min + x_max) / 2.0
    box_cy = (y_min + y_max) / 2.0
    box_w = (x_max - x_min) + 1
    box_h = (y_max - y_min) + 1

    gi = int(box_cx // cell_size)
    gj = int(box_cy // cell_size)
    gi = min(max(gi, 0), grid_size - 1)
    gj = min(max(gj, 0), grid_size - 1)

    objectness_target[gj, gi, 0] = 1.0
    dx = (box_cx - gi * cell_size) / cell_size
    dy = (box_cy - gj * cell_size) / cell_size
    dw = box_w / img_size
    dh = box_h / img_size
    bbox_target[gj, gi, :] = [dx, dy, dw, dh]

    return objectness_target, bbox_target


def mask_batch_to_bbox_targets(y_batch, grid_size=8, img_size=128):
    """
    y_batch: (N, H, W, 1) atau (N, H, W) -> batch mask segmentasi
    Return:
    - objectness_batch: (N, grid_size, grid_size, 1)
    - bbox_batch      : (N, grid_size, grid_size, 4)
    """
    if y_batch.ndim == 4:
        y_batch = y_batch[..., 0]

    n = y_batch.shape[0]
    objectness_batch = np.zeros((n, grid_size, grid_size, 1), dtype=np.float32)
    bbox_batch = np.zeros((n, grid_size, grid_size, 4), dtype=np.float32)

    for i in range(n):
        obj_t, bbox_t = mask_to_bbox_targets_single(
            y_batch[i], grid_size=grid_size, img_size=img_size
        )
        objectness_batch[i] = obj_t
        bbox_batch[i] = bbox_t

    return objectness_batch, bbox_batch


from medpy.metric.binary import hd95, assd
# there are 155 slices per volume
# to start at 5 and use 145 slices means we will skip the first 5 and last 5
VOLUME_SLICES = 64
VOLUME_START_AT = 0 # first slice of volume that we will include
TRAIN_DATASET_PATH = '../DATASET/ROI/'
IMG_SIZE = 128
class DataGenerator(keras.utils.Sequence):
    'Generates data for Keras'
    def __init__(self, 
                 list_IDs, 
                 dim=(IMG_SIZE,IMG_SIZE), 
                 batch_size = 1, 
                 n_channels = 1, 
                 shuffle=True,
                 augment=False,
                 dataset_name='',
                 generate_detection_targets=False,   # BARU
                 detection_grid_size=8):              # BARU
        'Initialization'
        self.dim = dim
        self.batch_size = batch_size
        self.list_IDs = list_IDs
        self.n_channels = n_channels
        pin_memory='gpu'
        num_workers=2,
        self.augment = augment
        self.epoch = 0
        self.shuffle = shuffle
        self.dataset_name = dataset_name

        # BARU: flag untuk mengaktifkan target deteksi (YOLO head).
        # Default False -> generator berperilaku PERSIS seperti versi asli,
        # jadi tetap kompatibel untuk training baseline (UNET2D biasa).
        self.generate_detection_targets = generate_detection_targets
        self.detection_grid_size = detection_grid_size
        
        global TRAIN_DATASET_PATH
        if self.dataset_name == 'segrep':
            TRAIN_DATASET_PATH = '../DATASET/Segrap_mandible/'
        if self.dataset_name == 'pddca':
            TRAIN_DATASET_PATH = '../DATASET/ROI/'
        if self.dataset_name == 'segrep_pddca':
            TRAIN_DATASET_PATH = '../DATASET/SEGREP_PDDCA/'
        # Cache management
        self.cache = {}
        self._unique_cases = sorted({case_id for case_id, _ in list_IDs})
        
        # Initialize
        if batch_size > 0 and len(list_IDs) > 0:
            self._build_cache()
            
        self.on_epoch_end()
        # no=0
        # for i in list_IDs:
        #     print(no,"-",i,"-",self.list_IDs[i], end=" | ")
        #     no+=1

    # ======================= CACHE BUILDING =======================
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
        img_path = os.path.join(case_path, 'img_roi.nii')
        seg_path = os.path.join(case_path, 'Mandible_roi.nii')
        
        
        list = ['0522c0001', '0522c0003','0522c0002','0522c0017']

        list_flip_img = ['0522c0161']
        list_flip_gt = []
        # 1. load raw volume
        img_raw = nib.load(img_path).get_fdata()
        seg_raw = nib.load(seg_path).get_fdata()

        img_raw, seg_raw = rs.reslice_pair(img_raw, seg_raw, target_slices=64)

        img_raw = img_raw.get_fdata().astype(np.float32)
        seg_raw = seg_raw.get_fdata().astype(np.float32)

        seg_resize = safe_resize_mask(seg_raw, dilated=self.augment)
        
        # Extract dan resize slices
        img_slices = []
        seg_slices = []
        

        if case_id in list:
            # print(case_id+" -- flip")
            for j in range(VOLUME_SLICES):
                z = min(j + VOLUME_START_AT, img_raw.shape[2] - 1)
                
                img_slice = cv2.flip(cv2.resize(img_raw[:, :, z], 
                                    (IMG_SIZE, IMG_SIZE)),1)
                seg_slice = cv2.flip(seg_resize[:, :, z],1)
                
                img_slices.append(img_slice)
                seg_slices.append(seg_slice)
        elif case_id in list_flip_img:
            # print(case_id+" -- flip")
            for j in range(VOLUME_SLICES):
                z = min(j + VOLUME_START_AT, img_raw.shape[2] - 1)
                
                img_slice = cv2.flip(cv2.resize(img_raw[:, :, z], 
                                    (IMG_SIZE, IMG_SIZE)),1)
                seg_slice = seg_resize[:, :, z]
                
                img_slices.append(img_slice)
                seg_slices.append(seg_slice)
        else:
            # print(case_id)
            for j in range(VOLUME_SLICES):
                z = min(j + VOLUME_START_AT, img_raw.shape[2] - 1)
                
                img_slice = cv2.resize(img_raw[:, :, z], 
                                    (IMG_SIZE, IMG_SIZE))
                seg_slice = seg_resize[:, :, z]
                
                img_slices.append(img_slice)
                seg_slices.append(seg_slice)
        
        # Stack slices
        img_vol = np.stack(img_slices, axis=0)
        seg_vol = np.stack(seg_slices, axis=0)
        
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

    def _build_small_cache(self):
        """
        Untuk tiap case_id unik, load NIFTI sekali,
        normalize, ambil 128 slice, resize ke 128x128.
        Simpan di cache: (S, H, W).
        """
        print("make cache")
        unique_cases = sorted({case_id for case_id, _mode in self.list_IDs})
        print(unique_cases)
        for case_id in unique_cases:
            print("membuat chache")
            if case_id in self.cache:
                continue

            case_path = os.path.join(TRAIN_DATASET_PATH, case_id)
            img_path  = os.path.join(case_path, 'img_crop.nii')
            seg_path  = os.path.join(case_path, 'Mandible_crop.nii')

            # 1. load raw volume
            img_raw = nib.load(img_path).get_fdata()
            seg_raw = nib.load(seg_path).get_fdata()

            img_raw, seg_raw = rs.reslice_pair(img_raw, seg_raw, target_slices=64)

            img_raw = img_raw.get_fdata().astype(np.float32)
            seg_raw = seg_raw.get_fdata().astype(np.float32)

            # 2. normalisasi citra
            img_raw = robust_normalize(img_raw)

            seg_resize = safe_resize_mask(seg_raw, dilated=self.augment)

            # 3. ambil 128 slice mulai VOLUME_START_AT, resize ke 128x128
            img_slices = []
            seg_slices = []
            for j in range(VOLUME_SLICES):
                z = j + VOLUME_START_AT

                sl_img = cv2.resize(img_raw[:, :, z],
                                    (IMG_SIZE, IMG_SIZE))
                sl_seg = cv2.resize(seg_resize[:, :, z],
                                    (IMG_SIZE, IMG_SIZE),
                                    interpolation=cv2.INTER_NEAREST)

                img_slices.append(sl_img)
                seg_slices.append(sl_seg)

            img_slices = np.stack(img_slices, axis=0)  # (S, H, W)
            seg_slices = np.stack(seg_slices, axis=0)

            # mapping label (seperti kode lama)
            seg_slices[seg_slices == 2] = 1
            seg_slices[seg_slices == 4] = 3

            # buang raw besar, bebaskan RAM
            del img_raw, seg_raw
            gc.collect()

            self.cache[case_id] = {
                "img": img_slices,
                "seg": seg_slices
            }

    
    
    def __len__(self):
        'Denotes the number of batches per epoch'
        return int(np.floor(len(self.list_IDs) / self.batch_size))

    def __getitem__(self, index):
        'Generate one batch of data'
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        Batch_ids = [self.list_IDs[k] for k in indexes]
        
        # Generate data
        X, y = self.__data_generation(Batch_ids, index)

        # BARU: kalau target deteksi diaktifkan, hasilkan objectness+bbox
        # dari mask y yang SUDAH final (setelah augmentasi), lalu kembalikan
        # sebagai dict multi-output sesuai nama output di UNET2D_YOLO_Attention.
        if self.generate_detection_targets:
            obj_target, bbox_target = mask_batch_to_bbox_targets(
                y, grid_size=self.detection_grid_size, img_size=self.dim[0]
            )
            y_out = {
                'segmentation_output': y,
                'det_head_objectness': obj_target,
                'det_head_bbox': bbox_target,
            }
            return X, y_out

        return X, y

    def on_epoch_end(self):
        'Updates indexes after each epoch'
        self.epoch += 1
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle == True:
            np.random.shuffle(self.indexes)


    from skimage.transform import rotate


    def rotate_image(self, img, derajat):
        img1 = rotate(
            img, angle=derajat, resize=False,
            order=1, mode='constant', cval=0.0,
            preserve_range=True, clip=False
        ).astype(np.float32)

        return img1
    
    def rotate_mask(self, mask, derajat):
        mask_rot = rotate(
            mask,
            angle=derajat,
            resize=False,
            order=0,            # NEAREST NEIGHBOR
            mode='constant',
            cval=0,
            preserve_range=True
        )
        return mask_rot.astype(np.uint8)


    def __data_generation(self, Batch_ids, index):
        'Generates data containing batch_size samples' # X : (n_samples, *dim, n_channels)
        S = VOLUME_SLICES
        H, W = self.dim

        X = np.zeros((self.batch_size * S, H, W, self.n_channels), dtype=np.float32)
        y = np.zeros((self.batch_size * S, H, W), dtype=np.float32)

        for b_idx, (case_id, mode) in enumerate(Batch_ids):
            cached = self.cache[case_id]
            img_vol = cached["img"].copy()  # (S, H, W)
            seg_vol = cached["seg"].copy()  # (S, H, W)
            if self.augment:
                if mode == 'none':
                    X[:,:,:,0] = img_vol
                    y = seg_vol
                elif mode == 'rotate-axial-3':
                    derajat_rotate = 3
                    for j in range(VOLUME_SLICES):
                        X[j,:,:,0] = self.rotate_image(img_vol[j,:,:],derajat_rotate)
                        y[j] = self.rotate_mask(seg_vol[j,:,:],derajat_rotate)
                    X[:,:,:,0], y = AgumentationFunction_V4.AugmentData(X[:,:,:,0],y, mode='progressive', epoch=50)
                elif mode == 'rotate-axial-min-3':
                    derajat_rotate = -3
                    for j in range(VOLUME_SLICES):
                        X[j,:,:,0] = self.rotate_image(img_vol[j,:,:],derajat_rotate)
                        y[j] = self.rotate_mask(seg_vol[j,:,:],derajat_rotate)
                    X[:,:,:,0], y = AgumentationFunction_V4.AugmentData(X[:,:,:,0],y, mode='progressive', epoch=50)
                elif mode == 'rotate-axial-5':
                    derajat_rotate = 5
                    for j in range(VOLUME_SLICES):
                        X[j,:,:,0] = self.rotate_image(img_vol[j,:,:],derajat_rotate)
                        y[j] = self.rotate_mask(seg_vol[j,:,:],derajat_rotate)
                    X[:,:,:,0], y = AgumentationFunction_V4.AugmentData(X[:,:,:,0],y, mode='progressive', epoch=50)
                elif mode == 'rotate-axial-min-5':
                    derajat_rotate = -5
                    for j in range(VOLUME_SLICES):
                        X[j,:,:,0] = self.rotate_image(img_vol[j,:,:],derajat_rotate)
                        y[j] = self.rotate_mask(seg_vol[j,:,:],derajat_rotate)
                    X[:,:,:,0], y = AgumentationFunction_V4.AugmentData(X[:,:,:,0],y, mode='progressive', epoch=50)
                elif mode == 'rotate-sagital-3':
                    derajat_rotate = 3
                    X[:,:,:,0] = img_vol
                    y = seg_vol
                    for ii in range(X.shape[1]):
                        X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                        y[:,ii,:] = self.rotate_mask(y[:,ii,:],derajat_rotate)
                    X[:,:,:,0], y = AgumentationFunction_V4.AugmentData(X[:,:,:,0],y, mode='progressive', epoch=50)
                elif mode == 'rotate-sagital-min-3':
                    derajat_rotate = -3
                    X[:,:,:,0] = img_vol
                    y = seg_vol
                    for ii in range(X.shape[1]):
                        X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                        y[:,ii,:] = self.rotate_mask(y[:,ii,:],derajat_rotate)
                    X[:,:,:,0], y = AgumentationFunction_V4.AugmentData(X[:,:,:,0],y, mode='progressive', epoch=50)
                elif mode == 'rotate-sagital-5':
                    derajat_rotate = 5
                    X[:,:,:,0] = img_vol
                    y = seg_vol
                    for ii in range(X.shape[1]):
                        X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                        y[:,ii,:] = self.rotate_mask(y[:,ii,:],derajat_rotate)
                    X[:,:,:,0], y = AgumentationFunction_V4.AugmentData(X[:,:,:,0],y, mode='progressive', epoch=50)
                elif mode == 'rotate-sagital-min-5':
                    derajat_rotate = -5
                    X[:,:,:,0] = img_vol
                    y = seg_vol
                    for ii in range(X.shape[1]):
                        X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                        y[:,ii,:] = self.rotate_mask(y[:,ii,:],derajat_rotate)
                    X[:,:,:,0], y = AgumentationFunction_V4.AugmentData(X[:,:,:,0],y, mode='progressive', epoch=50)
                elif mode == 'rotate-coronal-3':
                    derajat_rotate = 3
                    X[:,:,:,0] = img_vol
                    y = seg_vol
                    for ii in range(X.shape[2]):
                        X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                        y[:,:,ii] = self.rotate_mask(y[:,:,ii],derajat_rotate)
                    X[:,:,:,0], y = AgumentationFunction_V4.AugmentData(X[:,:,:,0],y, mode='progressive', epoch=50)
                elif mode == 'rotate-coronal-min-3':
                    derajat_rotate = -3
                    X[:,:,:,0] = img_vol
                    y = seg_vol
                    for ii in range(X.shape[2]):
                        X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                        y[:,:,ii] = self.rotate_mask(y[:,:,ii],derajat_rotate)
                    X[:,:,:,0], y = AgumentationFunction_V4.AugmentData(X[:,:,:,0],y, mode='progressive', epoch=50)
                elif mode == 'rotate-coronal-5':
                    derajat_rotate = 5
                    X[:,:,:,0] = img_vol
                    y = seg_vol
                    for ii in range(X.shape[2]):
                        X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                        y[:,:,ii] = self.rotate_mask(y[:,:,ii],derajat_rotate)
                    X[:,:,:,0], y = AgumentationFunction_V4.AugmentData(X[:,:,:,0],y, mode='progressive', epoch=50)
                elif mode == 'rotate-coronal-min-5':
                    derajat_rotate = -5
                    X[:,:,:,0] = img_vol
                    y = seg_vol
                    for ii in range(X.shape[2]):
                        X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                        y[:,:,ii] = self.rotate_mask(y[:,:,ii],derajat_rotate)
                    X[:,:,:,0], y = AgumentationFunction_V4.AugmentData(X[:,:,:,0],y, mode='progressive', epoch=50)

            else:
                X[:,:,:,0] = img_vol
                y = seg_vol

        y[y==2] = 1;
        y[y==4] = 3;
        Y = np.expand_dims(y, axis=-1)  # (batch_size * slices, 128, 128, 1)

        X[:,:,:,0] = robust_normalize(X[:,:,:,0])
        return X/np.max(X), Y