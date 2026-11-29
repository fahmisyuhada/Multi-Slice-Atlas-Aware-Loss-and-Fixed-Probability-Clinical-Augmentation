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
import random
from scipy.ndimage import rotate as scipy_rotate

# neural imaging
import nibabel as nib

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

from tensorflow.keras import layers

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


def safe_resize_mask(mask_512, dilation_size=3):
    # STEP 1: Pertebal dulu
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (dilation_size, dilation_size))
    dilated = cv2.dilate(mask_512.astype(np.uint8), kernel)

    # STEP 2: Resize ke 128
    resized = cv2.resize(dilated, (128,128), interpolation=cv2.INTER_NEAREST)

    return resized

from medpy.metric.binary import hd95, assd
# there are 155 slices per volume
# to start at 5 and use 145 slices means we will skip the first 5 and last 5
VOLUME_SLICES = 128
VOLUME_START_AT = 60 # first slice of volume that we will include
TRAIN_DATASET_PATH = './nii_pddca_reslice_512_512_256/'
IMG_SIZE = 128

def apply_rotation_augmentation(image, mask):
    """
    Menerapkan rotasi acak HANYA dengan sudut -3 atau +3 derajat
    
    Parameters:
    -----------
    image : numpy array (128, 128) - gambar CT slice
    mask : numpy array (128, 128) - mask segmentasi
    
    Returns:
    --------
    rotated_image, rotated_mask
    """
    # Pilih sudut acak: HANYA -3 atau +3 derajat
    angle = random.choice([-3, 3])
    
    # Rotasi gambar dengan interpolasi linear
    rotated_image = scipy_rotate(image, angle, axes=(0, 1), reshape=False,
                                mode='constant', cval=image.min())
    
    # Rotasi mask dengan interpolasi nearest neighbor (order=0) untuk mempertahankan nilai biner
    rotated_mask = scipy_rotate(mask, angle, axes=(0, 1), reshape=False,
                               order=0, mode='constant', cval=0)
    
    return rotated_image, rotated_mask

def rotate_3d_all_planes(volume, mask, angle_choices=(-3, 3)):
    """
    Rotasi 3D berurutan di axial, coronal, sagittal (semuanya).
    Hati hati: makin banyak transformasi, makin besar distorsi kumulatif.
    """
    assert volume.ndim == 3 and mask.ndim == 3

    planes_seq = [
        ("axial", (1, 2)),
        ("coronal", (0, 2)),
        ("sagittal", (0, 1)),
    ]

    vol, msk = volume, mask
    applied = []

    for name, ax in planes_seq:
        angle = random.choice(angle_choices)

        vol = scipy_rotate(
            vol, angle=angle, axes=ax, reshape=False,
            order=1, mode="constant", cval=float(vol.min())
        )
        msk = scipy_rotate(
            msk, angle=angle, axes=ax, reshape=False,
            order=0, mode="constant", cval=0
        )
        msk = (msk > 0.5).astype(mask.dtype)
        applied.append((name, angle))

    return vol, msk, applied

class DataGenerator(keras.utils.Sequence):
    'Generates data for Keras'
    def __init__(self, list_IDs, dim=(IMG_SIZE,IMG_SIZE), batch_size = 1, n_channels = 1, 
                 shuffle=True, augment=False, rotation_augment=False, augmentation_prob=0.5):
        'Initialization'
        self.dim = dim
        self.batch_size = batch_size
        self.list_IDs = list_IDs
        self.n_channels = n_channels
        self.shuffle = shuffle
        self.augment = augment
        self.rotation_augment = rotation_augment
        self.augmentation_prob = augmentation_prob
        
        self.on_epoch_end()
        
        print(f"DataGenerator initialized with {len(list_IDs)} samples")
        print(f"Augmentation enabled: {augment}")
        print(f"Rotation augmentation: {rotation_augment}")
        print(f"Augmentation probability: {augmentation_prob}")

    def __len__(self):
        'Denotes the number of batches per epoch'
        return int(np.floor(len(self.list_IDs) / self.batch_size))

    def __getitem__(self, index):
        'Generate one batch of data'
        # Generate indexes of the batch
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        
        # Find list of IDs
        Batch_ids = [self.list_IDs[k] for k in indexes]
        
        # Generate data
        X, y = self.__data_generation(Batch_ids)

        return X, y

    def on_epoch_end(self):
        'Updates indexes after each epoch'
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle == True:
            np.random.shuffle(self.indexes)

    def __data_generation(self, Batch_ids):
        'Generates data containing batch_size samples'
        # Initialization
        X = np.zeros((self.batch_size*VOLUME_SLICES, *self.dim, self.n_channels))
        y = np.zeros((self.batch_size*VOLUME_SLICES, 128, 128))
        
        # Daftar pasien yang memerlukan flipping
        flip_patients = ['0522c0555','0522c0328','0522c0576']
        
        # Generate data
        for c, patient_id in enumerate(Batch_ids):
            case_path = os.path.join(TRAIN_DATASET_PATH, patient_id)
            
            # Load CT volume
            data_path = os.path.join(case_path, 'img.nii')
            ct_volume = nib.load(data_path).get_fdata()
            ct_volume = robust_normalize(ct_volume)
            
            # Load mandible mask
            data_path = os.path.join(case_path, 'Mandible.nii')
            mask_volume = nib.load(data_path).get_fdata()
            mask_resized = safe_resize_mask(mask_volume)
            
            # Process each slice
            for j in range(VOLUME_SLICES):
                slice_idx = j + VOLUME_START_AT
                
                # Get original slices
                ct_slice = ct_volume[:, :, slice_idx]
                mask_slice = mask_resized[:, :, slice_idx]
                
                # Resize to target dimensions
                ct_slice_resized = cv2.resize(ct_slice, (IMG_SIZE, IMG_SIZE))
                mask_slice_resized = cv2.resize(mask_slice, (IMG_SIZE, IMG_SIZE), 
                                                interpolation=cv2.INTER_NEAREST)
                
                # Apply flipping for specific patients
                if patient_id in flip_patients:
                    ct_slice_resized = cv2.flip(ct_slice_resized, 1)
                    mask_slice_resized = cv2.flip(mask_slice_resized, 1)
                
                # Apply rotation augmentation if enabled
                if self.augment and self.rotation_augment:
                    # Gunakan probabilitas yang ditentukan
                    if np.random.random() < self.augmentation_prob:
                        ct_slice_resized, mask_slice_resized = rotate_3d_all_planes(
                            ct_slice_resized, mask_slice_resized
                        )
                
                # Store in output arrays
                slice_position = j + VOLUME_SLICES * c
                X[slice_position, :, :, 0] = ct_slice_resized
                y[slice_position] = mask_slice_resized
        
        # Post-process masks
        y[y == 2] = 1
        y[y == 4] = 3
        
        # Expand dimensions for mask
        Y = np.expand_dims(y, axis=-1)  # (batch_size * slices, 128, 128, 1)
        
        # Normalize CT images
        X_max = np.max(X)
        if X_max > 0:
            X = X / X_max
        
        return X, Y

# Versi dengan augmentasi lebih komprehensif
class AugmentedDataGenerator(DataGenerator):
    """DataGenerator dengan berbagai augmentasi termasuk rotasi -3/+3 derajat"""
    
    def __init__(self, list_IDs, dim=(IMG_SIZE, IMG_SIZE), batch_size=1, n_channels=1,
                 shuffle=True, augment=False, rotation_augment=False,
                 augmentation_prob=0.5, brightness_range=(0.8, 1.2),
                 contrast_range=(0.8, 1.2), gamma_range=(0.7, 1.3),
                 horizontal_flip=True, vertical_flip=False):
        'Initialization'
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.gamma_range = gamma_range
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        
        super().__init__(list_IDs, dim, batch_size, n_channels, shuffle,
                        augment, rotation_augment, augmentation_prob)
        
        print(f"Comprehensive augmentation enabled")
        print(f"Brightness range: {brightness_range}")
        print(f"Contrast range: {contrast_range}")
        print(f"Gamma range: {gamma_range}")
    
    def apply_brightness_contrast_augmentation(self, image):
        """Menerapkan augmentasi brightness dan contrast"""
        # Brightness adjustment
        if np.random.random() < 0.3:
            brightness_factor = np.random.uniform(*self.brightness_range)
            image = np.clip(image * brightness_factor, 0, 1)
        
        # Contrast adjustment
        if np.random.random() < 0.3:
            contrast_factor = np.random.uniform(*self.contrast_range)
            mean_val = np.mean(image)
            image = np.clip((image - mean_val) * contrast_factor + mean_val, 0, 1)
        
        # Gamma correction
        if np.random.random() < 0.3:
            gamma = np.random.uniform(*self.gamma_range)
            image = np.power(image, gamma)
        
        return image
    
    def apply_spatial_augmentation(self, image, mask):
        """Menerapkan augmentasi spasial"""
        # Horizontal flip (kecuali untuk pasien tertentu)
        if self.horizontal_flip and np.random.random() < 0.5:
            image = np.fliplr(image)
            mask = np.fliplr(mask)
        
        # Vertical flip
        if self.vertical_flip and np.random.random() < 0.3:
            image = np.flipud(image)
            mask = np.flipud(mask)
        
        return image, mask
    
    def __data_generation(self, Batch_ids):
        'Generates data containing batch_size samples'
        # Initialization
        X = np.zeros((self.batch_size*VOLUME_SLICES, *self.dim, self.n_channels))
        y = np.zeros((self.batch_size*VOLUME_SLICES, 128, 128))
        
        # Daftar pasien yang memerlukan flipping (akan ditangani secara khusus)
        flip_patients = ['0522c0555','0522c0328','0522c0576']
        
        # Generate data
        for c, patient_id in enumerate(Batch_ids):
            case_path = os.path.join(TRAIN_DATASET_PATH, patient_id)
            
            # Load CT volume
            data_path = os.path.join(case_path, 'img.nii')
            ct_volume = nib.load(data_path).get_fdata()
            ct_volume = robust_normalize(ct_volume)
            
            # Load mandible mask
            data_path = os.path.join(case_path, 'Mandible.nii')
            mask_volume = nib.load(data_path).get_fdata()
            mask_resized = safe_resize_mask(mask_volume)
            
            # Process each slice
            for j in range(VOLUME_SLICES):
                slice_idx = j + VOLUME_START_AT
                
                # Get original slices
                ct_slice = ct_volume[:, :, slice_idx]
                mask_slice = mask_resized[:, :, slice_idx]
                
                # Resize to target dimensions
                ct_slice_resized = cv2.resize(ct_slice, (IMG_SIZE, IMG_SIZE))
                mask_slice_resized = cv2.resize(mask_slice, (IMG_SIZE, IMG_SIZE), 
                                                interpolation=cv2.INTER_NEAREST)
                
                # Apply mandatory flipping for specific patients
                if patient_id in flip_patients:
                    ct_slice_resized = cv2.flip(ct_slice_resized, 1)
                    mask_slice_resized = cv2.flip(mask_slice_resized, 1)
                
                # Apply augmentations if enabled
                if self.augment:
                    # Apply intensity augmentations
                    ct_slice_resized = self.apply_brightness_contrast_augmentation(ct_slice_resized)
                    
                    # Apply rotation augmentation
                    if self.rotation_augment and np.random.random() < self.augmentation_prob:
                        ct_slice_resized, mask_slice_resized = rotate_3d_all_planes(
                            ct_slice_resized, mask_slice_resized
                        )
                    
                    # Apply spatial augmentations (skip if patient is in flip_patients)
                    if patient_id not in flip_patients:
                        ct_slice_resized, mask_slice_resized = self.apply_spatial_augmentation(
                            ct_slice_resized, mask_slice_resized
                        )
                
                # Store in output arrays
                slice_position = j + VOLUME_SLICES * c
                X[slice_position, :, :, 0] = ct_slice_resized
                y[slice_position] = mask_slice_resized
        
        # Post-process masks
        y[y == 2] = 1
        y[y == 4] = 3
        
        # Expand dimensions for mask
        Y = np.expand_dims(y, axis=-1)
        
        return X/np.max(X), Y