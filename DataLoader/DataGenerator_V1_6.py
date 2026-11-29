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

# def apply_axial(angle):
#     # rotasi di bidang axial (tiap slice 2D HxW)
#     nonlocal img_aug, seg_aug
#     for j in range(S):
#         img_aug[j] = self.rotate_img(img_aug[j], angle)
#         seg_aug[j] = self.rotate_mask(seg_aug[j], angle)

# def apply_sagittal(angle):
#     # rotasi di bidang sagittal: (S, W) per baris H
#     nonlocal img_aug, seg_aug
#     for ii in range(H):
#         # rotate operates on 2D arrays; these are (S, W)
#         img_aug[:, ii, :] = self.rotate_img(img_aug[:, ii, :], angle)
#         seg_aug[:, ii, :] = self.rotate_mask(seg_aug[:, ii, :], angle)

# def apply_coronal(angle):
#     # rotasi di bidang coronal: (S, H) per kolom W
#     nonlocal img_aug, seg_aug
#     for jj in range(W):
#         img_aug[:, :, jj] = self.rotate_img(img_aug[:, :, jj], angle)
#         seg_aug[:, :, jj] = self.rotate_mask(seg_aug[:, :, jj], angle)


from medpy.metric.binary import hd95, assd
# there are 155 slices per volume
# to start at 5 and use 145 slices means we will skip the first 5 and last 5
VOLUME_SLICES = 128
VOLUME_START_AT = 60 # first slice of volume that we will include
TRAIN_DATASET_PATH = './nii_pddca_reslice_512_512_256/'
IMG_SIZE = 128
import cv2
import numpy as np
from scipy.ndimage import rotate

def apply_random_rotation(image, mask, max_angle=5):
    """Menerapkan rotasi acak pada gambar dan mask dengan sudut maksimum tertentu"""
    # Generate random angle between -max_angle and max_angle
    angle = np.random.uniform(-max_angle, max_angle)
    
    # Rotate image
    rotated_image = rotate(image, angle, axes=(0, 1), reshape=False, mode='constant', cval=0)
    
    # Rotate mask (using nearest neighbor interpolation to preserve binary values)
    rotated_mask = rotate(mask, angle, axes=(0, 1), reshape=False, 
                         order=0, mode='constant', cval=0)
    
    return rotated_image, rotated_mask

class DataGenerator(keras.utils.Sequence):
    'Generates data for Keras'
    def __init__(self, list_IDs, dim=(IMG_SIZE,IMG_SIZE), batch_size=1, n_channels=1, 
                 shuffle=True, augment=False, rotation_augment=True, max_rotation_angle=5):
        'Initialization'
        self.dim = dim
        self.batch_size = batch_size
        self.list_IDs = list_IDs
        self.n_channels = n_channels
        self.shuffle = shuffle
        self.augment = augment  # Flag untuk mengaktifkan augmentasi
        self.rotation_augment = rotation_augment  # Flag khusus untuk rotasi
        self.max_rotation_angle = max_rotation_angle  # Sudut maksimum rotasi
        self.on_epoch_end()
        
        no=0
        for i in list_IDs:
            print(no,"-",i,end=" | ")
            no+=1

    def __len__(self):
        'Denotes the number of batches per epoch'
        return int(np.floor(len(self.list_IDs) / self.batch_size))

    def __getitem__(self, index):
        'Generate one batch of data'
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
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
        X = np.zeros((self.batch_size*VOLUME_SLICES, *self.dim, self.n_channels))
        y = np.zeros((self.batch_size*VOLUME_SLICES, 128, 128))
        
        list = ['0522c0555','0522c0328','0522c0576']
        apply_augmentation = self.augment and np.random.random() > 0.5  # 50% chance untuk augmentasi
        
        for c, i in enumerate(Batch_ids):
            case_path = os.path.join(TRAIN_DATASET_PATH, i)
            
            # Load data
            data_path = os.path.join(case_path, 'img.nii')
            flair = nib.load(data_path).get_fdata()
            flair = robust_normalize(flair)
            
            data_path = os.path.join(case_path, 'Mandible.nii')
            seg = nib.load(data_path).get_fdata()
            seg_resize = safe_resize_mask(seg)
            
            for j in range(VOLUME_SLICES):
                # Get slice index
                slice_idx = j + VOLUME_START_AT
                
                # Resize image
                if i in list:
                    img_slice = cv2.flip(cv2.resize(flair[:,:,slice_idx], (IMG_SIZE, IMG_SIZE)), 1)
                    mask_slice = cv2.flip(seg_resize[:,:,slice_idx], 1)
                else:
                    img_slice = cv2.resize(flair[:,:,slice_idx], (IMG_SIZE, IMG_SIZE))
                    mask_slice = seg_resize[:,:,slice_idx]
                
                # Apply rotation augmentation if enabled
                if apply_augmentation and self.rotation_augment:
                    img_slice, mask_slice = apply_random_rotation(
                        img_slice, mask_slice, max_angle=self.max_rotation_angle
                    )
                
                # Store in arrays
                X[j + VOLUME_SLICES*c, :, :, 0] = img_slice
                y[j + VOLUME_SLICES*c] = mask_slice
        
        # Process masks
        y[y==2] = 1
        y[y==4] = 3
        Y = np.expand_dims(y, axis=-1)  # (batch_size * slices, 128, 128, 1)
        
        return X/np.max(X), Y