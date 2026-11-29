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
class DataGenerator(keras.utils.Sequence):
    'Generates data for Keras'
    def __init__(self, 
                 list_IDs, 
                 dim=(IMG_SIZE,IMG_SIZE), 
                 batch_size = 1, 
                 n_channels = 1, 
                 shuffle=True,
                 augment=False):
        'Initialization'
        self.dim = dim
        self.batch_size = batch_size
        self.list_IDs = list_IDs
        self.n_channels = n_channels
        pin_memory='gpu'
        num_workers=2,
        self.augment = augment
        self.shuffle = shuffle
        # Cache management
        self.cache = {}
        self._unique_cases = sorted({case_id for case_id, _ in list_IDs})
        
        # Initialize
        if batch_size > 0 and len(list_IDs) > 0:
            self._build_cache()
            
        self.on_epoch_end()
        # no=0
        # for i in list_IDs:
        #     print(no,"-",i,end=" | ")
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
        img_path = os.path.join(case_path, 'img.nii')
        seg_path = os.path.join(case_path, 'Mandible.nii')
        
        
        list = ['0522c0555','0522c0328','0522c0576']

        # 1. load raw volume
        img_raw = nib.load(img_path).get_fdata()
        seg_raw = nib.load(seg_path).get_fdata()

        # 2. normalisasi citra
        img_raw = robust_normalize(img_raw)

        seg_resize = safe_resize_mask(seg_raw)
        
        # Extract dan resize slices
        img_slices = []
        seg_slices = []
        

        # # if i in list:
        #     for j in range(VOLUME_SLICES):
        #         X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
        #         y[j +VOLUME_SLICES*c] = cv2.flip(seg_resize[:,:,j+VOLUME_START_AT],1);
        # else:
        #     for j in range(VOLUME_SLICES):
        #         X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
        #         y[j +VOLUME_SLICES*c] = seg_resize[:,:,j+VOLUME_START_AT] 
        if case_id in list:
            for j in range(VOLUME_SLICES):
                z = min(j + VOLUME_START_AT, img_raw.shape[2] - 1)
                
                img_slice = cv2.flip(cv2.resize(img_raw[:, :, z], 
                                    (IMG_SIZE, IMG_SIZE)),1)
                seg_slice = cv2.flip(seg_resize[:, :, z],1)
                
                img_slices.append(img_slice)
                seg_slices.append(seg_slice)
        else:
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
            img_path  = os.path.join(case_path, 'img.nii')
            seg_path  = os.path.join(case_path, 'Mandible.nii')

            # 1. load raw volume
            img_raw = nib.load(img_path).get_fdata()
            seg_raw = nib.load(seg_path).get_fdata()

            # 2. normalisasi citra
            img_raw = robust_normalize(img_raw)

            seg_resize = safe_resize_mask(seg_raw)

            # 3. ambil 128 slice mulai VOLUME_START_AT, resize ke 128x128
            img_slices = []
            seg_slices = []
            for j in range(VOLUME_SLICES):
                z = j + VOLUME_START_AT

                sl_img = cv2.resize(img_raw[:, :, z],
                                    (IMG_SIZE, IMG_SIZE))
                sl_seg = cv2.resize(seg_resize[:, :, z],
                                    (IMG_SIZE, IMG_SIZE),
                                    interpolation=cv2.INTER_AREA)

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
        # Generate indexes of the batch
        # print(self.indexes)
        no = 0
        # for i in self.indexes:
        #     print(no,"-",i,"-",self.list_IDs[i], end=" | ")
        #     no+=1
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        # print(indexes)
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


    from skimage.transform import rotate


    def rotate_image(self, img, derajat):
        # ambil slice
        

        # rotasi: jaga rentang nilai, resize canvas, dan set padding (cval) ke background
        # pilih cval sesuai data; untuk MRI sering ~0, untuk CT bisa -1000 (HU)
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


    def __data_generation(self, Batch_ids):
        # print(Batch_ids)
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
                # print(mode)
                if mode == 'none':
                    X[:,:,:,0] = img_vol
                    y = seg_vol
                elif mode == 'rotate-axial-3':
                    # print('rotate-axial-3')
                    derajat_rotate = 3
                    for j in range(VOLUME_SLICES):
                        X[j,:,:,0] = self.rotate_image(img_vol[j,:,:],derajat_rotate)
                        y[j] = self.rotate_mask(seg_vol[j,:,:],derajat_rotate)
                elif mode == 'rotate-axial-min-3':
                    # print('rotate-axial-min-3')
                    # print('rotate-axial-3')
                    derajat_rotate = -3
                    for j in range(VOLUME_SLICES):
                        X[j,:,:,0] = self.rotate_image(img_vol[j,:,:],derajat_rotate)
                        y[j] = self.rotate_mask(seg_vol[j,:,:],derajat_rotate)
                elif mode == 'rotate-axial-5':
                    # print('rotate-axial-3')
                    derajat_rotate = 5
                    for j in range(VOLUME_SLICES):
                        X[j,:,:,0] = self.rotate_image(img_vol[j,:,:],derajat_rotate)
                        y[j] = self.rotate_mask(seg_vol[j,:,:],derajat_rotate)
                elif mode == 'rotate-axial-min-5':
                    # print('rotate-axial-min-5')
                    # print('rotate-axial-3')
                    derajat_rotate = -5
                    for j in range(VOLUME_SLICES):
                        X[j,:,:,0] = self.rotate_image(img_vol[j,:,:],derajat_rotate)
                        y[j] = self.rotate_mask(seg_vol[j,:,:],derajat_rotate)
                elif mode == 'rotate-sagital-3':
                    # print('rotate-sagital-3')
                    derajat_rotate = 3
                    X[:,:,:,0] = img_vol
                    y = seg_vol

                    for ii in range(X.shape[1]):
                        X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                        y[:,ii,:] = self.rotate_mask(y[:,ii,:],derajat_rotate)
                elif mode == 'rotate-sagital-min-3':
                    # print('rotate-sagital-min-3')
                    derajat_rotate = -3
                    X[:,:,:,0] = img_vol
                    y = seg_vol

                    for ii in range(X.shape[1]):
                        X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                        y[:,ii,:] = self.rotate_mask(y[:,ii,:],derajat_rotate)
                elif mode == 'rotate-sagital-5':
                    # print('rotate-sagital-5')
                    derajat_rotate = 5
                    X[:,:,:,0] = img_vol
                    y = seg_vol

                    for ii in range(X.shape[1]):
                        X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                        y[:,ii,:] = self.rotate_mask(y[:,ii,:],derajat_rotate)
                elif mode == 'rotate-sagital-min-5':
                    # print('rotate-sagital-min-5')
                    derajat_rotate = -5
                    X[:,:,:,0] = img_vol
                    y = seg_vol

                    for ii in range(X.shape[1]):
                        X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                        y[:,ii,:] = self.rotate_mask(y[:,ii,:],derajat_rotate)
                elif mode == 'rotate-coronal-3':
                    # print('rotate-coronal-3')
                    derajat_rotate = 3
                    X[:,:,:,0] = img_vol
                    y = seg_vol

                    for ii in range(X.shape[2]):
                        X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                        y[:,:,ii] = self.rotate_mask(y[:,:,ii],derajat_rotate)
                elif mode == 'rotate-coronal-min-3':
                    # print('rotate-coronal-min-3')
                    derajat_rotate = -3
                    X[:,:,:,0] = img_vol
                    y = seg_vol

                    for ii in range(X.shape[2]):
                        X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                        y[:,:,ii] = self.rotate_mask(y[:,:,ii],derajat_rotate)
                elif mode == 'rotate-coronal-5':
                    # print('rotate-coronal-5')
                    derajat_rotate = 5
                    X[:,:,:,0] = img_vol
                    y = seg_vol

                    for ii in range(X.shape[2]):
                        X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                        y[:,:,ii] = self.rotate_mask(y[:,:,ii],derajat_rotate)
                elif mode == 'rotate-coronal-min-5':
                    # print('rotate-coronal-min-5')
                    derajat_rotate = -5
                    X[:,:,:,0] = img_vol
                    y = seg_vol

                    for ii in range(X.shape[2]):
                        X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                        y[:,:,ii] = self.rotate_mask(y[:,:,ii],derajat_rotate)
             
            else:
                X[:,:,:,0] = img_vol
                y = seg_vol
    
        
        # Initialization
        # X = np.zeros((self.batch_size*VOLUME_SLICES, *self.dim, self.n_channels))
        # y = np.zeros((self.batch_size*VOLUME_SLICES, 128, 128))
        # Y = np.zeros((self.batch_size*VOLUME_SLICES, *self.dim, 1))
        # # 125:385,90:350


        # list = ['0522c0555','0522c0328','0522c0576']
        # # Generate data

        # # print("BATCHSIZE  :::: ",Batch_ids)
        # if self.augment:
        #     temp = [Batch_ids[0][0]]
        # else:
        #     temp = Batch_ids
        # # print(Batch_ids)
        # for c, i in enumerate(temp):
        #     case_path = os.path.join(TRAIN_DATASET_PATH, i)
        #     # print(i)
        #     # print(case_path)
        #     # ====================================================
        #     # ============== diatur agar mengambil dari file temprory
        #     data_path = os.path.join(case_path, 'img.nii'); 
        #     flair = nib.load(data_path).get_fdata()
        #     flair = robust_normalize(flair)
        #     # data_path = os.path.join(case_path, f'{i}_t1ce.nii');
        #     # ce = nib.load(data_path).get_fdata()

        #     data_path = os.path.join(case_path, 'Mandible.nii');
        #     seg = nib.load(data_path).get_fdata()
        #     # LIST DATA PDDCA TERBALIK SECARA HORIZONTAL HADAP KANAN SEHARUSNYA HADAP KIRI
        #     # 
        #     seg_resize = safe_resize_mask(seg)
        #     if self.augment:
        #         # print("Augment Process...")
        #         # print(Batch_ids[0][1])
        #         mode = Batch_ids[0][1]
        #         if mode == 'none':
        #             # print('Image Original')
        #             if i in list:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
        #                     y[j +VOLUME_SLICES*c] = cv2.flip(seg_resize[:,:,j+VOLUME_START_AT],1);
        #             else:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
        #                     y[j +VOLUME_SLICES*c] = seg_resize[:,:,j+VOLUME_START_AT] 
        #         elif mode == 'rotate-axial-3':
        #             # print('rotate-axial-3')
        #             derajat_rotate = 3
        #             if i in list:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1),derajat_rotate);
        #                     y[j +VOLUME_SLICES*c] = self.rotate_mask(cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1),derajat_rotate);
        #             else:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),derajat_rotate);
        #                     y[j +VOLUME_SLICES*c] = self.rotate_mask(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),derajat_rotate);
        #         elif mode == 'rotate-axial-min-3':
        #             # print('rotate-axial-min-3')
        #             derajat_rotate = -3
        #             if i in list:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1),derajat_rotate);
        #                     y[j +VOLUME_SLICES*c] = self.rotate_mask(cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1),derajat_rotate);
        #             else:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),derajat_rotate);
        #                     y[j +VOLUME_SLICES*c] = self.rotate_mask(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),derajat_rotate);
        #         elif mode == 'rotate-axial-5':
        #             # print('rotate-axial-5')
        #             derajat_rotate = 5
        #             if i in list:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1),derajat_rotate);
        #                     y[j +VOLUME_SLICES*c] = self.rotate_mask(cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1),derajat_rotate);
        #             else:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),derajat_rotate);
        #                     y[j +VOLUME_SLICES*c] = self.rotate_mask(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),derajat_rotate);
        #         elif mode == 'rotate-axial-min-5':
        #             # print('rotate-axial-min-5')
        #             derajat_rotate = -5
        #             if i in list:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1),derajat_rotate);
        #                     y[j +VOLUME_SLICES*c] = self.rotate_mask(cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1),derajat_rotate);
        #             else:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),derajat_rotate);
        #                     y[j +VOLUME_SLICES*c] = self.rotate_mask(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),derajat_rotate);
        #         elif mode == 'rotate-sagital-3':
        #             # print('rotate-sagital-3')
        #             derajat_rotate = 3
        #             if i in list:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
        #                     y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
        #             else:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
        #                     y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

        #             for ii in range(X.shape[1]):
        #                 X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
        #                 y[:,ii,:] = self.rotate_mask(y[:,ii,:],derajat_rotate)
        #         elif mode == 'rotate-sagital-min-3':
        #             # print('rotate-sagital-min-3')
        #             derajat_rotate = -3
        #             if i in list:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
        #                     y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
        #             else:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
        #                     y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

        #             for ii in range(X.shape[1]):
        #                 X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
        #                 y[:,ii,:] = self.rotate_mask(y[:,ii,:],derajat_rotate)
        #         elif mode == 'rotate-sagital-5':
        #             # print('rotate-sagital-5')
        #             derajat_rotate = 5
        #             if i in list:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
        #                     y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
        #             else:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
        #                     y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

        #             for ii in range(X.shape[1]):
        #                 X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
        #                 y[:,ii,:] = self.rotate_mask(y[:,ii,:],derajat_rotate)
        #         elif mode == 'rotate-sagital-min-5':
        #             # print('rotate-sagital-min-5')
        #             derajat_rotate = -5
        #             if i in list:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
        #                     y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
        #             else:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
        #                     y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

        #             for ii in range(X.shape[1]):
        #                 X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
        #                 y[:,ii,:] = self.rotate_mask(y[:,ii,:],derajat_rotate)
        #         elif mode == 'rotate-coronal-3':
        #             # print('rotate-coronal-3')
        #             derajat_rotate = 3
        #             if i in list:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
        #                     y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
        #             else:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
        #                     y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

        #             for ii in range(X.shape[2]):
        #                 X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
        #                 y[:,:,ii] = self.rotate_mask(y[:,:,ii],derajat_rotate)
        #         elif mode == 'rotate-coronal-min-3':
        #             # print('rotate-coronal-min-3')
        #             derajat_rotate = -3
        #             if i in list:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
        #                     y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
        #             else:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
        #                     y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

        #             for ii in range(X.shape[2]):
        #                 X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
        #                 y[:,:,ii] = self.rotate_mask(y[:,:,ii],derajat_rotate)
        #         elif mode == 'rotate-coronal-5':
        #             # print('rotate-coronal-5')
        #             derajat_rotate = 5
        #             if i in list:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
        #                     y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
        #             else:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
        #                     y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

        #             for ii in range(X.shape[2]):
        #                 X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
        #                 y[:,:,ii] = self.rotate_mask(y[:,:,ii],derajat_rotate)
        #         elif mode == 'rotate-coronal-min-5':
        #             # print('rotate-coronal-min-5')
        #             derajat_rotate = -5
        #             if i in list:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
        #                     y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
        #             else:
        #                 for j in range(VOLUME_SLICES):
        #                     X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
        #                     y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

        #             for ii in range(X.shape[2]):
        #                 X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
        #                 y[:,:,ii] = self.rotate_mask(y[:,:,ii],derajat_rotate)
        #     else:
        #         if i in list:
        #             for j in range(VOLUME_SLICES):
        #                 X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
        #                 y[j +VOLUME_SLICES*c] = cv2.flip(seg_resize[:,:,j+VOLUME_START_AT],1);
        #         else:
        #             for j in range(VOLUME_SLICES):
        #                X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
        #                y[j +VOLUME_SLICES*c] = seg_resize[:,:,j+VOLUME_START_AT]
            
        # # Generate masks
        
        y[y==2] = 1;
        y[y==4] = 3;
        Y = np.expand_dims(y, axis=-1)  # (batch_size * slices, 128, 128, 1)

        return X/np.max(X), Y
