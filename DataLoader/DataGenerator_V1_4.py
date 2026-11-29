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

from medpy.metric.binary import hd95, assd
# there are 155 slices per volume
# to start at 5 and use 145 slices means we will skip the first 5 and last 5
VOLUME_SLICES = 128
VOLUME_START_AT = 60 # first slice of volume that we will include
TRAIN_DATASET_PATH = './nii_pddca_reslice_512_512_256/'
IMG_SIZE = 128
class DataGenerator(keras.utils.Sequence):
    'Generates data for Keras'
    def __init__(self, list_IDs, dim=(IMG_SIZE,IMG_SIZE), batch_size = 1, n_channels = 1, shuffle=True):
        'Initialization'
        self.dim = dim
        self.batch_size = batch_size
        self.list_IDs = list_IDs
        self.n_channels = n_channels
        pin_memory='gpu'
        num_workers=2,
        self.shuffle = shuffle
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
        # Generate indexes of the batch
        # print(self.indexes)
        no = 0
        for i in self.indexes:
            print(no,"-",i,"-",self.list_IDs[i], end=" | ")
            no+=1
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

    def __data_generation(self, Batch_ids):
        'Generates data containing batch_size samples' # X : (n_samples, *dim, n_channels)
        # Initialization
        X = np.zeros((self.batch_size*VOLUME_SLICES, *self.dim, self.n_channels))
        y = np.zeros((self.batch_size*VOLUME_SLICES, 128, 128))
        Y = np.zeros((self.batch_size*VOLUME_SLICES, *self.dim, 1))
        # 125:385,90:350


        list = ['0522c0555','0522c0328','0522c0576']
        # Generate data

        print("BATCHSIZE  :::: ",Batch_ids)
        for c, i in enumerate(Batch_ids):
            case_path = os.path.join(TRAIN_DATASET_PATH, i)
            # print(i)
            # print(case_path)
            # ====================================================
            # ============== diatur agar mengambil dari file temprory
            data_path = os.path.join(case_path, 'img.nii'); 
            flair = nib.load(data_path).get_fdata()
            flair = robust_normalize(flair)
            # data_path = os.path.join(case_path, f'{i}_t1ce.nii');
            # ce = nib.load(data_path).get_fdata()

            data_path = os.path.join(case_path, 'Mandible.nii');
            seg = nib.load(data_path).get_fdata()
            # LIST DATA PDDCA TERBALIK SECARA HORIZONTAL HADAP KANAN SEHARUSNYA HADAP KIRI
            # 
            seg_resize = safe_resize_mask(seg)
            if i in list:
                for j in range(VOLUME_SLICES):
                    X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                    y[j +VOLUME_SLICES*c] = cv2.flip(seg_resize[:,:,j+VOLUME_START_AT],1);
            else:
                for j in range(VOLUME_SLICES):
                    X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                    y[j +VOLUME_SLICES*c] = seg_resize[:,:,j+VOLUME_START_AT]

        # Generate masks
        
        y[y==2] = 1;
        y[y==4] = 3;
        Y = np.expand_dims(y, axis=-1)  # (batch_size * slices, 128, 128, 1)

        return X/np.max(X), Y
