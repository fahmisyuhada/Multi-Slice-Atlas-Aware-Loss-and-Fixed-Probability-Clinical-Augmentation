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


from medpy.metric.binary import hd95, assd
# there are 155 slices per volume
# to start at 5 and use 145 slices means we will skip the first 5 and last 5
VOLUME_SLICES = 128
VOLUME_START_AT = 60 # first slice of volume that we will include
TRAIN_DATASET_PATH = './nii_pddca_reslice_512_512_256/'
IMG_SIZE = 128
class DataGenerator(keras.utils.Sequence):
    'Generates data for Keras'
    def __init__(self, list_IDs, dim=(IMG_SIZE,IMG_SIZE), batch_size = 1, n_channels = 1, shuffle=True, propose='train'):
        'Initialization'
        self.dim = dim
        self.batch_size = batch_size
        self.list_IDs = list_IDs
        self.n_channels = n_channels
        pin_memory='gpu'
        num_workers=2,
        self.shuffle = shuffle
        self.propose = propose
        self.on_epoch_end()
        # no=0
        # for i in list_IDs:
        #     print(no,"-",i,end=" | ")
        #     no+=1

        # print()
        # print(len(list_IDs))

    def __len__(self):
        'Denotes the number of batches per epoch'
        return int(np.floor(len(self.list_IDs) / self.batch_size))

    def __getitem__(self, index):
        'Generate one batch of data'
        # Generate indexes of the batch
        # print(self.indexes)
        # no = 0
        # for i in self.indexes:
        #     print(no,"-",i,"-",self.list_IDs[i], end=" | ")
        #     no+=1
        # print()
        # print(index)
        
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        # print(indexes)
        # Find list of IDs
        Batch_ids = [self.list_IDs[k] for k in indexes]
        
        # print(Batch_ids)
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
        img0 = img.astype(np.float32)

        # tentukan window kontras yang tetap (misal persentil 1 dan 99 dari gambar awal)
        vmin, vmax = np.percentile(img0, (1, 99))

        # rotasi: jaga rentang nilai, resize canvas, dan set padding (cval) ke background
        # pilih cval sesuai data; untuk MRI sering ~0, untuk CT bisa -1000 (HU)
        img1 = rotate(
            img0, angle=derajat, resize=False,
            order=1, mode='constant', cval=0.0,
            preserve_range=True, clip=False
        ).astype(np.float32)

        return img1
    

    # def apply_windowing(self, volume, ww, wl):
    #     """
    #     Menerapkan windowing seperti di CT:
    #     ww: Window Width
    #     wl: Window Level
    #     volume diasumsikan berisi nilai HU atau linear terhadap HU.
    #     """
    #     low = wl - ww / 2.0
    #     high = wl + ww / 2.0

    #     vol = np.clip(volume, low, high)
    #     # Normalisasi ke 0 sampai 1 untuk input model
    #     vol = (vol - low) / (high - low + 1e-8)
    #     return vol


    # def random_bone_window(self, volume, presets=None):
    #     """
    #     Memilih kombinasi WW WL secara acak dari preset tulang.
    #     Kalau presets tidak diberikan, dipakai beberapa nilai tulang umum.
    #     presets: daftar tuple (ww, wl)
    #     """
    #     if presets is None:
    #         # Contoh angka yang sering dipakai untuk bone window
    #         presets = [
    #                 (1500, 300),
    #                 (1800, 400),
    #                 (2000, 350),
    #                 (2500, 450)
    #             ]
    #     ww, wl = presets[np.random.randint(len(presets))]
    #     return self.apply_windowing(volume, ww, wl), ww, wl


    def base_normalize(self, volume):
        volume = volume.astype(np.float32)
        v_min = np.min(volume)
        v_max = np.max(volume)
        if v_max > v_min:
            volume = (volume - v_min) / (v_max - v_min)
        else:
            volume = np.zeros_like(volume, dtype=np.float32)
        return volume

    def random_bone_window_normalized(self, volume):
        presets = [
            (1500, 300),
            (1800, 400),
            (2000, 350),
            (2500, 450),
            (None, None)  # No windowing
        ]

        ww, wl = presets[np.random.randint(len(presets))]

        if ww is None:
            # Tidak ada windowing, kembalikan volume apa adanya
            return volume

        # ------------------------------------------------
        # transformasi HU ke 0 sampai 1 domain
        HU_MIN, HU_MAX = -1000, 2000
        HU_RANGE = HU_MAX - HU_MIN

        ww_norm = ww / HU_RANGE
        wl_norm = (wl - HU_MIN) / HU_RANGE

        low  = wl_norm - ww_norm / 2
        high = wl_norm + ww_norm / 2
        low  = max(low, 0.0)
        high = min(high, 1.0)

        vol = np.clip(volume, low, high)
        vol = (vol - low) / (high - low + 1e-8)

        return vol


    def __data_generation(self, Batch_ids):
        'Generates data containing batch_size samples' # X : (n_samples, *dim, n_channels)
        # Initialization
        X = np.zeros((self.batch_size*VOLUME_SLICES, *self.dim, self.n_channels))
        y = np.zeros((self.batch_size*VOLUME_SLICES, 128, 128))
        Y = np.zeros((self.batch_size*VOLUME_SLICES, *self.dim, 1))
        # 125:385,90:350
        # print()
        # print("AMBOOOOOOY")
        temp = [Batch_ids[0][0]]
        # print(temp)
        list = ['0522c0555','0522c0328','0522c0576']
        # Generate data
        for c, i in enumerate(temp):  ## MUNGKIN AKAN ERROR JIKA BATCHNYA TIDAK 1
            case_path = os.path.join(TRAIN_DATASET_PATH, i)
            # print(i)
            # print(case_path)
            # ====================================================
            # ============== diatur agar mengambil dari file temprory
            data_path = os.path.join(case_path, 'img.nii'); 

            flair_raw = nib.load(data_path).get_fdata().astype(np.float32)
            flair = self.base_normalize(flair_raw)

            # if self.propose == "train":
            #     if np.random.rand() < 0.7:
            #         flair, ww, wl, low, high = self.random_bone_window_normalized(flair)
            # else:
            #     # validasi: hanya base_normalize saja
            #     flair = self.base_normalize(flair_raw)
            # if self.propose == 'train':
            #     flairX = nib.load(data_path).get_fdata()

            #     flair,ww, wl = self.random_bone_window(flairX)
            # else:
            #     flair = nib.load(data_path).get_fdata().astype(np.float32)

            #     # Min–max normalisasi
            #     f_min = np.min(flair)
            #     f_max = np.max(flair)

            #     if f_max > f_min:     # aman dari divide-by-zero
            #         flair = (flair - f_min) / (f_max - f_min)
            #     else:
            #         flair = np.zeros_like(flair)
            # else:
            # flair = nib.load(data_path).get_fdata()

            # print(ww,"=========",wl)
            # data_path = os.path.join(case_path, f'{i}_t1ce.nii');
            # ce = nib.load(data_path).get_fdata()

            data_path = os.path.join(case_path, 'Mandible.nii');
            seg = nib.load(data_path).get_fdata()
            # LIST DATA PDDCA TERBALIK SECARA HORIZONTAL HADAP KANAN SEHARUSNYA HADAP KIRI
            # 

            if Batch_ids[0][1] =='none':
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                        y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                        y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

            elif Batch_ids[0][1] =='rotate-axial-5':
                derajat_rotate = 5
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1),derajat_rotate);
                        y[j +VOLUME_SLICES*c] = self.rotate_image(cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1),derajat_rotate);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),derajat_rotate);
                        y[j +VOLUME_SLICES*c] = self.rotate_image(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),derajat_rotate);
            elif Batch_ids[0][1] =='rotate-axial-min-5':
                derajat_rotate = -5
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1),derajat_rotate);
                        y[j +VOLUME_SLICES*c] = self.rotate_image(cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1),derajat_rotate);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),derajat_rotate);
                        y[j +VOLUME_SLICES*c] = self.rotate_image(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),derajat_rotate);
            elif Batch_ids[0][1] =='rotate-axial-10':
                derajat_rotate = 10
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1),derajat_rotate);
                        y[j +VOLUME_SLICES*c] = self.rotate_image(cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1),derajat_rotate);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),derajat_rotate);
                        y[j +VOLUME_SLICES*c] = self.rotate_image(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),derajat_rotate);
            elif Batch_ids[0][1] =='rotate-axial-min-10':
                derajat_rotate = -10
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1),derajat_rotate);
                        y[j +VOLUME_SLICES*c] = self.rotate_image(cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1),derajat_rotate);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),derajat_rotate);
                        y[j +VOLUME_SLICES*c] = self.rotate_image(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),derajat_rotate);
            elif Batch_ids[0][1] =='rotate-axial-15':
                derajat_rotate = 15
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1),derajat_rotate);
                        y[j +VOLUME_SLICES*c] = self.rotate_image(cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1),derajat_rotate);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),derajat_rotate);
                        y[j +VOLUME_SLICES*c] = self.rotate_image(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),derajat_rotate);
            elif Batch_ids[0][1] =='rotate-axial-min-15':
                derajat_rotate = -15
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1),derajat_rotate);
                        y[j +VOLUME_SLICES*c] = self.rotate_image(cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1),derajat_rotate);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = self.rotate_image(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),derajat_rotate);
                        y[j +VOLUME_SLICES*c] = self.rotate_image(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),derajat_rotate);
            elif Batch_ids[0][1] =='rotate-sagital-5':
                derajat_rotate = 5
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                        y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                        y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

                for ii in range(X.shape[1]):
                    X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                    y[:,ii,:] = self.rotate_image(y[:,ii,:],derajat_rotate)
            elif Batch_ids[0][1] =='rotate-sagital-min-5':
                derajat_rotate = -5
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                        y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                        y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);
                
                for ii in range(X.shape[1]):
                    X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                    y[:,ii,:] = self.rotate_image(y[:,ii,:],derajat_rotate)
            elif Batch_ids[0][1] =='rotate-sagital-10':
                derajat_rotate = 10
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                        y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                        y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

                for ii in range(X.shape[1]):
                    X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                    y[:,ii,:] = self.rotate_image(y[:,ii,:],derajat_rotate)
            elif Batch_ids[0][1] =='rotate-sagital-min-10':
                derajat_rotate = -10
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                        y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                        y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

                for ii in range(X.shape[1]):
                    X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                    y[:,ii,:] = self.rotate_image(y[:,ii,:],derajat_rotate)
            elif Batch_ids[0][1] =='rotate-sagital-15':
                derajat_rotate = 15
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                        y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                        y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

                for ii in range(X.shape[1]):
                    X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                    y[:,ii,:] = self.rotate_image(y[:,ii,:],derajat_rotate)
            elif Batch_ids[0][1] =='rotate-sagital-min-15':
                derajat_rotate = -15
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                        y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                        y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

                for ii in range(X.shape[1]):
                    X[:,ii,:,0] = self.rotate_image(X[:,ii,:,0],derajat_rotate)
                    y[:,ii,:] = self.rotate_image(y[:,ii,:],derajat_rotate)
            elif Batch_ids[0][1] =='rotate-coronal-5':
                derajat_rotate = 5
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                        y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                        y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

                for ii in range(X.shape[2]):
                    X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                    y[:,:,ii] = self.rotate_image(y[:,:,ii],derajat_rotate)
            elif Batch_ids[0][1] =='rotate-coronal-min-5':
                derajat_rotate = -5
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                        y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                        y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

                for ii in range(X.shape[2]):
                    X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                    y[:,:,ii] = self.rotate_image(y[:,:,ii],derajat_rotate)
            elif Batch_ids[0][1] =='rotate-coronal-10':
                derajat_rotate = 10
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                        y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                        y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

                for ii in range(X.shape[2]):
                    X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                    y[:,:,ii] = self.rotate_image(y[:,:,ii],derajat_rotate)
            elif Batch_ids[0][1] =='rotate-coronal-min-10':
                derajat_rotate = -10
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                        y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                        y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

                for ii in range(X.shape[2]):
                    X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                    y[:,:,ii] = self.rotate_image(y[:,:,ii],derajat_rotate)
            elif Batch_ids[0][1] =='rotate-coronal-15':
                derajat_rotate = 15
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                        y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                        y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

                for ii in range(X.shape[2]):
                    X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                    y[:,:,ii] = self.rotate_image(y[:,:,ii],derajat_rotate)
                    
            elif Batch_ids[0][1] =='rotate-coronal-min-15':
                derajat_rotate = -15
                if i in list:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.flip(cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),1);
                        y[j +VOLUME_SLICES*c] = cv2.flip(cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST),1);
                else:
                    for j in range(VOLUME_SLICES):
                        X[j +VOLUME_SLICES*c,:,:,0] = cv2.resize(flair[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE));
                        y[j +VOLUME_SLICES*c] = cv2.resize(seg[:,:,j+VOLUME_START_AT], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST);

                for ii in range(X.shape[2]):
                    X[:,:,ii,0] = self.rotate_image(X[:,:,ii,0],derajat_rotate)
                    y[:,:,ii] = self.rotate_image(y[:,:,ii],derajat_rotate)
                    
                    
            
        # Generate masks
        y[y==2] = 1;
        y[y==4] = 3;
        Y = np.expand_dims(y, axis=-1)  # (batch_size * slices, 128, 128, 1)



        return X/np.max(X), Y
