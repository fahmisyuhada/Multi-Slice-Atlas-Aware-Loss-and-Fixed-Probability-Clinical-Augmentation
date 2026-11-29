import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
from skimage.transform import rotate
import albumentations as A
import tensorflow as tf
from tensorflow import keras

# Konfigurasi
VOLUME_SLICES = 128
VOLUME_START_AT = 60
IMG_SIZE = 128
TRAIN_DATASET_PATH = './nii_pddca_reslice_512_512_256/'

# 1. Fungsi Augmentasi Medis - DIPERBAIKI
def get_medical_augmentations(p=0.25):
    """
    Augmentasi yang valid untuk CT/MRI segmentation
    """
    return A.Compose([
        # Brightness & Contrast kecil
        A.RandomBrightnessContrast(
            brightness_limit=0.1,
            contrast_limit=0.1,
            brightness_by_max=True,
            p=p
        ),
        
        # Gamma Correction kecil
        A.RandomGamma(
            gamma_limit=(90, 110),
            p=p*0.5
        ),
        
        # Gaussian Noise kecil
        A.GaussNoise(
            var_limit=(10.0, 50.0),
            mean=0,  # Mean noise 0
            p=p*0.3
        ),
        
        # Gaussian Blur kecil
        A.GaussianBlur(
            blur_limit=(3, 3),
            sigma_limit=(0.1, 0.5),  # Range sigma
            p=p*0.2
        ),
        
        # Rotasi sangat kecil (±3°)
        A.Rotate(
            limit=3,
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            mask_value=0,
            p=p*0.8,
            interpolation=cv2.INTER_LINEAR  # Explicit interpolation
        ),
        
        # Shift/Scale minimal
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.05,
            rotate_limit=2,
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            mask_value=0,
            p=p*0.7,
            interpolation=cv2.INTER_LINEAR
        )
    ], additional_targets={'mask': 'mask'})

# 2. Medical Data Generator dengan Augmentation - DIPERBAIKI
class MedicalDataGenerator(keras.utils.Sequence):
    def __init__(self, list_IDs, dim=(IMG_SIZE,IMG_SIZE), batch_size=1, 
                 n_channels=1, shuffle=True, augment=False, augment_prob=0.25):
        'Initialization'
        self.dim = dim
        self.batch_size = batch_size
        self.list_IDs = list_IDs
        self.n_channels = n_channels
        self.shuffle = shuffle
        self.augment = augment
        self.augment_prob = augment_prob
        
        if augment:
            self.transform = get_medical_augmentations(p=augment_prob)
        
        self.on_epoch_end()
        
        # Print info
        print(f"Generator initialized with {len(list_IDs)} cases")
        print(f"Augmentation: {augment} (probability: {augment_prob})")

    def __len__(self):
        return int(np.floor(len(self.list_IDs) / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        Batch_ids = [self.list_IDs[k] for k in indexes]
        X, y = self.__data_generation(Batch_ids)
        return X, y

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def normalize_ct(self, volume):
        """Normalisasi CT dengan windowing"""
        # Window untuk soft tissue
        WINDOW_LEVEL = 40
        WINDOW_WIDTH = 400
        
        min_val = WINDOW_LEVEL - WINDOW_WIDTH/2
        max_val = WINDOW_LEVEL + WINDOW_WIDTH/2
        
        volume_clipped = np.clip(volume, min_val, max_val)
        volume_normalized = (volume_clipped - min_val) / (max_val - min_val)
        
        return volume_normalized

    def __data_generation(self, Batch_ids):
        X = np.zeros((self.batch_size*VOLUME_SLICES, *self.dim, self.n_channels), dtype=np.float32)
        y = np.zeros((self.batch_size*VOLUME_SLICES, *self.dim, 1), dtype=np.float32)
        
        for c, case_id in enumerate(Batch_ids):
            case_path = os.path.join(TRAIN_DATASET_PATH, case_id)
            
            # Load CT image
            img_path = os.path.join(case_path, 'img.nii')
            ct_volume = nib.load(img_path).get_fdata()
            
            # Load mask
            mask_path = os.path.join(case_path, 'Mandible.nii')
            mask_volume = nib.load(mask_path).get_fdata()
            
            # Process each slice
            for j in range(VOLUME_SLICES):
                slice_idx = j + VOLUME_START_AT
                
                # Extract and resize slice
                img_slice = cv2.resize(ct_volume[:, :, slice_idx], (IMG_SIZE, IMG_SIZE)).astype(np.float32)
                mask_slice = cv2.resize(mask_volume[:, :, slice_idx], 
                                       (IMG_SIZE, IMG_SIZE), 
                                       interpolation=cv2.INTER_NEAREST).astype(np.float32)
                
                # Handle mirroring for specific cases
                mirror_cases = ['0522c0555', '0522c0328', '0522c0576']
                if case_id in mirror_cases:
                    img_slice = cv2.flip(img_slice, 1)
                    mask_slice = cv2.flip(mask_slice, 1)
                
                # Apply augmentation if enabled - DIPERBAIKI
                if self.augment and np.random.rand() < self.augment_prob:
                    try:
                        # Normalize to 0-1 for augmentation
                        img_min, img_max = img_slice.min(), img_slice.max()
                        if img_max > img_min:
                            img_normalized = (img_slice - img_min) / (img_max - img_min)
                            
                            # Convert to uint8 for albumentations (0-255 range)
                            img_uint8 = (img_normalized * 255).astype(np.uint8)
                            mask_uint8 = mask_slice.astype(np.uint8)
                            
                            augmented = self.transform(
                                image=img_uint8,
                                mask=mask_uint8
                            )
                            
                            # Convert back
                            img_aug = augmented['image'].astype(np.float32) / 255.0
                            mask_aug = augmented['mask'].astype(np.float32)
                            
                            # Denormalize back to original range
                            img_slice = img_aug * (img_max - img_min) + img_min
                            mask_slice = mask_aug
                            
                    except Exception as e:
                        print(f"Augmentation failed for {case_id}, slice {j}: {e}")
                        # Continue dengan data asli
                
                # Store in batch
                X[j + VOLUME_SLICES*c, :, :, 0] = img_slice
                y[j + VOLUME_SLICES*c, :, :, 0] = mask_slice
        
        # Normalize CT images
        X = self.normalize_ct(X)
        
        # Process mask labels
        y[y == 2] = 1
        y[y == 4] = 3
        
        # Ensure binary mask
        y = (y > 0).astype(np.float32)
        
        return X, y