import os
import cv2
import numpy as np
import nibabel as nib

from skimage.transform import rotate

import keras

# Konstanta
VOLUME_SLICES   = 128
VOLUME_START_AT = 60
TRAIN_DATASET_PATH = './nii_pddca_reslice_512_512_256/'
IMG_SIZE = 128


class DataGenerator(keras.utils.Sequence):
    """Generates data for Keras"""

    def __init__(self, list_IDs, dim=(IMG_SIZE, IMG_SIZE),
                 batch_size=1, n_channels=1,
                 shuffle=True, propose='train'):
        """
        list_IDs: list of tuple (case_id, aug_mode)
                  contoh: ("0522c0001", "none")
        propose : 'train' atau 'valid'
        """
        self.dim = dim
        self.batch_size = batch_size
        self.list_IDs = list_IDs
        self.n_channels = n_channels
        self.shuffle = shuffle
        self.propose = propose
        self.on_epoch_end()

    # =========================================================
    #   Keras Sequence API
    # =========================================================
    def __len__(self):
        """Denotes the number of batches per epoch"""
        return int(np.floor(len(self.list_IDs) / self.batch_size))

    def __getitem__(self, index):
        """Generate one batch of data"""
        indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        Batch_ids = [self.list_IDs[k] for k in indexes]
        X, y = self.__data_generation(Batch_ids)
        return X, y

    def on_epoch_end(self):
        """Updates indexes after each epoch"""
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    # =========================================================
    #   Utility transform
    # =========================================================
    def rotate_image(self, img, derajat):
        img0 = img.astype(np.float32)

        vmin, vmax = np.percentile(img0, (1, 99))

        img1 = rotate(
            img0,
            angle=derajat,
            resize=False,
            order=1,
            mode='constant',
            cval=0.0,
            preserve_range=True,
            clip=False
        ).astype(np.float32)

        return img1

    def base_normalize(self, volume):
        """
        Normalisasi min maks per volume ke 0 sampai 1.
        """
        volume = volume.astype(np.float32)
        v_min = np.min(volume)
        v_max = np.max(volume)
        if v_max > v_min:
            volume = (volume - v_min) / (v_max - v_min)
        else:
            volume = np.zeros_like(volume, dtype=np.float32)
        return volume

    def random_bone_window_normalized(self, volume):
        """
        Windowing intensitas di domain 0 sampai 1
        menggunakan preset WW WL ala tulang (pseudo HU).
        Dipakai hanya di train sebagai augmentasi.
        """
        presets = [
            (1500, 300),
            (1800, 400),
            (2000, 350),
            (2500, 450),
            (None, None)  # opsi tanpa windowing
        ]

        ww, wl = presets[np.random.randint(len(presets))]

        if ww is None:
            return volume

        HU_MIN, HU_MAX = -1000, 2000
        HU_RANGE = HU_MAX - HU_MIN

        ww_norm = ww / HU_RANGE
        wl_norm = (wl - HU_MIN) / HU_RANGE

        low = wl_norm - ww_norm / 2.0
        high = wl_norm + ww_norm / 2.0

        low = max(low, 0.0)
        high = min(high, 1.0)

        vol = np.clip(volume, low, high)
        vol = (vol - low) / (high - low + 1e-8)
        return vol

    # =========================================================
    #   Augmentasi tambahan (hanya train)
    # =========================================================
    def random_intensity_jitter(self, img, max_scale=0.15, max_shift=0.10):
        """
        Jitter intensitas ringan di domain 0 sampai 1.
        """
        img = img.astype(np.float32)
        scale = 1.0 + np.random.uniform(-max_scale, max_scale)
        shift = np.random.uniform(-max_shift, max_shift)
        img = img * scale + shift
        img = np.clip(img, 0.0, 1.0)
        return img

    def random_gaussian_noise(self, img, sigma=0.03):
        """
        Noise Gaussian kecil supaya lebih robust terhadap grain artefact.
        """
        img = img.astype(np.float32)
        noise = np.random.normal(0.0, sigma, size=img.shape).astype(np.float32)
        img = img + noise
        img = np.clip(img, 0.0, 1.0)
        return img

    def random_translate(self, img, mask, max_shift=5):
        """
        Translasi 2D kecil.
        """
        h, w = img.shape
        tx = np.random.randint(-max_shift, max_shift + 1)
        ty = np.random.randint(-max_shift, max_shift + 1)

        M = np.float32([[1, 0, tx],
                        [0, 1, ty]])

        img_t = cv2.warpAffine(
            img, M, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0
        )

        mask_t = cv2.warpAffine(
            mask, M, (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0
        )

        return img_t, mask_t

    def augment_slice(self, img, mask):
        """
        Augmentasi ringan per slice.
        img  : (H, W) float32 0 sampai 1
        mask : (H, W) float32 atau int, 0 atau 1
        """
        img = img.astype(np.float32)
        mask = mask.astype(np.float32)

        # translasi kecil dengan probabilitas 0.3
        if np.random.rand() < 0.3:
            img, mask = self.random_translate(img, mask, max_shift=5)

        # intensity jitter dengan probabilitas 0.4
        if np.random.rand() < 0.4:
            img = self.random_intensity_jitter(img,
                                               max_scale=0.12,
                                               max_shift=0.06)

        # gaussian noise dengan probabilitas 0.3
        if np.random.rand() < 0.3:
            img = self.random_gaussian_noise(img, sigma=0.02)

        return img, mask

    # =========================================================
    #   Data generation
    # =========================================================
    def __data_generation(self, Batch_ids):
        """
        Generates data containing batch_size samples
        X : (batch_size * VOLUME_SLICES, H, W, 1)
        Y : (batch_size * VOLUME_SLICES, H, W, 1)
        """
        X = np.zeros((self.batch_size * VOLUME_SLICES, *self.dim, self.n_channels), dtype=np.float32)
        y = np.zeros((self.batch_size * VOLUME_SLICES, IMG_SIZE, IMG_SIZE), dtype=np.float32)

        temp = [Batch_ids[0][0]]  # asumsi batch_size = 1
        aug_mode = Batch_ids[0][1]

        # kasus yang perlu flip horizontal
        flip_list = ['0522c0555', '0522c0328', '0522c0576']

        for c, case_id in enumerate(temp):
            case_path = os.path.join(TRAIN_DATASET_PATH, case_id)

            # img dan seg
            data_path_img = os.path.join(case_path, 'img.nii')
            flair_raw = nib.load(data_path_img).get_fdata().astype(np.float32)

            # base normalize dulu
            flair = self.base_normalize(flair_raw)

            # hanya train yang kena windowing random
            if self.propose == "train":
                if np.random.rand() < 0.5:
                    flair = self.random_bone_window_normalized(flair)
            # valid: hanya base_normalize (sudah dilakukan)

            data_path_seg = os.path.join(case_path, 'Mandible.nii')
            seg = nib.load(data_path_seg).get_fdata()

            # sekarang pilih mode augmentasi utama (rotate / none)
            if aug_mode == 'none':
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.flip(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            1
                        )
                        y[idx, :, :] = cv2.flip(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            1
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.resize(
                            flair[:, :, j + VOLUME_START_AT],
                            (IMG_SIZE, IMG_SIZE)
                        )
                        y[idx, :, :] = cv2.resize(
                            seg[:, :, j + VOLUME_START_AT],
                            (IMG_SIZE, IMG_SIZE),
                            interpolation=cv2.INTER_NEAREST
                        )

            # ===== ROTASI AXIAL =====
            elif aug_mode == 'rotate-axial-5':
                derajat = 5
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = self.rotate_image(
                            cv2.flip(cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)), 1),
                            derajat
                        )
                        y[idx, :, :] = self.rotate_image(
                            cv2.flip(cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                interpolation=cv2.INTER_NEAREST), 1),
                            derajat
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = self.rotate_image(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            derajat
                        )
                        y[idx, :, :] = self.rotate_image(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            derajat
                        )

            elif aug_mode == 'rotate-axial-min-5':
                derajat = -5
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = self.rotate_image(
                            cv2.flip(cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)), 1),
                            derajat
                        )
                        y[idx, :, :] = self.rotate_image(
                            cv2.flip(cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                interpolation=cv2.INTER_NEAREST), 1),
                            derajat
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = self.rotate_image(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            derajat
                        )
                        y[idx, :, :] = self.rotate_image(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            derajat
                        )

            elif aug_mode == 'rotate-axial-10':
                derajat = 10
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = self.rotate_image(
                            cv2.flip(cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)), 1),
                            derajat
                        )
                        y[idx, :, :] = self.rotate_image(
                            cv2.flip(cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                interpolation=cv2.INTER_NEAREST), 1),
                            derajat
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = self.rotate_image(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            derajat
                        )
                        y[idx, :, :] = self.rotate_image(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            derajat
                        )

            elif aug_mode == 'rotate-axial-min-10':
                derajat = -10
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = self.rotate_image(
                            cv2.flip(cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)), 1),
                            derajat
                        )
                        y[idx, :, :] = self.rotate_image(
                            cv2.flip(cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                interpolation=cv2.INTER_NEAREST), 1),
                            derajat
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = self.rotate_image(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            derajat
                        )
                        y[idx, :, :] = self.rotate_image(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            derajat
                        )

            elif aug_mode == 'rotate-axial-15':
                derajat = 15
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = self.rotate_image(
                            cv2.flip(cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)), 1),
                            derajat
                        )
                        y[idx, :, :] = self.rotate_image(
                            cv2.flip(cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                interpolation=cv2.INTER_NEAREST), 1),
                            derajat
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = self.rotate_image(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            derajat
                        )
                        y[idx, :, :] = self.rotate_image(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            derajat
                        )

            elif aug_mode == 'rotate-axial-min-15':
                derajat = -15
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = self.rotate_image(
                            cv2.flip(cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)), 1),
                            derajat
                        )
                        y[idx, :, :] = self.rotate_image(
                            cv2.flip(cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                interpolation=cv2.INTER_NEAREST), 1),
                            derajat
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = self.rotate_image(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            derajat
                        )
                        y[idx, :, :] = self.rotate_image(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            derajat
                        )

            # ===== SAGITTAL =====
            elif aug_mode == 'rotate-sagital-5':
                derajat = 5
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.flip(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            1
                        )
                        y[idx, :, :] = cv2.flip(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            1
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE))
                        y[idx, :, :] = cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                  interpolation=cv2.INTER_NEAREST)

                for ii in range(X.shape[1]):
                    X[:, ii, :, 0] = self.rotate_image(X[:, ii, :, 0], derajat)
                    y[:, ii, :] = self.rotate_image(y[:, ii, :], derajat)

            elif aug_mode == 'rotate-sagital-min-5':
                derajat = -5
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.flip(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            1
                        )
                        y[idx, :, :] = cv2.flip(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            1
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE))
                        y[idx, :, :] = cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                  interpolation=cv2.INTER_NEAREST)

                for ii in range(X.shape[1]):
                    X[:, ii, :, 0] = self.rotate_image(X[:, ii, :, 0], derajat)
                    y[:, ii, :] = self.rotate_image(y[:, ii, :], derajat)

            elif aug_mode == 'rotate-sagital-10':
                derajat = 10
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.flip(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            1
                        )
                        y[idx, :, :] = cv2.flip(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            1
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE))
                        y[idx, :, :] = cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                  interpolation=cv2.INTER_NEAREST)

                for ii in range(X.shape[1]):
                    X[:, ii, :, 0] = self.rotate_image(X[:, ii, :, 0], derajat)
                    y[:, ii, :] = self.rotate_image(y[:, ii, :], derajat)

            elif aug_mode == 'rotate-sagital-min-10':
                derajat = -10
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.flip(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            1
                        )
                        y[idx, :, :] = cv2.flip(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            1
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE))
                        y[idx, :, :] = cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                  interpolation=cv2.INTER_NEAREST)

                for ii in range(X.shape[1]):
                    X[:, ii, :, 0] = self.rotate_image(X[:, ii, :, 0], derajat)
                    y[:, ii, :] = self.rotate_image(y[:, ii, :], derajat)

            elif aug_mode == 'rotate-sagital-15':
                derajat = 15
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.flip(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            1
                        )
                        y[idx, :, :] = cv2.flip(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            1
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE))
                        y[idx, :, :] = cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                  interpolation=cv2.INTER_NEAREST)

                for ii in range(X.shape[1]):
                    X[:, ii, :, 0] = self.rotate_image(X[:, ii, :, 0], derajat)
                    y[:, ii, :] = self.rotate_image(y[:, ii, :], derajat)

            elif aug_mode == 'rotate-sagital-min-15':
                derajat = -15
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.flip(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            1
                        )
                        y[idx, :, :] = cv2.flip(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            1
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE))
                        y[idx, :, :] = cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                  interpolation=cv2.INTER_NEAREST)

                for ii in range(X.shape[1]):
                    X[:, ii, :, 0] = self.rotate_image(X[:, ii, :, 0], derajat)
                    y[:, ii, :] = self.rotate_image(y[:, ii, :], derajat)

            # ===== CORONAL =====
            elif aug_mode == 'rotate-coronal-5':
                derajat = 5
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.flip(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            1
                        )
                        y[idx, :, :] = cv2.flip(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            1
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE))
                        y[idx, :, :] = cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                  interpolation=cv2.INTER_NEAREST)

                for ii in range(X.shape[2]):
                    X[:, :, ii, 0] = self.rotate_image(X[:, :, ii, 0], derajat)
                    y[:, :, ii] = self.rotate_image(y[:, :, ii], derajat)

            elif aug_mode == 'rotate-coronal-min-5':
                derajat = -5
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.flip(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            1
                        )
                        y[idx, :, :] = cv2.flip(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            1
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE))
                        y[idx, :, :] = cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                  interpolation=cv2.INTER_NEAREST)

                for ii in range(X.shape[2]):
                    X[:, :, ii, 0] = self.rotate_image(X[:, :, ii, 0], derajat)
                    y[:, :, ii] = self.rotate_image(y[:, :, ii], derajat)

            elif aug_mode == 'rotate-coronal-10':
                derajat = 10
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.flip(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            1
                        )
                        y[idx, :, :] = cv2.flip(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            1
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE))
                        y[idx, :, :] = cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                  interpolation=cv2.INTER_NEAREST)

                for ii in range(X.shape[2]):
                    X[:, :, ii, 0] = self.rotate_image(X[:, :, ii, 0], derajat)
                    y[:, :, ii] = self.rotate_image(y[:, :, ii], derajat)

            elif aug_mode == 'rotate-coronal-min-10':
                derajat = -10
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.flip(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            1
                        )
                        y[idx, :, :] = cv2.flip(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            1
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE))
                        y[idx, :, :] = cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                  interpolation=cv2.INTER_NEAREST)

                for ii in range(X.shape[2]):
                    X[:, :, ii, 0] = self.rotate_image(X[:, :, ii, 0], derajat)
                    y[:, :, ii] = self.rotate_image(y[:, :, ii], derajat)

            elif aug_mode == 'rotate-coronal-15':
                derajat = 15
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.flip(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            1
                        )
                        y[idx, :, :] = cv2.flip(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            1
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE))
                        y[idx, :, :] = cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                  interpolation=cv2.INTER_NEAREST)

                for ii in range(X.shape[2]):
                    X[:, :, ii, 0] = self.rotate_image(X[:, :, ii, 0], derajat)
                    y[:, :, ii] = self.rotate_image(y[:, :, ii], derajat)

            elif aug_mode == 'rotate-coronal-min-15':
                derajat = -15
                if case_id in flip_list:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.flip(
                            cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE)),
                            1
                        )
                        y[idx, :, :] = cv2.flip(
                            cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST),
                            1
                        )
                else:
                    for j in range(VOLUME_SLICES):
                        idx = j + VOLUME_SLICES * c
                        X[idx, :, :, 0] = cv2.resize(flair[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE))
                        y[idx, :, :] = cv2.resize(seg[:, :, j + VOLUME_START_AT], (IMG_SIZE, IMG_SIZE),
                                                  interpolation=cv2.INTER_NEAREST)

                for ii in range(X.shape[2]):
                    X[:, :, ii, 0] = self.rotate_image(X[:, :, ii, 0], derajat)
                    y[:, :, ii] = self.rotate_image(y[:, :, ii], derajat)

        # =====================================================
        #   Augmentasi tambahan slice wise hanya untuk train
        # =====================================================
        if self.propose == "train":
            total_slices = self.batch_size * VOLUME_SLICES
            for idx in range(total_slices):
                img_slice = X[idx, :, :, 0]
                mask_slice = y[idx, :, :]

                img_aug, mask_aug = self.augment_slice(img_slice, mask_slice)

                X[idx, :, :, 0] = img_aug
                y[idx, :, :] = mask_aug

        # mapping label sama seperti kode aslimu
        y[y == 2] = 1
        y[y == 4] = 3
        Y = np.expand_dims(y, axis=-1)

        return X, Y
