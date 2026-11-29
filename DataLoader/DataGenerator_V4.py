import os
import cv2
import numpy as np
import nibabel as nib
import keras
from skimage.transform import rotate

VOLUME_SLICES = 128
VOLUME_START_AT = 60  # first slice index
TRAIN_DATASET_PATH = './nii_pddca_reslice_512_512_256/'
IMG_SIZE = 128


class DataGenerator(keras.utils.Sequence):
    """
    list_IDs: list of (case_id, aug_mode)
              aug_mode example: 'none', 'rotate-axial-3', 'rotate-axial-min-5',
              'rotate-sagital-8', 'rotate-coronal-min-8', etc.
    """

    def __init__(self, list_IDs, dim=(IMG_SIZE, IMG_SIZE), batch_size=1,
                 n_channels=1, shuffle=True, propose='train'):
        self.dim = dim
        self.batch_size = batch_size
        self.list_IDs = list_IDs
        self.n_channels = n_channels
        self.shuffle = shuffle
        self.propose = propose  # 'train' or 'valid'
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.list_IDs) / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        Batch_ids = [self.list_IDs[k] for k in indexes]
        X, Y = self.__data_generation(Batch_ids)
        return X, Y

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    # ---------- util rotate 2D ----------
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

    # ---------- intensitas ----------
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
        """
        volume diharapkan sudah di-[0,1] dari base_normalize.
        Preset WW/WL berbasis HU, diaproksimasi ke [0,1] domain.
        """
        presets = [
            (1500, 300),
            (1800, 400),
            (2000, 350),
            (2500, 450),
            (None, None)  # no windowing (identity)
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

    # ---------- main generator ----------
    def __data_generation(self, Batch_ids):
        X = np.zeros((self.batch_size * VOLUME_SLICES, *self.dim, self.n_channels),
                     dtype=np.float32)
        y = np.zeros((self.batch_size * VOLUME_SLICES, self.dim[0], self.dim[1]),
                     dtype=np.float32)

        # case yang harus di-flip kanan–kiri
        flip_ids = ['0522c0555', '0522c0328', '0522c0576']

        # asumsikan batch_size=1 (seperti setup kamu sekarang)
        temp = [Batch_ids[0][0]]
        aug_mode = Batch_ids[0][1]  # string mode augmentasi, seperti 'none', 'rotate-axial-3', dll.

        for c, case_id in enumerate(temp):
            case_path = os.path.join(TRAIN_DATASET_PATH, case_id)

            # ---- load image ----
            data_path = os.path.join(case_path, 'img.nii')
            flair_raw = nib.load(data_path).get_fdata().astype(np.float32)

            flair = self.base_normalize(flair_raw)
            if self.propose == "train":
                if np.random.rand() < 0.5:
                    flair = self.random_bone_window_normalized(flair)
            # validasi: hanya base_normalize (tanpa windowing tambahan)

            # ---- load mask ----
            seg_path = os.path.join(case_path, 'Mandible.nii')
            seg = nib.load(seg_path).get_fdata().astype(np.float32)

            # ---- isi volume dasar (tanpa rotasi) ----
            for j in range(VOLUME_SLICES):
                idx = j + VOLUME_SLICES * c
                slice_img = cv2.resize(flair[:, :, j + VOLUME_START_AT],
                                       (IMG_SIZE, IMG_SIZE))
                slice_seg = cv2.resize(seg[:, :, j + VOLUME_START_AT],
                                       (IMG_SIZE, IMG_SIZE),
                                       interpolation=cv2.INTER_NEAREST)

                if case_id in flip_ids:
                    slice_img = cv2.flip(slice_img, 1)
                    slice_seg = cv2.flip(slice_seg, 1)

                X[idx, :, :, 0] = slice_img
                y[idx, :, :] = slice_seg

        # ---- apply rotation sesuai aug_mode ----
        # aug_mode example: 'none', 'rotate-axial-3', 'rotate-sagital-min-5', 'rotate-coronal-8'
        if aug_mode is not None and aug_mode != 'none':
            parts = aug_mode.split('-')
            # expected patterns:
            # ['rotate', 'axial', '3']
            # ['rotate', 'axial', 'min', '5']
            if len(parts) < 3:
                raise ValueError(f"Unknown aug_mode format: {aug_mode}")

            plane = parts[1]  # 'axial', 'sagital', or 'coronal'
            sign = -1 if 'min' in parts else 1
            # degree is always last element: 3,5,8
            deg = int(parts[-1])
            angle = sign * deg

            if plane == 'axial':
                # rotasi per-slice di bidang axial
                for idx in range(self.batch_size * VOLUME_SLICES):
                    X[idx, :, :, 0] = self.rotate_image(X[idx, :, :, 0], angle)
                    y[idx, :, :] = self.rotate_image(y[idx, :, :], angle)

            elif plane == 'sagital':
                # sagital: slice sepanjang axis=1
                H = self.dim[0]
                for ii in range(H):
                    # X[:, ii, :, 0] berbentuk (num_slices, W)
                    X[:, ii, :, 0] = self.rotate_image(X[:, ii, :, 0], angle)
                    y[:, ii, :] = self.rotate_image(y[:, ii, :], angle)

            elif plane == 'coronal':
                # coronal: slice sepanjang axis=2
                W = self.dim[1]
                for ii in range(W):
                    X[:, :, ii, 0] = self.rotate_image(X[:, :, ii, 0], angle)
                    y[:, :, ii] = self.rotate_image(y[:, :, ii], angle)
            else:
                raise ValueError(f"Unknown rotation plane in aug_mode: {aug_mode}")

        # ---- mapping label ----
        y[y == 2] = 1
        y[y == 4] = 3
        Y = np.expand_dims(y, axis=-1)  # (batch*slices, 128, 128, 1)

        # scaling akhir (opsional, mengikuti kode kamu sebelumnya)
        X_max = np.max(X) if np.max(X) > 0 else 1.0
        return X / X_max, Y
