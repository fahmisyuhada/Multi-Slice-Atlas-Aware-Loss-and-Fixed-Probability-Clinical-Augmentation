class DataGenerator(keras.utils.Sequence):
    """
    DataGenerator untuk UNET 2D:
    - Cache volume 3D (S, H, W) per case
    - Augmentasi dilakukan di volume
    - Di __getitem__, ambil 1 slice axial 2D per sample untuk UNET2D (H, W, 1)
    """
    
    def __init__(self, 
                 list_IDs: List[Tuple[str, str]], 
                 dim: Tuple[int, int] = (128, 128),
                 batch_size: int = 1, 
                 n_channels: int = 1,
                 shuffle: bool = True, 
                 mode: str = 'train',
                 
                 # Spatial augmentations
                 rotation_prob: float = 0.7,
                 crop_prob: float = 0.5,
                 crop_size: Union[int, Tuple[int, int, int]] = 112,
                 crop_margins: Union[int, Tuple[int, int, int]] = (10, 10, 10),
                 crop_type: str = 'both',
                 
                 # Intensity augmentations
                 intensity_prob: float = 0.4,
                 contrast_range: Tuple[float, float] = (0.8, 1.2),
                 brightness_mu: float = 0.0,
                 brightness_sigma: float = 0.1,
                 brightness_multiplier_range: Tuple[float, float] = (0.9, 1.1),
                 gamma_range: Tuple[float, float] = (0.7, 1.3),
                 
                 # CT-specific augmentations
                 window_prob: float = 0.6,
                 adaptive_windowing: bool = True,
                 
                 # Mask binary threshold
                 mask_threshold: float = 0.5,
                 
                 # Debug and visualization
                 debug_mode: bool = False,
                 visualize_aug: bool = False,
                 
                 # Research mode
                 research_mode: bool = True,
                 seed: Optional[int] = 42):
        
        super().__init__()
        
        # Set seed
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
            
        self.dim = dim              # (H, W) untuk output UNET2D
        self.batch_size = batch_size
        self.list_IDs = list_IDs    # list of (case_id, aug_mode)
        self.n_channels = n_channels
        self.shuffle = shuffle
        self.mode = mode            # 'train' atau 'valid'
        
        # Augmentation probabilities
        self.rotation_prob = rotation_prob
        self.crop_prob = crop_prob
        self.intensity_prob = intensity_prob
        self.window_prob = window_prob
        
        # Augmentation parameters
        self.adaptive_windowing = adaptive_windowing
        self.crop_size = crop_size
        self.crop_margins = crop_margins
        self.crop_type = crop_type
        
        # Mask threshold untuk binerisasi
        self.mask_threshold = mask_threshold
        
        # Intensity augmentation parameters
        self.contrast_range = contrast_range
        self.brightness_mu = brightness_mu
        self.brightness_sigma = brightness_sigma
        self.brightness_multiplier_range = brightness_multiplier_range
        self.gamma_range = gamma_range
        
        # Debug and visualization
        self.debug_mode = debug_mode
        self.visualize_aug = visualize_aug
        self.research_mode = research_mode
        
        # Validasi
        if mode not in ['train', 'valid']:
            warnings.warn(f"Mode '{mode}' tidak dikenal, menggunakan 'train'")
            self.mode = 'train'
            
        if crop_type not in ['random', 'center', 'both']:
            warnings.warn(f"Crop type '{crop_type}' tidak dikenal, menggunakan 'both'")
            self.crop_type = 'both'
            
        # Case yang perlu di flip kiri kanan
        self.flip_ids = {'0522c0555', '0522c0328', '0522c0576'}
        
        # Windowing presets
        self.window_presets = {
            'bone_standard': {'ww': 1800, 'wl': 400},
            'bone_wide': {'ww': 2000, 'wl': 500},
            'bone_narrow': {'ww': 1500, 'wl': 300},
            'soft_tissue': {'ww': 400, 'wl': 50},
            'custom1': {'ww': 2200, 'wl': 600},
            'custom2': {'ww': 1600, 'wl': 350},
            'none': {'ww': None, 'wl': None}
        }
        
        self.bone_windows = ['bone_standard', 'bone_wide', 'bone_narrow', 'custom1', 'custom2']
        
        # Mode rotasi sesuai aug_modes
        self.rotation_modes = {
            'none': {'plane': None, 'angle': 0},
            'rotate-axial-3': {'plane': 'axial', 'angle': 3},
            'rotate-axial-min-3': {'plane': 'axial', 'angle': -3},
            'rotate-axial-5': {'plane': 'axial', 'angle': 5},
            'rotate-axial-min-5': {'plane': 'axial', 'angle': -5},
            'rotate-axial-8': {'plane': 'axial', 'angle': 8},
            'rotate-axial-min-8': {'plane': 'axial', 'angle': -8},
            'rotate-sagital-3': {'plane': 'sagittal', 'angle': 3},
            'rotate-sagital-min-3': {'plane': 'sagittal', 'angle': -3},
            'rotate-sagital-5': {'plane': 'sagittal', 'angle': 5},
            'rotate-sagital-min-5': {'plane': 'sagittal', 'angle': -5},
            'rotate-sagital-8': {'plane': 'sagittal', 'angle': 8},
            'rotate-sagital-min-8': {'plane': 'sagittal', 'angle': -8},
            'rotate-coronal-3': {'plane': 'coronal', 'angle': 3},
            'rotate-coronal-min-3': {'plane': 'coronal', 'angle': -3},
            'rotate-coronal-5': {'plane': 'coronal', 'angle': 5},
            'rotate-coronal-min-5': {'plane': 'coronal', 'angle': -5},
            'rotate-coronal-8': {'plane': 'coronal', 'angle': 8},
            'rotate-coronal-min-8': {'plane': 'coronal', 'angle': -8},
        }
        
        # Research tracking
        if research_mode:
            self.augmentation_stats = {
                'total_batches': 0,
                'total_samples': 0,
                'rotation_applied': 0,
                'windowing_applied': 0,
                'cropping_applied': 0,
                'intensity_applied': 0,
                'contrast_augmented': 0,
                'brightness_augmented': 0,
                'gamma_augmented': 0,
                'window_types': {
                    'bone_standard': 0,
                    'bone_wide': 0,
                    'bone_narrow': 0,
                    'soft_tissue': 0,
                    'custom1': 0,
                    'custom2': 0,
                    'none': 0,
                    'adaptive': 0
                },
                'rotation_angles': [],
                'rotation_planes': [],
                'crop_types': {
                    'random': 0,
                    'center': 0,
                    'none': 0
                },
                'crop_sizes': [],
                'original_sizes': [],
                'intensity_params': {
                    'contrast_factors': [],
                    'brightness_shifts': [],
                    'gamma_values': []
                },
                'mask_binary_check': {
                    'total_masks': 0,
                    'binary_masks': 0,
                    'non_binary_masks': 0,
                    'unique_values': []
                }
            }
        
        # Cache management
        self.cache = {}
        self._unique_cases = sorted({case_id for case_id, _ in list_IDs})
        
        # Convert crop_size ke tuple jika int
        if isinstance(self.crop_size, int):
            self.crop_size = (self.crop_size, self.crop_size, 128)
        
        # Convert crop_margins ke tuple jika int
        if isinstance(self.crop_margins, int):
            self.crop_margins = (self.crop_margins,
                                 self.crop_margins,
                                 self.crop_margins // 2)
        
        # Build cache
        if batch_size > 0 and len(list_IDs) > 0:
            self._build_cache()
            
        self.on_epoch_end()
        
        if self.debug_mode:
            print("DataGenerator initialized")
            print("  Mode:", self.mode)
            print("  Batch size:", self.batch_size)
            print("  Total samples:", len(self.list_IDs))
            print("  Output dim (H, W):", self.dim)
    
    # ================= CACHE =================
    
    def _build_cache(self):
        for case_id in self._unique_cases:
            if case_id in self.cache:
                continue
            try:
                self._load_and_cache_case(case_id)
            except Exception as e:
                warnings.warn(f"Gagal load case {case_id}: {str(e)}")
    
    def _load_and_cache_case(self, case_id: str):
        VOLUME_SLICES = 128
        VOLUME_START_AT = 60
        TRAIN_DATASET_PATH = './nii_pddca_reslice_512_512_256/'
        
        IMG_SIZE = self.dim[0]  # penting, konsisten dengan UNET2D
        
        case_path = os.path.join(TRAIN_DATASET_PATH, case_id)
        img_path = os.path.join(case_path, 'img.nii')
        seg_path = os.path.join(case_path, 'Mandible.nii')
        
        img_raw = nib.load(img_path).get_fdata().astype(np.float32)
        seg_raw = nib.load(seg_path).get_fdata().astype(np.float32)
        
        # Normalisasi ke [0, 1]
        img_min, img_max = np.min(img_raw), np.max(img_raw)
        if img_max > img_min:
            img_raw = (img_raw - img_min) / (img_max - img_min)
        else:
            img_raw = np.zeros_like(img_raw)
        
        img_slices = []
        seg_slices = []
        
        for j in range(VOLUME_SLICES):
            z = min(j + VOLUME_START_AT, img_raw.shape[2] - 1)
            
            img_slice = cv2.resize(img_raw[:, :, z], (IMG_SIZE, IMG_SIZE))
            seg_slice = cv2.resize(seg_raw[:, :, z],
                                   (IMG_SIZE, IMG_SIZE),
                                   interpolation=cv2.INTER_NEAREST)
            
            img_slices.append(img_slice)
            seg_slices.append(seg_slice)
        
        img_vol = np.stack(img_slices, axis=0).astype(np.float32)  # (S, H, W)
        seg_vol = np.stack(seg_slices, axis=0).astype(np.float32)
        
        # Binerisasi mask
        seg_vol = (seg_vol > 0).astype(np.float32)
        
        unique_vals = np.unique(seg_vol)
        if not set(unique_vals).issubset({0.0, 1.0}):
            warnings.warn(f"Case {case_id}: Mask values {unique_vals} tidak binary, force threshold")
            seg_vol = (seg_vol > self.mask_threshold).astype(np.float32)
        
        self.cache[case_id] = {
            'img': img_vol,
            'seg': seg_vol,
            'original_stats': {
                'mean': float(np.mean(img_vol)),
                'std': float(np.std(img_vol)),
                'min': float(np.min(img_vol)),
                'max': float(np.max(img_vol))
            },
            'original_shape': img_vol.shape
        }
        
        if self.debug_mode:
            print(f"Cached case {case_id} shape:", img_vol.shape)
    
        del img_raw, seg_raw
        gc.collect()
    
    # ================= ROTATION 3D =================
    
    def apply_3d_rotation(self, volume, mask, plane, angle):
        if angle == 0 or plane is None:
            return volume.copy(), mask.copy()
        
        if self.research_mode:
            self.augmentation_stats['rotation_angles'].append(abs(angle))
            self.augmentation_stats['rotation_planes'].append(plane)
        
        if plane == 'axial':
            rotated_vol = np.zeros_like(volume)
            rotated_mask = np.zeros_like(mask)
            for i in range(volume.shape[0]):
                rotated_vol[i] = rotate(volume[i],
                                        angle=angle,
                                        resize=False,
                                        order=1,
                                        mode='constant',
                                        cval=0.0,
                                        preserve_range=True)
                rotated_mask[i] = rotate(mask[i],
                                         angle=angle,
                                         resize=False,
                                         order=0,
                                         mode='constant',
                                         cval=0.0,
                                         preserve_range=True)
        
        elif plane == 'sagittal':
            rotated_vol = np.zeros_like(volume)
            rotated_mask = np.zeros_like(mask)
            for w in range(volume.shape[2]):
                sag_img = volume[:, :, w].T
                sag_mask = mask[:, :, w].T
                rot_img = rotate(sag_img, angle=angle, resize=False,
                                 order=1, mode='constant', cval=0.0, preserve_range=True)
                rot_mask = rotate(sag_mask, angle=angle, resize=False,
                                  order=0, mode='constant', cval=0.0, preserve_range=True)
                rotated_vol[:, :, w] = rot_img.T
                rotated_mask[:, :, w] = rot_mask.T
        
        elif plane == 'coronal':
            rotated_vol = np.zeros_like(volume)
            rotated_mask = np.zeros_like(mask)
            for h in range(volume.shape[1]):
                cor_img = volume[:, h, :]
                cor_mask = mask[:, h, :]
                rot_img = rotate(cor_img, angle=angle, resize=False,
                                 order=1, mode='constant', cval=0.0, preserve_range=True)
                rot_mask = rotate(cor_mask, angle=angle, resize=False,
                                  order=0, mode='constant', cval=0.0, preserve_range=True)
                rotated_vol[:, h, :] = rot_img
                rotated_mask[:, h, :] = rot_mask
        else:
            warnings.warn(f"Unknown rotation plane: {plane}")
            return volume.copy(), mask.copy()
        
        rotated_mask = (rotated_mask > 0.5).astype(np.float32)
        return rotated_vol, rotated_mask
    
    # ================= WINDOWING =================
    
    def apply_bone_windowing(self, volume, window_type='random'):
        if window_type == 'none':
            return volume
        
        if window_type == 'random':
            selected = random.choice(self.bone_windows)
            preset = self.window_presets[selected]
            if self.research_mode:
                self.augmentation_stats['window_types'][selected] += 1
        elif window_type == 'adaptive':
            return self._apply_adaptive_windowing(volume)
        else:
            if window_type in self.window_presets:
                preset = self.window_presets[window_type]
                if self.research_mode:
                    self.augmentation_stats['window_types'][window_type] += 1
            else:
                preset = self.window_presets['bone_standard']
        
        if preset['ww'] is None:
            return volume
        
        HU_MIN = -1000.0
        HU_MAX = 3000.0
        HU_RANGE = HU_MAX - HU_MIN
        
        ww_norm = preset['ww'] / HU_RANGE
        wl_norm = (preset['wl'] - HU_MIN) / HU_RANGE
        
        low = wl_norm - ww_norm / 2.0
        high = wl_norm + ww_norm / 2.0
        
        low = np.clip(low, 0.0, 1.0)
        high = np.clip(high, 0.0, 1.0)
        
        windowed = np.clip(volume, low, high)
        if high > low:
            windowed = (windowed - low) / (high - low + 1e-8)
        return windowed
    
    def _apply_adaptive_windowing(self, volume):
        mean_val = np.mean(volume)
        std_val = np.std(volume)
        
        if std_val < 0.1:
            ww = random.uniform(2000, 2500)
            wl = random.uniform(300, 500)
        elif mean_val > 0.7:
            ww = random.uniform(1500, 1800)
            wl = random.uniform(200, 400)
        elif mean_val < 0.3:
            ww = random.uniform(1800, 2200)
            wl = random.uniform(400, 600)
        else:
            ww = random.uniform(1700, 1900)
            wl = random.uniform(350, 450)
        
        HU_MIN = -1000.0
        HU_MAX = 3000.0
        HU_RANGE = HU_MAX - HU_MIN
        
        ww_norm = ww / HU_RANGE
        wl_norm = (wl - HU_MIN) / HU_RANGE
        
        low = wl_norm - ww_norm / 2.0
        high = wl_norm + ww_norm / 2.0
        
        low = np.clip(low, 0.0, 1.0)
        high = np.clip(high, 0.0, 1.0)
        
        windowed = np.clip(volume, low, high)
        if high > low:
            windowed = (windowed - low) / (high - low + 1e-8)
        
        if self.research_mode:
            self.augmentation_stats['window_types']['adaptive'] += 1
        
        return windowed
    
    # ================= CROPPING =================
    
    def apply_cropping(self, volume, mask, crop_type='random'):
        if crop_type == 'both':
            crop_type = random.choice(['random', 'center'])
        
        if self.research_mode:
            self.augmentation_stats['original_sizes'].append(volume.shape)
        
        if crop_type == 'random':
            vol, msk = self._random_crop(volume, mask)
            if self.research_mode:
                self.augmentation_stats['crop_types']['random'] += 1
            return vol, msk
        elif crop_type == 'center':
            vol, msk = self._center_crop(volume, mask)
            if self.research_mode:
                self.augmentation_stats['crop_types']['center'] += 1
            return vol, msk
        else:
            if self.research_mode:
                self.augmentation_stats['crop_types']['none'] += 1
            return volume.copy(), mask.copy()
    
    def _random_crop(self, volume, mask):
        d, h, w = volume.shape
        
        crop_size_adj = list(self.crop_size)
        for i, (dim, csize) in enumerate(zip([d, h, w], self.crop_size)):
            if dim < csize:
                crop_size_adj[i] = dim
        
        crop_size_list = list(crop_size_adj)
        lbs = []
        for dim_size, crop_size_i, margin in zip([d, h, w], crop_size_list, self.crop_margins):
            effective_margin = min(margin, max((dim_size - crop_size_i) // 2, 0))
            if dim_size - crop_size_i - effective_margin > effective_margin:
                lower_bound = np.random.randint(effective_margin,
                                                dim_size - crop_size_i - effective_margin)
            else:
                lower_bound = max((dim_size - crop_size_i) // 2, 0)
            lbs.append(lower_bound)
        
        cropped_vol = volume[lbs[0]:lbs[0] + crop_size_list[0],
                             lbs[1]:lbs[1] + crop_size_list[1],
                             lbs[2]:lbs[2] + crop_size_list[2]]
        cropped_mask = mask[lbs[0]:lbs[0] + crop_size_list[0],
                            lbs[1]:lbs[1] + crop_size_list[1],
                            lbs[2]:lbs[2] + crop_size_list[2]]
        
        resized_vol = cropped_vol
        resized_mask = cropped_mask
        
        if tuple(cropped_vol.shape) != (d, h, w):
            resized_vol = np.zeros((d, h, w), dtype=np.float32)
            resized_mask = np.zeros((d, h, w), dtype=np.float32)
            for i in range(d):
                if i < cropped_vol.shape[0]:
                    resized_vol[i] = cv2.resize(cropped_vol[i], (w, h), interpolation=cv2.INTER_LINEAR)
                    resized_mask[i] = cv2.resize(cropped_mask[i], (w, h), interpolation=cv2.INTER_NEAREST)
        
        resized_mask = (resized_mask > 0.5).astype(np.float32)
        
        if self.research_mode:
            self.augmentation_stats['crop_sizes'].append(crop_size_list)
        
        return resized_vol, resized_mask
    
    def _center_crop(self, volume, mask):
        d, h, w = volume.shape
        
        crop_size_adj = list(self.crop_size)
        for i, (dim, csize) in enumerate(zip([d, h, w], self.crop_size)):
            if dim < csize:
                crop_size_adj[i] = dim
        
        crop_size_list = list(crop_size_adj)
        lbs = []
        for dim_size, crop_size_i in zip([d, h, w], crop_size_list):
            lbs.append(max((dim_size - crop_size_i) // 2, 0))
        
        cropped_vol = volume[lbs[0]:lbs[0] + crop_size_list[0],
                             lbs[1]:lbs[1] + crop_size_list[1],
                             lbs[2]:lbs[2] + crop_size_list[2]]
        cropped_mask = mask[lbs[0]:lbs[0] + crop_size_list[0],
                            lbs[1]:lbs[1] + crop_size_list[1],
                            lbs[2]:lbs[2] + crop_size_list[2]]
        
        resized_vol = cropped_vol
        resized_mask = cropped_mask
        
        if tuple(cropped_vol.shape) != (d, h, w):
            resized_vol = np.zeros((d, h, w), dtype=np.float32)
            resized_mask = np.zeros((d, h, w), dtype=np.float32)
            for i in range(d):
                if i < cropped_vol.shape[0]:
                    resized_vol[i] = cv2.resize(cropped_vol[i], (w, h), interpolation=cv2.INTER_LINEAR)
                    resized_mask[i] = cv2.resize(cropped_mask[i], (w, h), interpolation=cv2.INTER_NEAREST)
        
        resized_mask = (resized_mask > 0.5).astype(np.float32)
        
        if self.research_mode:
            self.augmentation_stats['crop_sizes'].append(crop_size_list)
        
        return resized_vol, resized_mask
    
    # ================= INTENSITY AUG =================
    
    def _apply_intensity_augmentation(self, volume: np.ndarray) -> np.ndarray:
        augmented = volume.astype(np.float32).copy()
        
        # Contrast
        if random.random() < 0.3:
            factor = random.uniform(self.contrast_range[0], self.contrast_range[1])
            mean_val = float(np.mean(augmented))
            augmented = (augmented - mean_val) * factor + mean_val
            if self.research_mode:
                self.augmentation_stats['contrast_augmented'] += 1
                self.augmentation_stats['intensity_params']['contrast_factors'].append(float(factor))
        
        # Additive brightness
        if random.random() < 0.3:
            shift = float(np.random.normal(self.brightness_mu, self.brightness_sigma))
            augmented = augmented + shift
            if self.research_mode:
                self.augmentation_stats['brightness_augmented'] += 1
                self.augmentation_stats['intensity_params']['brightness_shifts'].append(shift)
        
        # Multiplicative brightness
        if random.random() < 0.3:
            mult = random.uniform(self.brightness_multiplier_range[0],
                                  self.brightness_multiplier_range[1])
            augmented = augmented * float(mult)
            if self.research_mode:
                self.augmentation_stats['brightness_augmented'] += 1
                self.augmentation_stats['intensity_params']['brightness_shifts'].append(float(mult))
        
        # Gamma
        if random.random() < 0.3:
            gamma = random.uniform(self.gamma_range[0], self.gamma_range[1])
            min_val = float(augmented.min())
            max_val = float(augmented.max())
            rng = max_val - min_val
            if rng > 1e-8:
                norm = (augmented - min_val) / (rng + 1e-8)
                norm = np.clip(norm, 0.0, 1.0)
                norm = np.power(norm, gamma)
                augmented = norm * rng + min_val
            if self.research_mode:
                self.augmentation_stats['gamma_augmented'] += 1
                self.augmentation_stats['intensity_params']['gamma_values'].append(float(gamma))
        
        augmented = np.clip(augmented, 0.0, 1.0)
        return augmented
    
    # ================= KERAS SEQUENCE =================
    
    def __len__(self) -> int:
        return int(np.floor(len(self.list_IDs) / self.batch_size))
    
    def on_epoch_end(self):
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle and self.mode == 'train':
            np.random.shuffle(self.indexes)
    
    def __getitem__(self, index: int):
        """
        Output untuk UNET 2D:
        X: (batch, H, W, 1)
        Y: (batch, H, W, 1)
        """
        batch_indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch_IDs = [self.list_IDs[i] for i in batch_indexes]
        
        H, W = self.dim
        X = np.zeros((self.batch_size, H, W, 1), dtype=np.float32)
        y = np.zeros((self.batch_size, H, W, 1), dtype=np.float32)
        
        for i, ID in enumerate(batch_IDs):
            volume, mask = self._generate_single(ID)  # (S, H, W)
            
            # Pilih slice axial
            if self.mode == 'train':
                slice_idx = np.random.randint(volume.shape[0])   # random slice
            else:
                slice_idx = volume.shape[0] // 2                  # slice tengah untuk validasi
            
            img_slice = volume[slice_idx]  # (H, W)
            msk_slice = mask[slice_idx]    # (H, W)
            
            X[i, :, :, 0] = img_slice
            y[i, :, :, 0] = msk_slice
        
        if self.research_mode:
            self.augmentation_stats['total_batches'] += 1
            self.augmentation_stats['total_samples'] += len(batch_IDs)
        
        return X, y
    
    def _generate_single(self, ID_tuple: Tuple[str, str]):
        """
        Ambil volume 3D dari cache, terapkan augmentasi, dan return volume dan mask (S, H, W).
        """
        case_id, aug_mode = ID_tuple
        
        if case_id not in self.cache:
            self._load_and_cache_case(case_id)
        
        volume = self.cache[case_id]['img'].copy()  # (S, H, W)
        mask = self.cache[case_id]['seg'].copy()    # (S, H, W)
        
        # Flip kiri kanan jika termasuk flip_ids
        if case_id in self.flip_ids:
            volume = volume[:, :, ::-1]
            mask = mask[:, :, ::-1]
        
        if self.mode == 'train':
            # Windowing
            if random.random() < self.window_prob:
                window_type = 'adaptive' if (self.adaptive_windowing and random.random() < 0.5) else 'random'
                volume = self.apply_bone_windowing(volume, window_type)
                if self.research_mode:
                    self.augmentation_stats['windowing_applied'] += 1
            
            # Rotasi 3D dari aug_mode
            rot_cfg = self.rotation_modes.get(aug_mode, self.rotation_modes['none'])
            if rot_cfg['plane'] is not None and rot_cfg['angle'] != 0:
                volume, mask = self.apply_3d_rotation(volume, mask,
                                                      plane=rot_cfg['plane'],
                                                      angle=rot_cfg['angle'])
                if self.research_mode:
                    self.augmentation_stats['rotation_applied'] += 1
            
            # Cropping
            if random.random() < self.crop_prob:
                volume, mask = self.apply_cropping(volume, mask, self.crop_type)
                if self.research_mode:
                    self.augmentation_stats['cropping_applied'] += 1
            
            # Intensity
            if random.random() < self.intensity_prob:
                volume = self._apply_intensity_augmentation(volume)
                if self.research_mode:
                    self.augmentation_stats['intensity_applied'] += 1
        
        # Pastikan mask binary
        mask = (mask > self.mask_threshold).astype(np.float32)
        
        # Track mask
        if self.research_mode:
            uniq = np.unique(mask)
            self.augmentation_stats['mask_binary_check']['total_masks'] += 1
            if np.all(np.isin(uniq, [0.0, 1.0])):
                self.augmentation_stats['mask_binary_check']['binary_masks'] += 1
            else:
                self.augmentation_stats['mask_binary_check']['non_binary_masks'] += 1
            self.augmentation_stats['mask_binary_check']['unique_values'].append(uniq.tolist())
        
        return volume.astype(np.float32), mask.astype(np.float32)
    
    def get_augmentation_stats(self):
        if not self.research_mode:
            return None
        return self.augmentation_stats
