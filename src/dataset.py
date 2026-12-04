import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import random
import pandas as pd
from scipy.io import loadmat
import tifffile
import config
from utils import get_mackeno_normHE

# H, E stain OD vectors (from Ruifrok and Johnston, 2001, or estimated)
# H_VECTOR_OD = np.array([0.650, 0.704, 0.286])
# E_VECTOR_OD = np.array([0.072, 0.990, 0.105])

# H, E stain OD vectors (calculated from matlab on this image)
H_VECTOR_OD = np.array(config.TRAINING_H_VECTOR_OD)
E_VECTOR_OD = np.array(config.TRAINING_E_VECTOR_OD)

class HEIFPairedDataset(Dataset):
    def __init__(self, csv_file, macenko = False, augment=True, transform=None, target_transform=None):
        self.data = pd.read_csv(csv_file)
        assert 'HE_path' in self.data.columns and 'IF_path' in self.data.columns, "CSV must have 'HE_path' and 'IF_path' columns"
        self.augment = augment
        self.macenko = macenko
        self.transform = transform # not implemented yet
        # Color jitter and normalization for H&E only
        self.he_color_transform = T.Compose([
            T.ToTensor(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.he_basic_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.target_transform = target_transform if target_transform is not None else T.ToTensor()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        he_path = self.data.iloc[idx]['HE_path']
        if_path = self.data.iloc[idx]['IF_path']

        # Load H&E image (RGB PNG)
        if os.path.splitext(he_path)[-1] == '.png':
            he_img = Image.open(he_path).convert('RGB')
        elif os.path.splitext(he_path)[-1] == '.tif':
            he_img = tifffile.imread(he_path)
        else:
            raise ValueError(f"Unsupported file type: {os.path.splitext(he_path)[1]}")
        he_img = Image.open(he_path).convert('RGB')
        if self.macenko:
            he_img = get_mackeno_normHE(he_img, H_VECTOR_OD, E_VECTOR_OD, H_VECTOR_OD, E_VECTOR_OD)
        # Load IF image (4-channel npy), select channels 1,2,3
        if os.path.splitext(if_path)[-1] == '.npy':
            if_img = np.load(if_path)  # shape: (H, W, 4) or (4, H, W)
        elif os.path.splitext(if_path)[-1] == '.mat':
            if_img = loadmat(if_path)['data']
        else:
            raise ValueError(f"Unsupported file type: {os.path.splitext(if_path)[1]}")
        # If the first two dimensions are not the same size, change to H W C
        if if_img.shape[0] != if_img.shape[1]:
            # If shape is (C, H, W), transpose to (H, W, C)
            if if_img.shape[0] <= 4 and if_img.ndim == 3:
                if_img = np.transpose(if_img, (1, 2, 0))
        # if if_img.shape[0] > 3:
        #     if_img = np.transpose(if_img, (1, 2, 0))  # (H, W, 4)
        
        # Select specific channels if CHANNELS_TO_PREDICT is not empty
        if len(config.CHANNELS_TO_PREDICT) > 0:
            if_img = if_img[..., config.CHANNELS_TO_PREDICT]  # Select specified channels
        #elif config.N_CHANNELS == 3:
        #    if_img = if_img[..., 1:4]  # (H, W, 3), ASSUMES FIRST CHANNEL IS DAPI

        if_img = np.clip(if_img, 0, 255)  # ensure in [0, 255]
        # Synchronized augmentations
        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                he_img = he_img.transpose(Image.FLIP_LEFT_RIGHT)
                if_img = np.fliplr(if_img)
            # Random vertical flip
            if random.random() > 0.5:
                he_img = he_img.transpose(Image.FLIP_TOP_BOTTOM)
                if_img = np.flipud(if_img)
            # Color jitter only for H&E
            he_img = self.he_color_transform(he_img)
        else:
            he_img = self.he_basic_transform(he_img)
        # Convert IF back to tensor in [0, 1]
        if_img = if_img.astype(np.float32) / 255.0
        # Scale targets to [-1, 1] for generator output. Generator final layer uses tanh activation. This is standard
        # practice for GANs as network learns better when ranges are centered around 0, also gt/pred img ranges need to be 
        # same in order to properly compute loss
        if_img = if_img * 2 - 1
        if_img = self.target_transform(if_img)
        return he_img, if_img