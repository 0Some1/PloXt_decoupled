# C:/Users/mghalaya/ploXt_Unet/dataset.py
import os
from pathlib import Path
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2


class LineChartDataset(Dataset):
    """
    PyTorch Dataset for loading line chart images and their corresponding masks.
    """

    def __init__(self, image_dir: str, mask_dir: str, transform=None):
        """
        Args:
            image_dir (str): Directory with all the images.
            mask_dir (str): Directory with all the masks.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform

        # Get a sorted list of image files to ensure alignment with masks
        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = self.image_dir / img_name

        # Construct mask name from image name
        mask_name = f"{Path(img_name).stem}_mask.png"
        mask_path = self.mask_dir / mask_name

        # Load image and mask
        # Use cv2.IMREAD_COLOR for image and cv2.IMREAD_GRAYSCALE for mask
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert to RGB

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Mask not found for image: {img_name} at path {mask_path}")

        # Normalize mask to be binary (0 or 255) and add a channel dimension
        mask[mask > 0] = 255.0
        mask = np.expand_dims(mask, axis=-1)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

            # Normalize mask to be in [0, 1] and ensure correct shape (C, H, W)
            mask = mask / 255.0
            mask = mask.permute(2, 0, 1)

        return image, mask


# Example of how to define transformations
def get_transforms(img_height, img_width):
    train_transform = A.Compose(
        [
            A.Resize(height=img_height, width=img_width),
            A.Rotate(limit=35, p=0.5),
            A.HorizontalFlip(p=0.5),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )

    val_transform = A.Compose(
        [
            A.Resize(height=img_height, width=img_width),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )
    return train_transform, val_transform




class InstanceLineChartDataset(Dataset):
    """
    PyTorch Dataset for loading line chart images and their multi-channel instance masks.
    """
    def __init__(self, image_dir: str, mask_dir: str, transform=None, is_input_mask=False):
        """
        Args:
            image_dir (str): Directory with all the input images.
            mask_dir (str): Directory with all the ground truth masks.
            transform (callable, optional): Optional transform to be applied.
            is_input_mask (bool): If True, loads the input image as grayscale.
        """
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform
        self.is_input_mask = is_input_mask
        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = self.image_dir / img_name

        # Construct mask name from image name, but with .npy extension
        # The input image name might be '..._mask.png', so we handle that
        stem = Path(img_name).stem
        if stem.endswith('_mask'):
            stem = stem[:-5]
        mask_name = f"{stem}_mask.npy"
        mask_path = self.mask_dir / mask_name

        # Load image
        if self.is_input_mask:
            # Load the input as a single-channel grayscale image
            image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            # Add a channel dimension for albumentations
            image = np.expand_dims(image, axis=-1)
        else:
            # Load as a 3-channel RGB image
            image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load the multi-channel .npy mask
        mask = np.load(mask_path)
        if mask is None:
            raise FileNotFoundError(f"Mask not found for image: {img_name} at path {mask_path}")

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

            # Normalize mask to be in [0, 1]
            # ToTensorV2 already converts (H, W, C) to (C, H, W)
            mask = mask / 255.0
            # --- FIX APPLIED HERE ---
            # ToTensorV2 converts to a tensor, but we must ensure the channel is first.
            # The shape from ToTensorV2 might be (H, W, C), so we permute it to (C, H, W).
            if mask.ndim == 3:
                mask = mask.permute(2, 0, 1)

            # Ensure image has the correct shape (C, H, W)
            if image.ndim == 2:
                image = image.unsqueeze(0)

        return image, mask


class FourChannelGTDataset(Dataset):
    """
    PyTorch Dataset for the separator model, using ground truth data for input.
    Loads:
    1. The original RGB image.
    2. The ground-truth binary mask.
    Concatenates them into a 4-channel input tensor.
    The target is the multi-channel ground-truth instance mask.
    """
    def __init__(self, original_img_dir: str, binary_gt_mask_dir: str, instance_mask_dir: str, transform=None):
        self.original_img_dir = Path(original_img_dir)
        self.binary_gt_mask_dir = Path(binary_gt_mask_dir)
        self.instance_mask_dir = Path(instance_mask_dir)
        self.transform = transform
        self.images = sorted([f for f in os.listdir(original_img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        # 1. Load Original RGB Image
        original_img_path = self.original_img_dir / img_name
        original_image = cv2.cvtColor(cv2.imread(str(original_img_path)), cv2.COLOR_BGR2RGB)

        # 2. Load Ground-Truth Binary Mask (for the 4th input channel)
        binary_mask_name = f"{Path(img_name).stem}_mask.png"
        binary_mask_path = self.binary_gt_mask_dir / binary_mask_name
        binary_mask = cv2.imread(str(binary_mask_path), cv2.IMREAD_GRAYSCALE)
        binary_mask = np.expand_dims(binary_mask, axis=-1) # Add channel dim

        # 3. Load Ground-Truth Instance Mask (the target for the model to predict)
        instance_mask_name = f"{Path(img_name).stem}_mask.npy"
        instance_mask_path = self.instance_mask_dir / instance_mask_name
        instance_mask = np.load(instance_mask_path)

        # Combine RGB image and Binary Mask into a 4-channel input
        four_channel_input = np.dstack((original_image, binary_mask))

        if self.transform:
            augmented = self.transform(image=four_channel_input, mask=instance_mask)
            four_channel_input = augmented['image']
            instance_mask = augmented['mask']

            # Normalize instance_mask and permute to (C, H, W)
            instance_mask = instance_mask / 255.0
            if instance_mask.ndim == 3:
                instance_mask = instance_mask.permute(2, 0, 1)

        return four_channel_input, instance_mask