"""
Dataset loaders for knowledge distillation training
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2


class DistillationDataset(Dataset):
    """
    Dataset for loading pseudo-labels generated from iter_3000.pth
    """

    def __init__(self, data_root, dataset_names=None, splits=None, transform=None, image_size=512):
        """
        Args:
            data_root: Root directory containing generated pseudo-labels
            dataset_names: List of dataset names to include (e.g., ['COCO', 'GraphPlotDigitizer'])
                          If None, includes all datasets
            splits: List of splits to include (e.g., ['train', 'valid'])
            transform: Albumentations transform
            image_size: Target image size (default: 512)
        """
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.transform = transform

        if dataset_names is None:
            dataset_names = ['COCO', 'GraphPlotDigitizer', 'ICPR2022']

        if splits is None:
            splits = ['train']

        # Collect all image-mask pairs
        self.samples = []

        for dataset_name in dataset_names:
            for split in splits:
                images_dir = self.data_root / dataset_name / split / 'images'
                masks_dir = self.data_root / dataset_name / split / 'masks'

                if not images_dir.exists() or not masks_dir.exists():
                    print(f"Warning: {dataset_name}/{split} not found, skipping...")
                    continue

                # Find all mask files
                mask_files = list(masks_dir.glob('*.npy'))

                for mask_path in mask_files:
                    # Find corresponding image
                    image_name = mask_path.stem
                    image_path = None

                    for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']:
                        candidate = images_dir / f"{image_name}{ext}"
                        if candidate.exists():
                            image_path = candidate
                            break

                    if image_path is None:
                        print(f"Warning: No image found for mask {mask_path}")
                        continue

                    self.samples.append({
                        'image_path': str(image_path),
                        'mask_path': str(mask_path),
                        'dataset': dataset_name,
                        'split': split
                    })

        print(f"Loaded {len(self.samples)} samples from {len(dataset_names)} datasets")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load image
        image = cv2.imread(sample['image_path'])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load multi-channel mask
        mask = np.load(sample['mask_path'])  # Shape: (H, W, num_instances)

        # Resize to target size
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        mask_resized = np.zeros((self.image_size, self.image_size, mask.shape[2]), dtype=np.float32)
        for i in range(mask.shape[2]):
            mask_resized[:, :, i] = cv2.resize(mask[:, :, i], (self.image_size, self.image_size),
                                               interpolation=cv2.INTER_NEAREST)

        # Apply transforms
        if self.transform:
            # Albumentations expects mask shape (H, W, C) but transforms all channels
            transformed = self.transform(image=image, mask=mask_resized)
            image = transformed['image']
            mask_resized = transformed['mask']

        # Convert to tensors
        if not torch.is_tensor(image):
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        if not torch.is_tensor(mask_resized):
            mask_resized = torch.from_numpy(mask_resized.transpose(2, 0, 1)).float()

        return {
            'image': image,
            'mask': mask_resized,  # Shape: (num_instances, H, W)
            'image_path': sample['image_path']
        }


def get_distillation_transforms(image_size=512, augment=True):
    """
    Get transforms for distillation training

    Args:
        image_size: Target image size
        augment: Whether to apply data augmentation

    Returns:
        train_transform, val_transform
    """

    if augment:
        train_transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.3),
            # Normalize to [0, 1] is done in __getitem__
        ])
    else:
        train_transform = None

    val_transform = None  # No augmentation for validation

    return train_transform, val_transform


class MultiDatasetSampler:
    """
    Sampler that ensures balanced sampling across multiple datasets
    """

    def __init__(self, dataset):
        self.dataset = dataset

        # Group samples by dataset
        self.dataset_indices = {}
        for idx, sample in enumerate(dataset.samples):
            dataset_name = sample['dataset']
            if dataset_name not in self.dataset_indices:
                self.dataset_indices[dataset_name] = []
            self.dataset_indices[dataset_name].append(idx)

        print(f"Dataset distribution:")
        for dataset_name, indices in self.dataset_indices.items():
            print(f"  {dataset_name}: {len(indices)} samples")

    def __iter__(self):
        # Shuffle indices within each dataset
        shuffled_indices = {}
        for dataset_name, indices in self.dataset_indices.items():
            shuffled = np.random.permutation(indices).tolist()
            shuffled_indices[dataset_name] = shuffled

        # Interleave samples from different datasets
        all_indices = []
        max_len = max(len(indices) for indices in shuffled_indices.values())

        for i in range(max_len):
            for dataset_name in shuffled_indices:
                if i < len(shuffled_indices[dataset_name]):
                    all_indices.append(shuffled_indices[dataset_name][i])

        return iter(all_indices)

    def __len__(self):
        return len(self.dataset)


if __name__ == "__main__":
    # Test the dataset
    data_root = "D:/PloXt/ploXt_Unet/DistillationData"

    print("Testing DistillationDataset...")
    train_transform, val_transform = get_distillation_transforms(image_size=512, augment=True)

    dataset = DistillationDataset(
        data_root=data_root,
        dataset_names=['COCO', 'GraphPlotDigitizer', 'ICPR2022'],
        splits=['train'],
        transform=train_transform,
        image_size=512
    )

    print(f"Dataset length: {len(dataset)}")

    if len(dataset) > 0:
        # Test loading a sample
        sample = dataset[0]
        print(f"Image shape: {sample['image'].shape}")
        print(f"Mask shape: {sample['mask'].shape}")
        print(f"Image range: [{sample['image'].min():.3f}, {sample['image'].max():.3f}]")
        print(f"Mask range: [{sample['mask'].min():.3f}, {sample['mask'].max():.3f}]")
        print(f"Non-zero channels: {(sample['mask'].sum(dim=(1,2)) > 0).sum()}")

        # Test sampler
        sampler = MultiDatasetSampler(dataset)
        print(f"Sampler length: {len(sampler)}")
