"""
Knowledge Distillation Training Script
Train U-Net to mimic iter_3000.pth predictions
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from pathlib import Path
import json

from multi_channel_unet import MultiChannelUNet, MultiChannelAttentionUNet
from distillation_dataset import DistillationDataset, get_distillation_transforms, MultiDatasetSampler


class MultiInstanceLoss(nn.Module):
    """
    Loss function for multi-instance segmentation
    Combines Binary Cross Entropy and Dice loss per channel
    """

    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def dice_loss(self, pred, target, smooth=1.0):
        """
        Dice loss for multi-channel masks

        Args:
            pred: Predicted logits (B, C, H, W)
            target: Target masks (B, C, H, W)
            smooth: Smoothing factor
        """
        pred_sigmoid = torch.sigmoid(pred)

        # Flatten spatial dimensions
        pred_flat = pred_sigmoid.view(pred_sigmoid.size(0), pred_sigmoid.size(1), -1)
        target_flat = target.view(target.size(0), target.size(1), -1)

        # Compute dice per channel
        intersection = (pred_flat * target_flat).sum(dim=2)
        union = pred_flat.sum(dim=2) + target_flat.sum(dim=2)

        dice = (2.0 * intersection + smooth) / (union + smooth)

        # Average over channels and batch
        return 1.0 - dice.mean()

    def forward(self, pred, target):
        """
        Args:
            pred: Predicted logits (B, num_instances, H, W)
            target: Target masks (B, num_instances, H, W)
        """
        # BCE loss
        bce_loss = self.bce(pred, target)

        # Weight BCE by target presence (higher weight for channels with lines)
        target_presence = (target.sum(dim=(2, 3)) > 0).float()  # (B, C)
        bce_loss = bce_loss.mean(dim=(2, 3))  # (B, C)
        weighted_bce = (bce_loss * (target_presence + 0.1)).mean()  # Add small weight for empty channels

        # Dice loss
        dice = self.dice_loss(pred, target)

        # Combined loss
        total_loss = self.bce_weight * weighted_bce + self.dice_weight * dice

        return total_loss, {'bce': weighted_bce.item(), 'dice': dice.item()}


def compute_metrics(pred, target, threshold=0.5):
    """
    Compute evaluation metrics

    Args:
        pred: Predicted logits (B, C, H, W)
        target: Target masks (B, C, H, W)
        threshold: Threshold for binary prediction
    """
    pred_sigmoid = torch.sigmoid(pred)
    pred_binary = (pred_sigmoid > threshold).float()

    # Find active channels (channels with at least one positive pixel in target)
    active_channels = (target.sum(dim=(2, 3)) > 0)  # (B, C)

    # Pixel accuracy (only for active channels)
    if active_channels.sum() > 0:
        correct = (pred_binary == target).float()
        accuracy = correct[active_channels.unsqueeze(-1).unsqueeze(-1).expand_as(correct)].mean()
    else:
        accuracy = torch.tensor(0.0)

    # IoU per instance (only for active channels)
    intersection = (pred_binary * target).sum(dim=(2, 3))  # (B, C)
    union = ((pred_binary + target) > 0).float().sum(dim=(2, 3))  # (B, C)

    iou = torch.zeros_like(intersection)
    mask = union > 0
    iou[mask] = intersection[mask] / union[mask]

    # Average IoU over active channels
    if active_channels.sum() > 0:
        mean_iou = iou[active_channels].mean()
    else:
        mean_iou = torch.tensor(0.0)

    return {
        'accuracy': accuracy.item(),
        'mean_iou': mean_iou.item(),
        'num_active_channels': active_channels.sum().item()
    }


def train_epoch(model, dataloader, criterion, optimizer, device, epoch, writer=None):
    """Train for one epoch"""
    model.train()

    running_loss = 0.0
    running_metrics = {'bce': 0.0, 'dice': 0.0, 'accuracy': 0.0, 'mean_iou': 0.0}

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")

    for batch_idx, batch in enumerate(pbar):
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)

        # Compute loss
        loss, loss_dict = criterion(outputs, masks)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Compute metrics
        with torch.no_grad():
            metrics = compute_metrics(outputs, masks)

        # Update running metrics
        running_loss += loss.item()
        running_metrics['bce'] += loss_dict['bce']
        running_metrics['dice'] += loss_dict['dice']
        running_metrics['accuracy'] += metrics['accuracy']
        running_metrics['mean_iou'] += metrics['mean_iou']

        # Update progress bar
        pbar.set_postfix({
            'loss': loss.item(),
            'iou': metrics['mean_iou']
        })

        # Log to tensorboard
        if writer is not None:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar('train/loss', loss.item(), global_step)
            writer.add_scalar('train/iou', metrics['mean_iou'], global_step)

    # Average metrics
    num_batches = len(dataloader)
    avg_loss = running_loss / num_batches
    avg_metrics = {k: v / num_batches for k, v in running_metrics.items()}

    return avg_loss, avg_metrics


def validate(model, dataloader, criterion, device, epoch, writer=None):
    """Validate the model"""
    model.eval()

    running_loss = 0.0
    running_metrics = {'bce': 0.0, 'dice': 0.0, 'accuracy': 0.0, 'mean_iou': 0.0}

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Valid]")

    with torch.no_grad():
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)

            # Forward pass
            outputs = model(images)

            # Compute loss
            loss, loss_dict = criterion(outputs, masks)

            # Compute metrics
            metrics = compute_metrics(outputs, masks)

            # Update running metrics
            running_loss += loss.item()
            running_metrics['bce'] += loss_dict['bce']
            running_metrics['dice'] += loss_dict['dice']
            running_metrics['accuracy'] += metrics['accuracy']
            running_metrics['mean_iou'] += metrics['mean_iou']

            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'iou': metrics['mean_iou']
            })

    # Average metrics
    num_batches = len(dataloader)
    avg_loss = running_loss / num_batches
    avg_metrics = {k: v / num_batches for k, v in running_metrics.items()}

    # Log to tensorboard
    if writer is not None:
        writer.add_scalar('val/loss', avg_loss, epoch)
        writer.add_scalar('val/iou', avg_metrics['mean_iou'], epoch)
        writer.add_scalar('val/accuracy', avg_metrics['accuracy'], epoch)

    return avg_loss, avg_metrics


def save_checkpoint(model, optimizer, epoch, best_iou, checkpoint_dir, filename='checkpoint.pth'):
    """Save model checkpoint"""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_iou': best_iou
    }

    torch.save(checkpoint, checkpoint_dir / filename)


def main():
    parser = argparse.ArgumentParser(description='Knowledge Distillation Training')
    parser.add_argument('--data-root', type=str,
                       default='D:/PloXt/ploXt_Unet/DistillationData',
                       help='Root directory with pseudo-labels')
    parser.add_argument('--checkpoint-dir', type=str,
                       default='D:/PloXt/ploXt_Unet/checkpoints/distillation',
                       help='Directory to save checkpoints')
    parser.add_argument('--model', type=str, default='unet',
                       choices=['unet', 'attention_unet'],
                       help='Model architecture')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--image-size', type=int, default=512,
                       help='Image size')
    parser.add_argument('--num-instances', type=int, default=10,
                       help='Number of output channels')
    parser.add_argument('--base-channels', type=int, default=64,
                       help='Base number of channels in U-Net')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda or cpu)')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')

    args = parser.parse_args()

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create datasets
    print("Creating datasets...")
    train_transform, val_transform = get_distillation_transforms(
        image_size=args.image_size,
        augment=True
    )

    train_dataset = DistillationDataset(
        data_root=args.data_root,
        dataset_names=['COCO', 'GraphPlotDigitizer', 'ICPR2022'],
        splits=['train'],
        transform=train_transform,
        image_size=args.image_size
    )

    val_dataset = DistillationDataset(
        data_root=args.data_root,
        dataset_names=['COCO', 'GraphPlotDigitizer', 'ICPR2022'],
        splits=['valid'],
        transform=val_transform,
        image_size=args.image_size
    )

    print(f"Train dataset: {len(train_dataset)} samples")
    print(f"Val dataset: {len(val_dataset)} samples")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # Create model
    print(f"Creating {args.model} model...")
    if args.model == 'unet':
        model = MultiChannelUNet(
            in_channels=3,
            num_instances=args.num_instances,
            base_channels=args.base_channels
        )
    else:
        model = MultiChannelAttentionUNet(
            in_channels=3,
            num_instances=args.num_instances,
            base_channels=args.base_channels
        )

    model = model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # Create loss and optimizer
    criterion = MultiInstanceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=True
    )

    # Resume from checkpoint
    start_epoch = 0
    best_iou = 0.0

    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_iou = checkpoint['best_iou']
        print(f"Resumed from epoch {start_epoch}, best IoU: {best_iou:.4f}")

    # Create tensorboard writer
    log_dir = Path(args.checkpoint_dir) / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir)

    # Save config
    config_file = Path(args.checkpoint_dir) / 'config.json'
    config_file.parent.mkdir(parents=True, exist_ok=True)
    with open(config_file, 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"Checkpoint directory: {args.checkpoint_dir}")

    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"{'='*60}")

        # Train
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, writer
        )

        print(f"Train Loss: {train_loss:.4f}, IoU: {train_metrics['mean_iou']:.4f}, "
              f"Accuracy: {train_metrics['accuracy']:.4f}")

        # Validate
        if len(val_dataset) > 0:
            val_loss, val_metrics = validate(
                model, val_loader, criterion, device, epoch, writer
            )

            print(f"Val Loss: {val_loss:.4f}, IoU: {val_metrics['mean_iou']:.4f}, "
                  f"Accuracy: {val_metrics['accuracy']:.4f}")

            # Update learning rate
            scheduler.step(val_metrics['mean_iou'])

            # Save best model
            if val_metrics['mean_iou'] > best_iou:
                best_iou = val_metrics['mean_iou']
                save_checkpoint(
                    model, optimizer, epoch, best_iou,
                    args.checkpoint_dir, 'best_model.pth'
                )
                print(f"Saved best model with IoU: {best_iou:.4f}")

        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            save_checkpoint(
                model, optimizer, epoch, best_iou,
                args.checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth'
            )

        # Save latest checkpoint
        save_checkpoint(
            model, optimizer, epoch, best_iou,
            args.checkpoint_dir, 'latest_checkpoint.pth'
        )

    writer.close()
    print(f"\nTraining complete! Best IoU: {best_iou:.4f}")


if __name__ == "__main__":
    main()
