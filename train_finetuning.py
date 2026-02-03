"""
Fine-tuning Script
Fine-tune the distilled U-Net model on real COCO annotations
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from pathlib import Path
import json

from multi_channel_unet import MultiChannelUNet, MultiChannelAttentionUNet
from distillation_dataset import DistillationDataset, get_distillation_transforms
from train_distillation import MultiInstanceLoss, compute_metrics, save_checkpoint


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

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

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
            writer.add_scalar('finetune_train/loss', loss.item(), global_step)
            writer.add_scalar('finetune_train/iou', metrics['mean_iou'], global_step)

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
        writer.add_scalar('finetune_val/loss', avg_loss, epoch)
        writer.add_scalar('finetune_val/iou', avg_metrics['mean_iou'], epoch)
        writer.add_scalar('finetune_val/accuracy', avg_metrics['accuracy'], epoch)

    return avg_loss, avg_metrics


def main():
    parser = argparse.ArgumentParser(description='Fine-tuning on COCO annotations')
    parser.add_argument('--data-root', type=str,
                       default='D:/PloXt/ploXt_Unet/FineTuningData_Combined',
                       help='Root directory with COCO annotations')
    parser.add_argument('--checkpoint-dir', type=str,
                       default='D:/PloXt/ploXt_Unet/checkpoints/finetuned',
                       help='Directory to save checkpoints')
    parser.add_argument('--pretrained', type=str,
                       default='D:/PloXt/ploXt_Unet/checkpoints/finetuned/best_model.pth',
                       help='Path to pre-trained distilled model')
    parser.add_argument('--model', type=str, default='unet',
                       choices=['unet', 'attention_unet'],
                       help='Model architecture')
    parser.add_argument('--batch-size', type=int, default=4,
                       help='Batch size')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-5,
                       help='Learning rate (lower for fine-tuning)')
    parser.add_argument('--image-size', type=int, default=512,
                       help='Image size')
    parser.add_argument('--num-instances', type=int, default=10,
                       help='Number of output channels')
    parser.add_argument('--base-channels', type=int, default=64,
                       help='Base number of channels in U-Net')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda or cpu)')
    parser.add_argument('--num-workers', type=int, default=0,
                       help='Number of data loading workers')
    parser.add_argument('--freeze-encoder', action='store_true',
                       help='Freeze encoder during fine-tuning')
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

    # Load fine-tuning data (COCO annotations only)
    train_dataset = DistillationDataset(
        data_root=args.data_root,
        dataset_names=['train'],  # Just use the split directories directly
        splits=[''],
        transform=train_transform,
        image_size=args.image_size
    )

    val_dataset = DistillationDataset(
        data_root=args.data_root,
        dataset_names=['valid'],
        splits=[''],
        transform=val_transform,
        image_size=args.image_size
    )

    # If the above doesn't work, try alternative structure
    if len(train_dataset) == 0:
        print("Trying alternative dataset structure...")
        train_dataset = DistillationDataset(
            data_root=Path(args.data_root).parent,
            dataset_names=['FineTuningData'],
            splits=['train'],
            transform=train_transform,
            image_size=args.image_size
        )

        val_dataset = DistillationDataset(
            data_root=Path(args.data_root).parent,
            dataset_names=['FineTuningData'],
            splits=['valid'],
            transform=val_transform,
            image_size=args.image_size
        )

    print(f"Train dataset: {len(train_dataset)} samples")
    print(f"Val dataset: {len(val_dataset)} samples")

    if len(train_dataset) == 0:
        print("ERROR: No training data found!")
        print(f"Please check the data directory: {args.data_root}")
        return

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

    # Load pre-trained weights
    if args.pretrained and Path(args.pretrained).exists():
        print(f"Loading pre-trained weights from {args.pretrained}...")
        checkpoint = torch.load(args.pretrained, map_location='cpu')

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded pre-trained model from epoch {checkpoint.get('epoch', 'unknown')}")
            print(f"Pre-trained best IoU: {checkpoint.get('best_iou', 'unknown')}")
        else:
            model.load_state_dict(checkpoint)
            print("Loaded pre-trained model weights")
    else:
        print(f"Warning: Pre-trained model not found at {args.pretrained}")
        print("Training from scratch...")

    model = model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # Optionally freeze encoder
    if args.freeze_encoder:
        print("Freezing encoder weights...")
        for name, param in model.named_parameters():
            if 'inc' in name or 'down' in name:
                param.requires_grad = False
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable parameters: {trainable_params / 1e6:.2f}M")

    # Create loss and optimizer
    criterion = MultiInstanceLoss(bce_weight=0.5, dice_weight=0.5)

    # Only optimize parameters that require gradients
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr
    )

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
    print(f"\nStarting fine-tuning for {args.epochs} epochs...")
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
    print(f"\nFine-tuning complete! Best IoU: {best_iou:.4f}")

    # Save final model in a format compatible with inference
    final_model_path = Path(args.checkpoint_dir) / 'ploxt_unet_final.pth'
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'in_channels': 3,
            'num_instances': args.num_instances,
            'base_channels': args.base_channels,
            'model_type': args.model
        }
    }, final_model_path)
    print(f"Final model saved to: {final_model_path}")


if __name__ == "__main__":
    main()
