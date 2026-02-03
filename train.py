# C:/Users/mghalaya/ploXt_Unet/train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import os
from pathlib import Path
from dotenv import load_dotenv

from model import UNet
from dataset import LineChartDataset, get_transforms


# --- Add Loss Functions Here (if you have them in this file) ---
class DiceBCELoss(nn.Module):
    # Dice Loss + Binary Cross Entropy Loss
    def __init__(self, weight=None, size_average=True):
        super(DiceBCELoss, self).__init__()

    def forward(self, inputs, targets, smooth=1):
        # comment out if your model contains a sigmoid or equivalent activation layer
        inputs = torch.sigmoid(inputs)

        # flatten label and prediction tensors
        inputs = inputs.view(-1)
        targets = targets.view(-1)

        intersection = (inputs * targets).sum()
        dice_loss = 1 - (2. * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)
        BCE = nn.BCELoss()(inputs, targets)
        Dice_BCE = BCE + dice_loss

        return Dice_BCE


def train_one_epoch(loader, model, optimizer, loss_fn, device, grad_clip):
    """Trains the model for one epoch."""
    loop = tqdm(loader, desc="Training")
    model.train()

    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(device=device)
        targets = targets.to(device=device, dtype=torch.float32)

        # Forward pass in full float32 precision
        predictions = model(data)
        loss = loss_fn(predictions, targets)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        # Gradient clipping can still be useful in float32
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        # Update tqdm loop
        loop.set_postfix(loss=loss.item())


def check_accuracy(loader, model, device="cuda"):
    """Checks model accuracy on the validation set."""
    num_correct = 0
    num_pixels = 0
    dice_score = 0
    model.eval()

    with torch.no_grad():
        for x, y in tqdm(loader, desc="Validating"):
            x = x.to(device)
            y = y.to(device)

            preds = torch.sigmoid(model(x))
            preds = (preds > 0.5).float()

            num_correct += (preds == y).sum()
            num_pixels += torch.numel(preds)
            dice_score += (2 * (preds * y).sum()) / ((preds + y).sum() + 1e-8)

    accuracy = num_correct / num_pixels * 100
    avg_dice_score = dice_score / len(loader)
    print(f"Validation Accuracy: {accuracy:.2f}%")
    print(f"Dice Score: {avg_dice_score:.4f}")

    model.train()
    return avg_dice_score


def main():
    # --- Load Configuration ---
    load_dotenv()

    # Load hyperparameters from .env file with defaults
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    LEARNING_RATE = float(os.getenv("LEARNING_RATE", 1e-4))
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", 8))
    NUM_EPOCHS = int(os.getenv("NUM_EPOCHS", 50))
    IMG_HEIGHT = int(os.getenv("IMG_HEIGHT", 256))
    IMG_WIDTH = int(os.getenv("IMG_WIDTH", 256))
    PIN_MEMORY = os.getenv("PIN_MEMORY", "True").lower() == "true"
    NUM_WORKERS = int(os.getenv("NUM_WORKERS", 2))
    GRAD_CLIP = float(os.getenv("GRAD_CLIP", 1.0))
    PROCESSED_DATA_DIR = os.getenv("PROCESSED_DATA_DIR", "./Data/processed_lines")
    CHECKPOINT_DIR = Path(os.getenv("CHECKPOINT_DIR", "./checkpoints"))
    BEST_MODEL_SAVE_PATH = CHECKPOINT_DIR / os.getenv("BEST_MODEL_SAVE_PATH", "best_model.pth")
    RESUME_FROM_CHECKPOINT = os.getenv("RESUME_FROM_CHECKPOINT", None)

    # Create checkpoint directory if it doesn't exist
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {DEVICE}")

    # --- Setup Data ---
    train_transform, val_transform = get_transforms(IMG_HEIGHT, IMG_WIDTH)

    # Use the entire training set for training
    train_ds = LineChartDataset(
        image_dir=f"{PROCESSED_DATA_DIR}/train/images",
        mask_dir=f"{PROCESSED_DATA_DIR}/train/masks",
        transform=train_transform
    )

    # Use the pre-processed test set for validation
    val_ds = LineChartDataset(
        image_dir=f"{PROCESSED_DATA_DIR}/test/images",
        mask_dir=f"{PROCESSED_DATA_DIR}/test/masks",
        transform=val_transform
    )

    print(f"Found {len(train_ds)} images for training.")
    print(f"Found {len(val_ds)} images for validation.")

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=PIN_MEMORY,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=PIN_MEMORY,
        num_workers=NUM_WORKERS
    )

    # --- Setup Model, Loss, Optimizer ---
    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    loss_fn = DiceBCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Resume from Checkpoint (if specified) ---
    start_epoch = 0
    best_dice_score = -1.0
    if RESUME_FROM_CHECKPOINT and RESUME_FROM_CHECKPOINT.strip():
        if os.path.isfile(RESUME_FROM_CHECKPOINT):
            print(f"==> Resuming from checkpoint '{RESUME_FROM_CHECKPOINT}'")
            checkpoint = torch.load(RESUME_FROM_CHECKPOINT, map_location=DEVICE)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)

            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch'] + 1
            else:
                start_epoch = 0 # Start from beginning if epoch not found
            if 'best_dice_score' in checkpoint:
                best_dice_score = checkpoint['best_dice_score']
            else:
                best_dice_score = -1.0 # Reset best score if not found
            print(f"==> Resumed from epoch {start_epoch}. Best dice score was {best_dice_score:.4f}") # Always print this line
        else:
            print(f"==> No checkpoint found at '{RESUME_FROM_CHECKPOINT}'")

    # --- Training Loop ---
    for epoch in range(start_epoch, NUM_EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{NUM_EPOCHS} ---")
        train_one_epoch(train_loader, model, optimizer, loss_fn, DEVICE, GRAD_CLIP)

        # Check accuracy and save the best model
        current_dice = check_accuracy(val_loader, model, device=DEVICE)

        # Save the best model based on Dice score
        if current_dice > best_dice_score:
            best_dice_score = current_dice
            torch.save(model.state_dict(), BEST_MODEL_SAVE_PATH)
            print(f"New best model saved to {BEST_MODEL_SAVE_PATH} (Dice Score: {best_dice_score:.4f})")

        # Save a checkpoint for the current epoch
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_dice_score': best_dice_score,
        }
        epoch_save_path = CHECKPOINT_DIR / f"checkpoint_epoch.pth"
        torch.save(checkpoint, epoch_save_path)
        print(f"Checkpoint saved for epoch {epoch} to {epoch_save_path}")

    print("\n Training complete!")


if __name__ == "__main__":
    main()