import torch
import torch.nn as nn
import torch.optim as optim
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
from pathlib import Path
from dotenv import load_dotenv

from model import UNet, AttentionUNet
# Import the new 4-channel dataset that uses ground-truth masks
from dataset import FourChannelGTDataset, get_transforms


# ==============================================================================
# --- Hungarian Matching Loss for Instance Segmentation ---
# ==============================================================================
class HungarianInstanceLoss(nn.Module):
    """
    A loss function that uses the Hungarian algorithm to find the optimal
    one-to-one mapping between predicted instance channels and ground-truth
    instance channels, forcing the model to learn separation.
    """

    def __init__(self, no_object_weight=0.1, diversity_weight=0.1):
        """
        Args:
            no_object_weight (float): Weight for the loss on predicted channels
                                      that should be empty (false positives).
            diversity_weight (float): Weight for the penalty on overlapping channels.
        """
        super().__init__()
        self.no_object_weight = no_object_weight
        self.diversity_weight = diversity_weight
        self.bce_with_logits = nn.BCEWithLogitsLoss()
        print(
            f"Initialized HungarianInstanceLoss with no_object_weight={no_object_weight} and diversity_weight={diversity_weight}")

    def forward(self, inputs, targets, smooth=1e-6):
        # inputs shape: [B, C_pred, H, W]
        # targets shape: [B, C_gt, H, W]

        inputs_prob = torch.sigmoid(inputs)
        batch_size = inputs.shape[0]
        total_loss = 0.0

        # Process each image in the batch independently
        for b in range(batch_size):
            pred_b = inputs_prob[b]  # [C_pred, H, W]
            target_b = targets[b]  # [C_gt, H, W]

            # Find which ground truth channels actually contain lines
            gt_indices_with_objects = torch.where(target_b.sum(dim=(1, 2)) > 0)[0]
            num_gt_objects = len(gt_indices_with_objects)

            if num_gt_objects == 0:
                # If no lines in GT, all predicted channels should be empty.
                # This is a loss on the raw logits.
                total_loss += self.no_object_weight * self.bce_with_logits(inputs[b], target_b)
                continue

            # --- Create the Cost Matrix (1 - Dice Score) ---
            # Cost matrix shape: [num_predicted_channels, num_gt_objects]
            num_pred_channels = pred_b.shape[0]
            cost_matrix = torch.zeros(num_pred_channels, num_gt_objects, device=inputs.device)

            for i in range(num_pred_channels):
                for j_idx, j in enumerate(gt_indices_with_objects):
                    pred_mask = pred_b[i]
                    gt_mask = target_b[j]

                    intersection = (pred_mask * gt_mask).sum()
                    union = pred_mask.sum() + gt_mask.sum()
                    dice_score = (2. * intersection + smooth) / (union + smooth)
                    cost_matrix[i, j_idx] = 1 - dice_score

            # --- Hungarian Matching to find optimal assignment ---
            cost_matrix_np = cost_matrix.detach().cpu().numpy()
            pred_indices, gt_obj_indices = linear_sum_assignment(cost_matrix_np)

            # --- 1. Calculate Loss for Matched Pairs ---
            # This is the primary loss, calculated using the costs of the best matches.
            matched_loss = cost_matrix[pred_indices, gt_obj_indices].mean()

            # --- 2. Calculate Loss for Unmatched Predictions (False Positives) ---
            # These are predicted channels that should have been empty.
            unmatched_pred_indices = list(set(range(num_pred_channels)) - set(pred_indices))
            if len(unmatched_pred_indices) > 0:
                # The target for these channels is an all-zero mask
                empty_target = torch.zeros_like(pred_b[0])
                # Use BCE loss on raw logits to push them to zero
                unmatched_preds_logits = inputs[b, unmatched_pred_indices]
                unmatched_loss = self.bce_with_logits(unmatched_preds_logits,
                                                      empty_target.expand_as(unmatched_preds_logits))
            else:
                unmatched_loss = 0.0

            total_loss += matched_loss + self.no_object_weight * unmatched_loss

        # --- 3. Add the Diversity Penalty (optional but still helpful) ---
        if self.diversity_weight > 0 and inputs_prob.shape[1] > 1:
            B, C, H, W = inputs_prob.shape
            probs_flat = inputs_prob.view(B, C, -1)
            sum_over_channels = torch.sum(probs_flat, dim=1)
            sum_sq = torch.sum(sum_over_channels ** 2, dim=1)
            sq_sum = torch.sum(probs_flat ** 2, dim=(1, 2))
            diversity_penalty = torch.mean((sum_sq - sq_sum)) / 2.0
            total_loss += self.diversity_weight * diversity_penalty

        return total_loss / batch_size


# ==============================================================================
# --- Loss Function for Multi-Channel Instance Segmentation ---
# ==============================================================================
class InstanceDiceBCELoss(nn.Module):
    """
    Combines BCEWithLogitsLoss and a Dice Loss for multi-channel instance segmentation.
    BCEWithLogitsLoss is numerically stable and handles the per-pixel classification task.
    Dice Loss helps with the imbalance between foreground and background pixels.
    """
    def __init__(self):
        super(InstanceDiceBCELoss, self).__init__()
        # Use BCEWithLogitsLoss as it's more stable than Sigmoid + BCELoss
        self.bce_with_logits = nn.BCEWithLogitsLoss()

    def forward(self, inputs, targets, smooth=1e-6):
        # --- Binary Cross-Entropy Loss ---
        # This part of the loss treats each pixel in each channel as an independent
        # binary classification problem (is this pixel part of line N or not?).
        bce_loss = self.bce_with_logits(inputs, targets)

        # --- Dice Loss ---
        # This part of the loss looks at the overlap between the predicted mask
        # and the ground truth mask for all lines combined.
        inputs_prob = torch.sigmoid(inputs)
        inputs_flat = inputs_prob.view(-1)
        targets_flat = targets.view(-1)
        intersection = (inputs_flat * targets_flat).sum()
        dice_score = (2. * intersection + smooth) / (inputs_flat.sum() + targets_flat.sum() + smooth)
        dice_loss = 1 - dice_score

        # Combine the two losses
        return bce_loss + dice_loss


# ==============================================================================
# --- Loss Function with Inter-Channel Separation Penalty ---
# ==============================================================================
class InstanceDiceBCELossDiverse(nn.Module):
    """
    Combines BCEWithLogitsLoss, a Dice Loss, and an inter-channel diversity penalty.
    BCEWithLogitsLoss handles the per-pixel classification task.
    Dice Loss helps with the imbalance between foreground and background pixels.
    The diversity penalty discourages different channels from predicting the same pixels.
    """
    def __init__(self, diversity_weight=0.5):
        """
        Args:
            diversity_weight (float): The weight for the inter-channel separation penalty.
        """
        super(InstanceDiceBCELossDiverse, self).__init__()
        self.bce_with_logits = nn.BCEWithLogitsLoss()
        self.diversity_weight = diversity_weight
        print(f"Initialized Loss with Diversity Weight: {self.diversity_weight}")

    def forward(self, inputs, targets, smooth=1e-6):
        # --- 1. Standard Dice + BCE Loss ---
        # This is the primary loss to match the ground truth.
        bce_loss = self.bce_with_logits(inputs, targets)

        inputs_prob = torch.sigmoid(inputs)
        inputs_flat = inputs_prob.view(-1)
        targets_flat = targets.view(-1)
        intersection = (inputs_flat * targets_flat).sum()
        dice_score = (2. * intersection + smooth) / (inputs_flat.sum() + targets_flat.sum() + smooth)
        dice_loss = 1 - dice_score

        main_loss = bce_loss + dice_loss

        # --- 2. Diversity Penalty (Inter-channel intersection) ---
        # This penalty is only active if the weight is > 0 and there are multiple channels.
        if self.diversity_weight == 0:
            return main_loss

        B, C, H, W = inputs_prob.shape
        if C <= 1:
            return main_loss # No penalty needed for single-channel output

        # We use an efficient, vectorized method to calculate the sum of all pairwise overlaps.
        # Flatten spatial dimensions
        probs_flat = inputs_prob.view(B, C, -1) # Shape: [B, C, H*W]

        # Sum probabilities across channels for each pixel
        sum_over_channels = torch.sum(probs_flat, dim=1) # Shape: [B, H*W]

        # Square of the sum, then sum over pixels
        sum_sq = torch.sum(sum_over_channels**2, dim=1) # Shape: [B]

        # Sum of squares of probabilities, then sum over pixels and channels
        sq_sum = torch.sum(probs_flat**2, dim=(1,2)) # Shape: [B]

        # The pairwise sum of intersections is (sum_sq - sq_sum) / 2.0
        # We average this over the batch.
        diversity_penalty = torch.mean((sum_sq - sq_sum)) / 2.0

        # Combine the losses
        total_loss = main_loss + self.diversity_weight * diversity_penalty

        return total_loss

# ==============================================================================
# --- Core Training & Validation Functions ---
# ==============================================================================
def train_one_epoch(loader, model, optimizer, loss_fn, device, grad_clip):
    """Trains the model for one epoch."""
    loop = tqdm(loader, desc="Training")
    model.train()

    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(device=device)
        targets = targets.to(device=device, dtype=torch.float32)

        # Forward pass
        predictions = model(data)
        loss = loss_fn(predictions, targets)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        # Update tqdm loop
        loop.set_postfix(loss=loss.item())


def check_accuracy(loader, model, device="cuda"):
    """
    Checks model accuracy on the validation set for multi-channel instance segmentation.
    Calculates a global Dice score across all channels and batches.
    """
    dice_score = 0
    model.eval()

    with torch.no_grad():
        for x, y in tqdm(loader, desc="Validating"):
            x = x.to(device)
            y = y.to(device)  # Target shape: [B, C, H, W]

            preds = torch.sigmoid(model(x))  # Predictions shape: [B, C, H, W]

            # Calculate Dice score across all channels and batches combined
            preds_flat = preds.view(-1)
            y_flat = y.view(-1)

            intersection = (preds_flat * y_flat).sum()
            union = preds_flat.sum() + y_flat.sum()
            # Add dice score for this batch to the total
            dice_score += (2. * intersection) / (union + 1e-8)

    avg_dice_score = dice_score / len(loader)
    print(f"Validation Dice Score: {avg_dice_score:.4f}")

    model.train()
    return avg_dice_score

# ==============================================================================
# --- Main Execution Block ---
# ==============================================================================
def main():
    # --- Load Configuration ---
    load_dotenv()

    # Load hyperparameters from .env file with defaults
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    LEARNING_RATE = float(os.getenv("LEARNING_RATE", 1e-4))
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", 4)) # May need to reduce for 4-channel input
    NUM_EPOCHS = int(os.getenv("NUM_EPOCHS", 50))
    IMG_HEIGHT = int(os.getenv("IMG_HEIGHT", 256))
    IMG_WIDTH = int(os.getenv("IMG_WIDTH", 256))
    GRAD_CLIP = float(os.getenv("GRAD_CLIP", 1.0))
    NUM_CLASSES = 10  # Max lines to separate

    # *** ADD/UPDATE THESE HYPERPARAMETERS ***
    # Weight for penalizing predicted channels that should be empty.
    NO_OBJECT_WEIGHT = float(os.getenv("NO_OBJECT_WEIGHT", 0.1))
    # Lower the diversity weight, as the Hungarian loss is doing the heavy lifting.
    DIVERSITY_WEIGHT = float(os.getenv("DIVERSITY_WEIGHT", 0.1))

    # --- Define Data Paths ---
    # Path to original images and their GT binary masks (for detection model)
    ORIGINAL_DATA_DIR = Path(os.getenv("PROCESSED_DATA_DIR", "./Data/processed_lines"))
    # Path to the multi-channel GT instance masks (the target for this model)
    SEPARATOR_GT_DIR = Path(os.getenv("SEPARATOR_DATA_DIR", "./Data/separator_dataset"))

    # --- Define Checkpoint Paths ---
    CHECKPOINT_DIR = Path(os.getenv("SEPARATOR_CHECKPOINT_DIR", "./separator_checkpoints"))
    # Use a new name for the model to avoid confusion
    BEST_MODEL_SAVE_PATH = CHECKPOINT_DIR / "best_model_4channel_gt.pth"
    RESUME_FROM_CHECKPOINT = os.getenv("RESUME_FROM_CHECKPOINT", None)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {DEVICE}")

    # --- Setup Data using FourChannelGTDataset ---
    train_transform, val_transform = get_transforms(IMG_HEIGHT, IMG_WIDTH)

    train_ds = FourChannelGTDataset(
        original_img_dir=str(ORIGINAL_DATA_DIR / "train" / "images"),
        binary_gt_mask_dir=str(ORIGINAL_DATA_DIR / "train" / "masks"),
        instance_mask_dir=str(SEPARATOR_GT_DIR / "train" / "masks"),
        transform=train_transform
    )
    val_ds = FourChannelGTDataset(
        original_img_dir=str(ORIGINAL_DATA_DIR / "test" / "images"),
        binary_gt_mask_dir=str(ORIGINAL_DATA_DIR / "test" / "masks"),
        instance_mask_dir=str(SEPARATOR_GT_DIR / "test" / "masks"),
        transform=val_transform
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # --- Setup Model ---
    # *** KEY CHANGE: The model now takes 4 channels as input (RGB + Mask) ***
    model = AttentionUNet(in_channels=4, out_channels=NUM_CLASSES).to(DEVICE)
    # *** KEY CHANGE: Instantiate the new HungarianInstanceLoss ***
    # Replace the old loss_fn = InstanceDiceBCELoss(...) with this:
    loss_fn = HungarianInstanceLoss(
        no_object_weight=NO_OBJECT_WEIGHT,
        diversity_weight=DIVERSITY_WEIGHT
    )
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("--- Starting 4-Channel Separator Model Training (using GT masks) ---")

    # --- Resume from Checkpoint (if specified) ---
    start_epoch = 0
    best_dice_score = -1.0
    if RESUME_FROM_CHECKPOINT and Path(RESUME_FROM_CHECKPOINT).is_file():
        print(f"==> Resuming from checkpoint '{RESUME_FROM_CHECKPOINT}'")
        checkpoint = torch.load(RESUME_FROM_CHECKPOINT, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_dice_score = checkpoint.get('best_dice_score', -1.0)
        print(f"==> Resumed from epoch {start_epoch}. Best dice score was {best_dice_score:.4f}")
    else:
        print("==> No valid checkpoint found, starting from scratch.")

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
        epoch_save_path = CHECKPOINT_DIR / f"checkpoint.pth"
        torch.save(checkpoint, epoch_save_path)
        print(f"Checkpoint saved for epoch {epoch} to {epoch_save_path}")

    print("\n Training complete!")


if __name__ == "__main__":
    main()