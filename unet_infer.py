"""
U-Net Inference Script
Compatible interface for replacing iter_3000.pth in the existing pipeline
"""

import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

from multi_channel_unet import MultiChannelUNet, MultiChannelAttentionUNet


class UNetLineDetector:
    """
    U-Net Line Detector with interface compatible with existing pipeline
    """

    def __init__(self, checkpoint_path, device='cuda', threshold=0.5, image_size=512):
        """
        Args:
            checkpoint_path: Path to trained model checkpoint
            device: 'cuda' or 'cpu'
            threshold: Confidence threshold for predictions
            image_size: Input image size (default: 512)
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.threshold = threshold
        self.image_size = image_size

        # Load model
        print(f"Loading U-Net model from {checkpoint_path}...")
        self.model = self._load_model(checkpoint_path)
        self.model.eval()
        print("U-Net model loaded successfully!")

    def _load_model(self, checkpoint_path):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Extract config
        if 'config' in checkpoint:
            config = checkpoint['config']
            model_type = config.get('model_type', 'unet')
            num_instances = config.get('num_instances', 10)
            base_channels = config.get('base_channels', 64)
        else:
            # Default config
            model_type = 'unet'
            num_instances = 10
            base_channels = 64
            print("Warning: No config found in checkpoint, using defaults")

        # Create model
        if model_type == 'attention_unet':
            model = MultiChannelAttentionUNet(
                in_channels=3,
                num_instances=num_instances,
                base_channels=base_channels
            )
        else:
            model = MultiChannelUNet(
                in_channels=3,
                num_instances=num_instances,
                base_channels=base_channels
            )

        # Load weights
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model = model.to(self.device)
        return model

    def preprocess_image(self, img):
        """
        Preprocess image for model input

        Args:
            img: Input image (numpy array, BGR format)

        Returns:
            tensor: Preprocessed image tensor
            original_size: Original image size (H, W)
        """
        original_size = img.shape[:2]

        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Resize to model input size
        img_resized = cv2.resize(img_rgb, (self.image_size, self.image_size),
                                interpolation=cv2.INTER_LINEAR)

        # Normalize to [0, 1]
        img_normalized = img_resized.astype(np.float32) / 255.0

        # Convert to tensor (C, H, W)
        img_tensor = torch.from_numpy(img_normalized.transpose(2, 0, 1))

        # Add batch dimension
        img_tensor = img_tensor.unsqueeze(0).to(self.device)

        return img_tensor, original_size

    def postprocess_masks(self, pred_logits, original_size):
        """
        Postprocess model predictions to binary masks

        Args:
            pred_logits: Model output logits (1, C, H, W)
            original_size: Original image size (H, W)

        Returns:
            masks: List of binary masks (numpy arrays)
            scores: List of confidence scores
        """
        # Apply sigmoid
        pred_probs = torch.sigmoid(pred_logits)  # (1, C, H, W)

        # Remove batch dimension
        pred_probs = pred_probs.squeeze(0)  # (C, H, W)

        # Resize to original size
        pred_probs = F.interpolate(
            pred_probs.unsqueeze(0),
            size=original_size,
            mode='bilinear',
            align_corners=False
        ).squeeze(0)  # (C, H, W)

        # Convert to numpy
        pred_probs = pred_probs.cpu().numpy()

        # Extract masks and scores
        masks = []
        scores = []

        for i in range(pred_probs.shape[0]):
            channel_prob = pred_probs[i]

            # Compute confidence score (mean probability over positive pixels)
            max_prob = channel_prob.max()

            # Skip channels with low confidence
            if max_prob < self.threshold:
                continue

            # Threshold to get binary mask
            mask = (channel_prob > self.threshold).astype(np.uint8) * 255

            # Skip empty masks
            if mask.sum() == 0:
                continue

            # Compute score (average probability over mask region)
            mask_region = channel_prob[mask > 0]
            score = mask_region.mean() if len(mask_region) > 0 else 0

            masks.append(mask)
            scores.append(score)

        return masks, scores

    def predict(self, img):
        """
        Run inference on image

        Args:
            img: Input image (numpy array, BGR format)

        Returns:
            masks: List of binary masks (numpy arrays, uint8, values 0 or 255)
            scores: List of confidence scores (float)
        """
        with torch.no_grad():
            # Preprocess
            img_tensor, original_size = self.preprocess_image(img)

            # Forward pass
            pred_logits = self.model(img_tensor)

            # Postprocess
            masks, scores = self.postprocess_masks(pred_logits, original_size)

        return masks, scores

    def __call__(self, img):
        """Callable interface"""
        return self.predict(img)


# Compatibility functions for existing pipeline

def load_unet_model(checkpoint_path, device='cuda'):
    """
    Load U-Net model (compatible with load_model in infer.py)

    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to use

    Returns:
        UNetLineDetector instance
    """
    return UNetLineDetector(checkpoint_path, device=device)


def do_instance_unet(model, img, score_thr=0.5):
    """
    Run instance segmentation (compatible with do_instance in infer.py)

    Args:
        model: UNetLineDetector instance
        img: Input image (BGR format)
        score_thr: Confidence threshold

    Returns:
        masks: numpy array of shape (N, H, W) with masks
        scores: numpy array of shape (N,) with scores
        labels: numpy array of shape (N,) with class labels (all 0 for lines)
    """
    # Update threshold
    model.threshold = score_thr

    # Run prediction
    masks_list, scores_list = model.predict(img)

    # Convert to numpy arrays
    if len(masks_list) > 0:
        masks = np.stack(masks_list, axis=0)  # (N, H, W)
        scores = np.array(scores_list)  # (N,)
        labels = np.zeros(len(masks_list), dtype=np.int32)  # All class 0
    else:
        # Return empty arrays
        masks = np.zeros((0, img.shape[0], img.shape[1]), dtype=np.uint8)
        scores = np.array([])
        labels = np.array([], dtype=np.int32)

    return masks, scores, labels


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Test U-Net inference')
    parser.add_argument('--checkpoint', type=str,
                       default='D:/PloXt/ploXt_Unet/checkpoints/finetuned/ploxt_unet_final.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to test image')
    parser.add_argument('--output', type=str, default='output_unet.png',
                       help='Output visualization path')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Confidence threshold')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda or cpu)')

    args = parser.parse_args()

    # Load model
    detector = load_unet_model(args.checkpoint, device=args.device)
    detector.threshold = args.threshold

    # Load image
    print(f"Loading image from {args.image}...")
    img = cv2.imread(args.image)
    if img is None:
        print(f"Error: Could not load image from {args.image}")
        exit(1)

    print(f"Image shape: {img.shape}")

    # Run inference
    print("Running inference...")
    masks, scores = detector.predict(img)

    print(f"Detected {len(masks)} lines")
    for i, (mask, score) in enumerate(zip(masks, scores)):
        print(f"  Line {i+1}: score={score:.3f}, pixels={mask.sum()//255}")

    # Visualize results
    if len(masks) > 0:
        # Create colored visualization
        # a white img in size of img
        vis = np.ones_like(img)

        # Generate colors for each line
        colors = []
        np.random.seed(42)
        for i in range(len(masks)):
            color = tuple(map(int, np.random.randint(0, 255, 3)))
            colors.append(color)

        # Overlay masks
        for i, (mask, color) in enumerate(zip(masks, colors)):
            # Create colored mask
            colored_mask = np.zeros_like(img)
            colored_mask[mask > 0] = color

            # Blend with original image
            vis = cv2.addWeighted(vis, 1.0, colored_mask, 0.5, 0)

        # Save visualization
        cv2.imwrite(args.output, vis)
        print(f"Visualization saved to {args.output}")
    else:
        print("No lines detected")
