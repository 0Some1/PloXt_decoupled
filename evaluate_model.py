"""
Model Evaluation Script
Compare U-Net performance with iter_3000.pth on test data
"""

import os
import sys
import cv2
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
import argparse
import json
from scipy.optimize import linear_sum_assignment

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from model.infer import load_model, do_instance
from unet_infer import load_unet_model, do_instance_unet


class InstanceMetrics:
    """Compute metrics for instance segmentation"""

    @staticmethod
    def compute_iou(mask1, mask2):
        """
        Compute IoU between two binary masks

        Args:
            mask1, mask2: Binary masks (numpy arrays)

        Returns:
            IoU score (float)
        """
        intersection = np.logical_and(mask1, mask2).sum()
        union = np.logical_or(mask1, mask2).sum()

        if union == 0:
            return 0.0

        return intersection / union

    @staticmethod
    def match_instances(pred_masks, gt_masks, iou_threshold=0.5):
        """
        Match predicted instances to ground truth using Hungarian algorithm

        Args:
            pred_masks: List of predicted masks
            gt_masks: List of ground truth masks
            iou_threshold: IoU threshold for matching

        Returns:
            matches: List of (pred_idx, gt_idx, iou) tuples
            unmatched_preds: List of unmatched prediction indices
            unmatched_gts: List of unmatched ground truth indices
        """
        if len(pred_masks) == 0 or len(gt_masks) == 0:
            return [], list(range(len(pred_masks))), list(range(len(gt_masks)))

        # Compute IoU matrix
        iou_matrix = np.zeros((len(pred_masks), len(gt_masks)))

        for i, pred_mask in enumerate(pred_masks):
            for j, gt_mask in enumerate(gt_masks):
                iou_matrix[i, j] = InstanceMetrics.compute_iou(pred_mask, gt_mask)

        # Hungarian matching
        pred_indices, gt_indices = linear_sum_assignment(-iou_matrix)

        # Filter matches by IoU threshold
        matches = []
        matched_pred = set()
        matched_gt = set()

        for pred_idx, gt_idx in zip(pred_indices, gt_indices):
            iou = iou_matrix[pred_idx, gt_idx]
            if iou >= iou_threshold:
                matches.append((pred_idx, gt_idx, iou))
                matched_pred.add(pred_idx)
                matched_gt.add(gt_idx)

        # Find unmatched instances
        unmatched_preds = [i for i in range(len(pred_masks)) if i not in matched_pred]
        unmatched_gts = [i for i in range(len(gt_masks)) if i not in matched_gt]

        return matches, unmatched_preds, unmatched_gts

    @staticmethod
    def compute_metrics(pred_masks, gt_masks, iou_threshold=0.5):
        """
        Compute precision, recall, F1, and mIoU

        Args:
            pred_masks: List of predicted masks
            gt_masks: List of ground truth masks
            iou_threshold: IoU threshold for matching

        Returns:
            Dictionary of metrics
        """
        matches, unmatched_preds, unmatched_gts = InstanceMetrics.match_instances(
            pred_masks, gt_masks, iou_threshold
        )

        # Compute metrics
        num_matches = len(matches)
        num_preds = len(pred_masks)
        num_gts = len(gt_masks)

        precision = num_matches / num_preds if num_preds > 0 else 0.0
        recall = num_matches / num_gts if num_gts > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        # Compute mean IoU over matches
        mean_iou = np.mean([iou for _, _, iou in matches]) if len(matches) > 0 else 0.0

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'mean_iou': mean_iou,
            'num_matches': num_matches,
            'num_predictions': num_preds,
            'num_ground_truths': num_gts
        }


class ModelEvaluator:
    """Evaluate model on test dataset"""

    def __init__(self, test_data_dir, iou_threshold=0.5):
        """
        Args:
            test_data_dir: Directory containing test images and masks
            iou_threshold: IoU threshold for instance matching
        """
        self.test_data_dir = Path(test_data_dir)
        self.iou_threshold = iou_threshold

        # Load test samples
        self.samples = self._load_samples()

    def _load_samples(self):
        """Load test image-mask pairs"""
        images_dir = self.test_data_dir / 'images'
        masks_dir = self.test_data_dir / 'masks'

        if not images_dir.exists() or not masks_dir.exists():
            print(f"Warning: Test data not found at {self.test_data_dir}")
            return []

        samples = []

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
                continue

            samples.append({
                'image_path': str(image_path),
                'mask_path': str(mask_path)
            })

        print(f"Loaded {len(samples)} test samples")
        return samples

    def evaluate_model(self, model, model_name, score_threshold=0.3):
        """
        Evaluate a model on test data

        Args:
            model: Model instance (either Mask2Former or U-Net)
            model_name: Name of the model for logging
            score_threshold: Confidence threshold

        Returns:
            Dictionary of evaluation results
        """
        print(f"\nEvaluating {model_name}...")

        all_metrics = []

        for sample in tqdm(self.samples, desc=f"Evaluating {model_name}"):
            # Load image
            img = cv2.imread(sample['image_path'])
            if img is None:
                continue

            # Load ground truth
            gt_masks_multi = np.load(sample['mask_path'])  # (H, W, C)

            # Extract ground truth masks (one per channel)
            gt_masks = []
            for i in range(gt_masks_multi.shape[2]):
                mask = gt_masks_multi[:, :, i]
                if mask.sum() > 0:
                    gt_masks.append(mask > 0)

            if len(gt_masks) == 0:
                continue

            # Run inference
            try:
                if 'unet' in model_name.lower():
                    pred_masks, pred_scores, _ = do_instance_unet(model, img, score_thr=score_threshold)
                else:
                    pred_masks, pred_scores, _ = do_instance(model, img, score_thr=score_threshold)

                # Convert predictions to binary masks
                pred_masks_list = [mask > 0 for mask in pred_masks]

                # Compute metrics
                metrics = InstanceMetrics.compute_metrics(
                    pred_masks_list, gt_masks, iou_threshold=self.iou_threshold
                )

                all_metrics.append(metrics)

            except Exception as e:
                print(f"Error processing {sample['image_path']}: {e}")
                continue

        # Aggregate metrics
        if len(all_metrics) == 0:
            return {
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'mean_iou': 0.0,
                'num_images': 0
            }

        aggregated = {
            'precision': np.mean([m['precision'] for m in all_metrics]),
            'recall': np.mean([m['recall'] for m in all_metrics]),
            'f1': np.mean([m['f1'] for m in all_metrics]),
            'mean_iou': np.mean([m['mean_iou'] for m in all_metrics]),
            'total_predictions': sum(m['num_predictions'] for m in all_metrics),
            'total_ground_truths': sum(m['num_ground_truths'] for m in all_metrics),
            'total_matches': sum(m['num_matches'] for m in all_metrics),
            'num_images': len(all_metrics)
        }

        return aggregated


def main():
    parser = argparse.ArgumentParser(description='Evaluate and compare models')
    parser.add_argument('--test-data', type=str,
                       default='D:/PloXt/ploXt_Unet/DistillationData/COCO/test',
                       help='Test data directory')
    parser.add_argument('--mask2former-config', type=str,
                       default='D:/PloXt/model/km_swin_t_config.py',
                       help='Mask2Former config')
    parser.add_argument('--mask2former-checkpoint', type=str,
                       default='D:/PloXt/model/iter_3000.pth',
                       help='Mask2Former checkpoint')
    parser.add_argument('--unet-checkpoint', type=str,
                       default='D:/PloXt/ploXt_Unet/checkpoints/finetuned/ploxt_unet_final.pth',
                       help='U-Net checkpoint')
    parser.add_argument('--output', type=str,
                       default='D:/PloXt/ploXt_Unet/evaluation_results.json',
                       help='Output JSON file for results')
    parser.add_argument('--iou-threshold', type=float, default=0.5,
                       help='IoU threshold for matching')
    parser.add_argument('--score-threshold', type=float, default=0.3,
                       help='Confidence threshold')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda or cpu)')
    parser.add_argument('--skip-mask2former', action='store_true',
                       help='Skip Mask2Former evaluation')
    parser.add_argument('--skip-unet', action='store_true',
                       help='Skip U-Net evaluation')

    args = parser.parse_args()

    # Create evaluator
    evaluator = ModelEvaluator(
        test_data_dir=args.test_data,
        iou_threshold=args.iou_threshold
    )

    results = {}

    # Evaluate Mask2Former (iter_3000.pth)
    if not args.skip_mask2former:
        try:
            print(f"\n{'='*60}")
            print("Loading Mask2Former (iter_3000.pth)...")
            print(f"{'='*60}")

            mask2former = load_model(
                args.mask2former_config,
                args.mask2former_checkpoint,
                args.device
            )

            mask2former_results = evaluator.evaluate_model(
                mask2former,
                "Mask2Former (iter_3000)",
                score_threshold=args.score_threshold
            )

            results['mask2former'] = mask2former_results

            print(f"\nMask2Former Results:")
            print(f"  Precision: {mask2former_results['precision']:.4f}")
            print(f"  Recall: {mask2former_results['recall']:.4f}")
            print(f"  F1 Score: {mask2former_results['f1']:.4f}")
            print(f"  Mean IoU: {mask2former_results['mean_iou']:.4f}")
            print(f"  Images: {mask2former_results['num_images']}")

        except Exception as e:
            print(f"Error evaluating Mask2Former: {e}")
            import traceback
            traceback.print_exc()

    # Evaluate U-Net
    if not args.skip_unet:
        try:
            print(f"\n{'='*60}")
            print("Loading U-Net...")
            print(f"{'='*60}")

            unet = load_unet_model(
                args.unet_checkpoint,
                device=args.device
            )

            unet_results = evaluator.evaluate_model(
                unet,
                "U-Net",
                score_threshold=args.score_threshold
            )

            results['unet'] = unet_results

            print(f"\nU-Net Results:")
            print(f"  Precision: {unet_results['precision']:.4f}")
            print(f"  Recall: {unet_results['recall']:.4f}")
            print(f"  F1 Score: {unet_results['f1']:.4f}")
            print(f"  Mean IoU: {unet_results['mean_iou']:.4f}")
            print(f"  Images: {unet_results['num_images']}")

        except Exception as e:
            print(f"Error evaluating U-Net: {e}")
            import traceback
            traceback.print_exc()

    # Compare results
    if 'mask2former' in results and 'unet' in results:
        print(f"\n{'='*60}")
        print("Comparison:")
        print(f"{'='*60}")

        metrics = ['precision', 'recall', 'f1', 'mean_iou']
        for metric in metrics:
            m2f_val = results['mask2former'][metric]
            unet_val = results['unet'][metric]
            diff = unet_val - m2f_val
            diff_pct = (diff / m2f_val * 100) if m2f_val > 0 else 0

            print(f"{metric.capitalize()}:")
            print(f"  Mask2Former: {m2f_val:.4f}")
            print(f"  U-Net: {unet_val:.4f}")
            print(f"  Difference: {diff:+.4f} ({diff_pct:+.2f}%)")

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
