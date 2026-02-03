"""
Knowledge Distillation Data Generator
Uses iter_3000.pth (Mask2Former) to generate pseudo-labels for training U-Net
"""

import os
import sys
import cv2
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
import json
import argparse

# Add parent directory to path to import model modules
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from model.infer import load_model, do_instance


class PseudoLabelGenerator:
    """Generate pseudo-labels from iter_3000.pth for knowledge distillation"""

    def __init__(self, config_path, checkpoint_path, device='cuda', max_instances=10, score_threshold=0.3):
        """
        Args:
            config_path: Path to model config (km_swin_t_config.py)
            checkpoint_path: Path to iter_3000.pth
            device: 'cuda' or 'cpu'
            max_instances: Maximum number of line instances (10)
            score_threshold: Confidence threshold for detections
        """
        self.device = device
        self.max_instances = max_instances
        self.score_threshold = score_threshold

        print(f"Loading teacher model from {checkpoint_path}...")
        load_model(config_path, checkpoint_path, device)
        # load_model sets a global 'model' variable, we need to import it
        from mmdet.apis import init_detector
        self.model = init_detector(config_path, checkpoint_path, device=device)
        print("Teacher model loaded successfully!")

    def generate_pseudo_label(self, image_path):
        """
        Generate pseudo-label for a single image

        Args:
            image_path: Path to input image

        Returns:
            multi_channel_mask: (H, W, max_instances) numpy array
            num_instances: Number of detected instances
        """
        # Read image
        img = cv2.imread(str(image_path))
        if img is None:
            return None, 0

        h, w = img.shape[:2]

        # Run inference with teacher model
        try:
            from mmdet.apis import inference_detector
            result = inference_detector(self.model, img)

            # Parse result to get masks and scores
            bbox, masks = result[0][0], result[1][0]
            scores = bbox[:, 4]  # Confidence scores

            # Filter by score threshold
            valid_indices = scores >= self.score_threshold
            masks = [masks[i] for i in range(len(masks)) if valid_indices[i]]
            scores = scores[valid_indices]

        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None, 0

        # Sort by score (highest confidence first)
        if len(scores) > 0:
            sorted_indices = np.argsort(scores)[::-1]
            masks = [masks[i] for i in sorted_indices]
            scores = scores[sorted_indices]

        # Limit to max_instances
        num_instances = min(len(masks), self.max_instances)

        # Create multi-channel mask
        multi_channel_mask = np.zeros((h, w, self.max_instances), dtype=np.float32)

        for i in range(num_instances):
            # Convert mask to binary (0 or 1)
            mask = (masks[i] > 0).astype(np.float32)
            multi_channel_mask[:, :, i] = mask

        return multi_channel_mask, num_instances

    def process_dataset(self, image_dir, output_dir, save_images=True):
        """
        Process all images in a directory and generate pseudo-labels

        Args:
            image_dir: Directory containing input images
            output_dir: Directory to save pseudo-labels
            save_images: Whether to copy images to output directory
        """
        image_dir = Path(image_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        images_output = output_dir / 'images'
        masks_output = output_dir / 'masks'
        images_output.mkdir(exist_ok=True)
        masks_output.mkdir(exist_ok=True)

        # Find all images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_paths = []
        for ext in image_extensions:
            image_paths.extend(list(image_dir.glob(f'*{ext}')))

        image_paths = image_paths[4884:]

        print(f"Found {len(image_paths)} images in {image_dir}")

        # Statistics
        stats = {
            'total': len(image_paths),
            'processed': 0,
            'failed': 0,
            'total_instances': 0,
            'instances_distribution': {i: 0 for i in range(self.max_instances + 1)}
        }

        # Process each image
        for image_path in tqdm(image_paths, desc=f"Processing {image_dir.name}"):
            # Generate pseudo-label
            multi_channel_mask, num_instances = self.generate_pseudo_label(image_path)

            if multi_channel_mask is None:
                stats['failed'] += 1
                continue

            # Save mask as .npy
            mask_filename = image_path.stem + '.npy'
            np.save(masks_output / mask_filename, multi_channel_mask)

            # Copy image if requested
            if save_images:
                img = cv2.imread(str(image_path))
                cv2.imwrite(str(images_output / image_path.name), img)

            # Update statistics
            stats['processed'] += 1
            stats['total_instances'] += num_instances
            stats['instances_distribution'][num_instances] += 1

        # Save statistics
        stats_file = output_dir / 'generation_stats.json'
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"\nProcessing complete for {image_dir.name}:")
        print(f"  Total images: {stats['total']}")
        print(f"  Processed: {stats['processed']}")
        print(f"  Failed: {stats['failed']}")
        print(f"  Average instances per image: {stats['total_instances'] / max(stats['processed'], 1):.2f}")
        print(f"  Instances distribution: {stats['instances_distribution']}")

        return stats


def main():
    parser = argparse.ArgumentParser(description='Generate pseudo-labels for knowledge distillation')
    parser.add_argument('--config', type=str,
                       default='D:/PloXt/model/km_swin_t_config.py',
                       help='Path to model config')
    parser.add_argument('--checkpoint', type=str,
                       default='D:/PloXt/model/iter_3000.pth',
                       help='Path to teacher model checkpoint')
    parser.add_argument('--data-root', type=str,
                       default='D:/PloXt/ploXt_Unet/Data',
                       help='Root directory containing datasets')
    parser.add_argument('--output-root', type=str,
                       default='D:/PloXt/ploXt_Unet/DistillationData',
                       help='Output directory for pseudo-labels')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    parser.add_argument('--max-instances', type=int, default=10,
                       help='Maximum number of instances per image')
    parser.add_argument('--score-threshold', type=float, default=0.3,
                       help='Confidence threshold for detections')

    args = parser.parse_args()

    # Create generator
    generator = PseudoLabelGenerator(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device,
        max_instances=args.max_instances,
        score_threshold=args.score_threshold
    )

    # Define datasets to process
    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    datasets = [
        # # COCO dataset
        # {
        #     'name': 'COCO',
        #     'splits': ['train', 'test', 'valid'],
        #     'base_path': data_root / 'dataset.v1i.coco-segmentation'
        # },
        # # GraphPlotDigitizer dataset
        # {
        #     'name': 'GraphPlotDigitizer',
        #     'splits': ['train', 'test', 'valid'],
        #     'base_path': data_root / 'GraphPlotDigitizerDataset'
        # },
        # # ICPR2022 dataset
        {
            'name': 'ICPR2022',
            'splits': ['train'],  # Check if valid exists
            'base_path': data_root / 'ICPR2022'
        }
    ]

    # Process each dataset
    all_stats = {}

    for dataset in datasets:
        print(f"\n{'='*60}")
        print(f"Processing {dataset['name']} dataset")
        print(f"{'='*60}")

        dataset_stats = {}

        for split in dataset['splits']:
            split_path = dataset['base_path'] / split

            # Check if split exists
            if not split_path.exists():
                print(f"Skipping {dataset['name']}/{split} - directory not found")
                continue

            # Handle ICPR2022 special structure
            if dataset['name'] == 'ICPR2022':
                if split == 'train':
                    image_dir = split_path / 'images'
                elif split == 'test':
                    image_dir = split_path / 'chart_images'
                else:
                    image_dir = split_path

                if not image_dir.exists():
                    print(f"Skipping {dataset['name']}/{split} - images directory not found")
                    continue
            else:
                image_dir = split_path

            # Output directory for this split
            output_split = output_root / dataset['name'] / split

            # Process the split
            stats = generator.process_dataset(
                image_dir=image_dir,
                output_dir=output_split,
                save_images=True
            )

            dataset_stats[split] = stats

        all_stats[dataset['name']] = dataset_stats

    # Save overall statistics
    overall_stats_file = output_root / 'overall_stats.json'
    with open(overall_stats_file, 'w') as f:
        json.dump(all_stats, f, indent=2)

    print(f"\n{'='*60}")
    print("All datasets processed successfully!")
    print(f"Output directory: {output_root}")
    print(f"Overall statistics saved to: {overall_stats_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
