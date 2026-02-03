"""
Prepare Combined Fine-tuning Dataset
Combines COCO dataset with converted ICPR2022 dataset for richer fine-tuning
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse
import shutil
from pycocotools.coco import COCO
from pycocotools import mask as coco_mask


class CombinedDatasetPreparer:
    """Prepare combined dataset from multiple COCO sources"""

    def __init__(self, max_instances=10):
        self.max_instances = max_instances

    def polygon_to_mask(self, polygons, height, width):
        """Convert COCO polygon format to binary mask"""
        mask = np.zeros((height, width), dtype=np.uint8)

        for polygon in polygons:
            pts = np.array(polygon).reshape(-1, 2).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)

        return mask

    def rle_to_mask(self, rle, height, width):
        """Convert COCO RLE format to binary mask"""
        if isinstance(rle, list):
            rle = {
                'counts': rle,
                'size': [height, width]
            }
        mask = coco_mask.decode(rle)
        return mask

    def extract_multi_channel_mask(self, coco, image_id, image_info):
        """Extract multi-channel instance mask for an image"""
        height = image_info['height']
        width = image_info['width']

        # Get all annotations for this image
        ann_ids = coco.getAnnIds(imgIds=image_id)
        anns = coco.loadAnns(ann_ids)

        # Filter for valid annotations
        valid_anns = []
        for ann in anns:
            if 'segmentation' in ann and ann['segmentation']:
                if ann.get('area', 0) > 0:
                    valid_anns.append(ann)

        # Sort by area (largest first)
        valid_anns.sort(key=lambda x: x.get('area', 0), reverse=True)

        # Limit to max_instances
        num_instances = min(len(valid_anns), self.max_instances)

        # Create multi-channel mask
        multi_channel_mask = np.zeros((height, width, self.max_instances), dtype=np.float32)

        for i, ann in enumerate(valid_anns[:num_instances]):
            segmentation = ann['segmentation']

            # Convert segmentation to mask
            if isinstance(segmentation, list):
                mask = self.polygon_to_mask(segmentation, height, width)
            elif isinstance(segmentation, dict):
                mask = self.rle_to_mask(segmentation, height, width)
            else:
                continue

            multi_channel_mask[:, :, i] = mask.astype(np.float32)

        return multi_channel_mask, num_instances

    def process_coco_source(self, source_root, source_name, output_dir, split_mapping):
        """
        Process one COCO data source

        Args:
            source_root: Root directory of COCO dataset
            source_name: Name to identify this source (e.g., 'original_coco', 'icpr2022')
            output_dir: Output directory for combined data
            split_mapping: Dict mapping source splits to output splits
                          e.g., {'train': 'train', 'Test': 'train'}

        Returns:
            Statistics dictionary
        """
        source_root = Path(source_root)
        output_dir = Path(output_dir)

        stats = {
            'source': source_name,
            'splits': {}
        }

        for source_split, target_split in split_mapping.items():
            # Find annotation file
            ann_file = source_root / source_split.lower() / '_annotations.coco.json'
            if not ann_file.exists():
                ann_file = source_root / source_split / '_annotations.coco.json'
                if not ann_file.exists():
                    print(f"Warning: Annotation file not found for {source_split} in {source_name}")
                    continue

            # Load COCO annotations
            print(f"\nLoading {source_name}/{source_split}...")
            coco = COCO(ann_file)

            # Get all images
            image_ids = coco.getImgIds()
            images = coco.loadImgs(image_ids)

            # Create output directories
            images_output = output_dir / target_split / 'images'
            masks_output = output_dir / target_split / 'masks'
            images_output.mkdir(parents=True, exist_ok=True)
            masks_output.mkdir(parents=True, exist_ok=True)

            # Split statistics
            split_stats = {
                'total': len(images),
                'processed': 0,
                'skipped': 0,
                'total_instances': 0
            }

            # Process each image
            for img_info in tqdm(images, desc=f"{source_name}/{source_split}"):
                image_id = img_info['id']
                image_filename = img_info['file_name']

                # Find image path
                image_path = source_root / source_split.lower() / 'images' / image_filename
                if not image_path.exists():
                    image_path = source_root / source_split / 'images' / image_filename
                    if not image_path.exists():
                        split_stats['skipped'] += 1
                        continue

                # Extract multi-channel mask
                multi_channel_mask, num_instances = self.extract_multi_channel_mask(
                    coco, image_id, img_info
                )

                # Skip if no instances
                if num_instances == 0:
                    split_stats['skipped'] += 1
                    continue

                # Load image
                image = cv2.imread(str(image_path))
                if image is None:
                    split_stats['skipped'] += 1
                    continue

                # Create unique filename to avoid conflicts
                stem = Path(image_filename).stem
                unique_filename = f"{source_name}_{stem}{Path(image_filename).suffix}"
                unique_mask_filename = f"{source_name}_{stem}.npy"

                # Save image
                output_image_path = images_output / unique_filename
                cv2.imwrite(str(output_image_path), image)

                # Save mask
                np.save(masks_output / unique_mask_filename, multi_channel_mask)

                # Update statistics
                split_stats['processed'] += 1
                split_stats['total_instances'] += num_instances

            stats['splits'][f"{source_split} -> {target_split}"] = split_stats

            print(f"\n{source_name}/{source_split} processed:")
            print(f"  Processed: {split_stats['processed']}/{split_stats['total']}")
            print(f"  Total instances: {split_stats['total_instances']}")

        return stats

    def combine_datasets(self, sources, output_dir):
        """
        Combine multiple COCO datasets into one

        Args:
            sources: List of (source_root, source_name, split_mapping) tuples
            output_dir: Output directory for combined dataset

        Returns:
            Combined statistics
        """
        all_stats = {}

        for source_root, source_name, split_mapping in sources:
            print(f"\n{'='*60}")
            print(f"Processing {source_name}")
            print(f"{'='*60}")

            stats = self.process_coco_source(
                source_root=source_root,
                source_name=source_name,
                output_dir=output_dir,
                split_mapping=split_mapping
            )

            all_stats[source_name] = stats

        # Save overall statistics
        output_dir = Path(output_dir)
        stats_file = output_dir / 'combined_stats.json'
        with open(stats_file, 'w') as f:
            json.dump(all_stats, f, indent=2)

        # Print summary
        print(f"\n{'='*60}")
        print("Dataset combination complete!")
        print(f"{'='*60}")

        for split in ['train', 'valid', 'test']:
            split_dir = output_dir / split
            if split_dir.exists():
                images_dir = split_dir / 'images'
                masks_dir = split_dir / 'masks'

                num_images = len(list(images_dir.glob('*'))) if images_dir.exists() else 0
                num_masks = len(list(masks_dir.glob('*.npy'))) if masks_dir.exists() else 0

                print(f"{split}: {num_images} images, {num_masks} masks")

        print(f"\nStatistics saved to: {stats_file}")
        print(f"Output directory: {output_dir}")

        return all_stats


def main():
    parser = argparse.ArgumentParser(
        description='Combine multiple COCO datasets for finetuning'
    )
    parser.add_argument('--original-coco', type=str,
                       default='D:/PloXt/ploXt_Unet/Data/dataset.v1i.coco-segmentation',
                       help='Path to original COCO dataset')
    parser.add_argument('--icpr-coco', type=str,
                       default='D:/PloXt/ploXt_Unet/Data/ICPR2022_COCO',
                       help='Path to converted ICPR2022 COCO dataset')
    parser.add_argument('--output-dir', type=str,
                       default='D:/PloXt/ploXt_Unet/FineTuningData_Combined',
                       help='Output directory for combined dataset')
    parser.add_argument('--max-instances', type=int, default=10,
                       help='Maximum number of instances per image')
    parser.add_argument('--icpr-train-to', type=str, default='train',
                       choices=['train', 'valid', 'test'],
                       help='Which split to add ICPR Train data to')
    parser.add_argument('--icpr-test-to', type=str, default='valid',
                       choices=['train', 'valid', 'test'],
                       help='Which split to add ICPR Test data to')
    parser.add_argument('--clean', action='store_true',
                       help='Remove output directory if it exists')

    args = parser.parse_args()

    output_path = Path(args.output_dir)

    # Clean output directory if requested
    if args.clean and output_path.exists():
        print(f"Removing existing output directory: {output_path}")
        shutil.rmtree(output_path)

    # Create preparer
    preparer = CombinedDatasetPreparer(max_instances=args.max_instances)

    # Define sources
    sources = []

    # Add original COCO dataset
    if Path(args.original_coco).exists():
        sources.append((
            args.original_coco,
            'original_coco',
            {
                'train': 'train',
                'valid': 'valid',
                'test': 'test'
            }
        ))
    else:
        print(f"Warning: Original COCO dataset not found at {args.original_coco}")

    # Add converted ICPR2022 dataset
    if Path(args.icpr_coco).exists():
        sources.append((
            args.icpr_coco,
            'icpr2022',
            {
                'train': args.icpr_train_to,
                'test': args.icpr_test_to
            }
        ))
    else:
        print(f"Warning: Converted ICPR2022 dataset not found at {args.icpr_coco}")

    if not sources:
        print("Error: No valid data sources found!")
        return

    # Combine datasets
    print(f"\n{'='*60}")
    print("Combined Fine-tuning Dataset Preparation")
    print(f"{'='*60}")
    print(f"Sources: {len(sources)}")
    print(f"Output: {args.output_dir}")

    preparer.combine_datasets(sources, args.output_dir)


if __name__ == "__main__":
    main()
