"""
COCO Annotation Parser for Fine-tuning Data
Extracts line plots with ground truth annotations from COCO datasets
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse
from pycocotools.coco import COCO
from pycocotools import mask as coco_mask


class COCOLineDatasetParser:
    """Parse COCO format annotations and extract line instances"""

    def __init__(self, max_instances=10):
        self.max_instances = max_instances

    def load_coco_annotations(self, annotation_file):
        """Load COCO annotations"""
        print(f"Loading annotations from {annotation_file}...")
        coco = COCO(annotation_file)
        return coco

    def polygon_to_mask(self, polygons, height, width):
        """
        Convert COCO polygon format to binary mask

        Args:
            polygons: List of polygon coordinates
            height: Image height
            width: Image width

        Returns:
            Binary mask (H, W)
        """
        mask = np.zeros((height, width), dtype=np.uint8)

        for polygon in polygons:
            # Reshape to (N, 2)
            pts = np.array(polygon).reshape(-1, 2).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)

        return mask

    def rle_to_mask(self, rle, height, width):
        """
        Convert COCO RLE format to binary mask

        Args:
            rle: RLE encoded mask
            height: Image height
            width: Image width

        Returns:
            Binary mask (H, W)
        """
        if isinstance(rle, list):
            # Uncompressed RLE
            rle = {
                'counts': rle,
                'size': [height, width]
            }
        mask = coco_mask.decode(rle)
        return mask

    def extract_multi_channel_mask(self, coco, image_id, image_info):
        """
        Extract multi-channel instance mask for an image

        Args:
            coco: COCO API object
            image_id: Image ID
            image_info: Image metadata

        Returns:
            multi_channel_mask: (H, W, max_instances) numpy array
            num_instances: Number of actual instances
        """
        height = image_info['height']
        width = image_info['width']

        # Get all annotations for this image
        ann_ids = coco.getAnnIds(imgIds=image_id)
        anns = coco.loadAnns(ann_ids)

        # Filter for valid annotations
        valid_anns = []
        for ann in anns:
            if 'segmentation' in ann and ann['segmentation']:
                # Check if annotation has area
                if ann.get('area', 0) > 0:
                    valid_anns.append(ann)

        # Sort by area (largest first) for consistent ordering
        valid_anns.sort(key=lambda x: x.get('area', 0), reverse=True)

        # Limit to max_instances
        num_instances = min(len(valid_anns), self.max_instances)

        # Create multi-channel mask
        multi_channel_mask = np.zeros((height, width, self.max_instances), dtype=np.float32)

        for i, ann in enumerate(valid_anns[:num_instances]):
            segmentation = ann['segmentation']

            # Convert segmentation to mask
            if isinstance(segmentation, list):
                # Polygon format
                mask = self.polygon_to_mask(segmentation, height, width)
            elif isinstance(segmentation, dict):
                # RLE format
                mask = self.rle_to_mask(segmentation, height, width)
            else:
                print(f"Warning: Unknown segmentation format for annotation {ann['id']}")
                continue

            multi_channel_mask[:, :, i] = mask.astype(np.float32)

        return multi_channel_mask, num_instances

    def process_coco_dataset(self, coco_root, split, output_dir, min_instances=1):
        """
        Process a COCO dataset split

        Args:
            coco_root: Root directory of COCO dataset
            split: Split name (train, valid, test)
            output_dir: Output directory for processed data
            min_instances: Minimum number of instances to include image

        Returns:
            Statistics dictionary
        """
        coco_root = Path(coco_root)
        output_dir = Path(output_dir)

        # Find annotation file
        ann_file = coco_root / f"_annotations.coco.json"
        if not ann_file.exists():
            # Try alternative naming
            ann_file = coco_root / str(split) /"_annotations.coco.json"
            if not ann_file.exists():
                print(f"Warning: Annotation file not found for {split}")
                return None

        # Load COCO annotations
        coco = self.load_coco_annotations(ann_file)

        # Get all images
        image_ids = coco.getImgIds()
        images = coco.loadImgs(image_ids)

        print(f"Processing {len(images)} images from {split} split...")

        # Create output directories
        images_output = output_dir / split / 'images'
        masks_output = output_dir / split / 'masks'
        images_output.mkdir(parents=True, exist_ok=True)
        masks_output.mkdir(parents=True, exist_ok=True)

        # Statistics
        stats = {
            'total': len(images),
            'processed': 0,
            'skipped': 0,
            'total_instances': 0,
            'instances_distribution': {i: 0 for i in range(self.max_instances + 1)}
        }

        # Process each image
        for img_info in tqdm(images, desc=f"Processing {split}"):
            image_id = img_info['id']
            image_filename = img_info['file_name']

            # Check if image exists
            image_path = coco_root / image_filename
            if not image_path.exists():
                # Try in split subdirectory
                image_path = coco_root / split / image_filename
                if not image_path.exists():
                    stats['skipped'] += 1
                    continue

            # Extract multi-channel mask
            multi_channel_mask, num_instances = self.extract_multi_channel_mask(
                coco, image_id, img_info
            )

            # Skip if not enough instances
            if num_instances < min_instances:
                stats['skipped'] += 1
                continue

            # Load and save image
            image = cv2.imread(str(image_path))
            if image is None:
                stats['skipped'] += 1
                continue

            # Save image
            output_image_path = images_output / image_filename
            cv2.imwrite(str(output_image_path), image)

            # Save mask
            mask_filename = Path(image_filename).stem + '.npy'
            np.save(masks_output / mask_filename, multi_channel_mask)

            # Update statistics
            stats['processed'] += 1
            stats['total_instances'] += num_instances
            stats['instances_distribution'][num_instances] += 1

        # Save statistics
        stats_file = output_dir / split / 'stats.json'
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"\nProcessing complete for {split}:")
        print(f"  Total images: {stats['total']}")
        print(f"  Processed: {stats['processed']}")
        print(f"  Skipped: {stats['skipped']}")
        print(f"  Average instances per image: {stats['total_instances'] / max(stats['processed'], 1):.2f}")
        print(f"  Instances distribution: {stats['instances_distribution']}")

        return stats


def main():
    parser = argparse.ArgumentParser(description='Prepare fine-tuning data from COCO annotations')
    parser.add_argument('--coco-root', type=str,
                       default='D:/PloXt/ploXt_Unet/Data/dataset.v1i.coco-segmentation',
                       help='Root directory of COCO dataset')
    parser.add_argument('--output-dir', type=str,
                       default='D:/PloXt/ploXt_Unet/FineTuningData',
                       help='Output directory for processed data')
    parser.add_argument('--max-instances', type=int, default=10,
                       help='Maximum number of instances per image')
    parser.add_argument('--min-instances', type=int, default=1,
                       help='Minimum number of instances to include image')
    parser.add_argument('--splits', nargs='+', default=['train', 'valid', 'test'],
                       help='Splits to process')

    args = parser.parse_args()

    # Create parser
    parser = COCOLineDatasetParser(max_instances=args.max_instances)

    # Process each split
    all_stats = {}

    for split in args.splits:
        print(f"\n{'='*60}")
        print(f"Processing {split} split")
        print(f"{'='*60}")

        stats = parser.process_coco_dataset(
            coco_root=Path(args.coco_root),
            split=split,
            output_dir=Path(args.output_dir),
            min_instances=args.min_instances
        )

        if stats:
            all_stats[split] = stats

    # Save overall statistics
    output_dir = Path(args.output_dir)
    overall_stats_file = output_dir / 'overall_stats.json'
    with open(overall_stats_file, 'w') as f:
        json.dump(all_stats, f, indent=2)

    print(f"\n{'='*60}")
    print("All splits processed successfully!")
    print(f"Output directory: {output_dir}")
    print(f"Overall statistics saved to: {overall_stats_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
