"""
Convert ICPR2022 Dataset to COCO Format
Converts ICPR2022 line chart annotations to COCO segmentation format
for use in finetuning the U-Net model
"""

import cv2
import numpy as np
import json
import argparse
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
import shutil


class ICPR2COCOConverter:
    """Convert ICPR2022 format to COCO format"""

    def __init__(self, max_lines=10, line_thickness=2):
        self.max_lines = max_lines
        self.line_thickness = line_thickness

    def create_coco_structure(self):
        """Create empty COCO annotation structure"""
        return {
            "info": {
                "description": "ICPR2022 Line Charts - COCO Format",
                "url": "",
                "version": "1.0",
                "year": datetime.now().year,
                "contributor": "ICPR2022 Dataset Converter",
                "date_created": datetime.now().strftime("%Y-%m-%d")
            },
            "licenses": [{
                "id": 1,
                "name": "Unknown",
                "url": ""
            }],
            "images": [],
            "annotations": [],
            "categories": [{
                "id": 1,
                "name": "line",
                "supercategory": "chart_element"
            }]
        }

    def extract_lines_from_annotation(self, ann_data):
        """
        Extract line instances from ICPR2022 annotation

        Args:
            ann_data: ICPR2022 annotation dictionary

        Returns:
            list of line point arrays, or None if not a line chart
        """
        task1 = ann_data.get('task1') or {}
        task1_output = task1.get('output') or {}
        is_line_chart = task1_output.get('chart_type') == 'line'

        if not is_line_chart:
            return None

        task6 = ann_data.get('task6') or {}
        task6_output = task6.get('output') or {}
        visual_elements = task6_output.get('visual elements') or {}
        lines = visual_elements.get('lines', [])

        if not lines:
            return None

        # Filter and validate lines
        valid_lines = []
        for line_points in lines:
            if not line_points or not isinstance(line_points, list):
                continue

            valid_points = [
                p for p in line_points
                if isinstance(p, dict) and 'x' in p and 'y' in p
            ]

            if len(valid_points) >= 2:
                valid_lines.append(valid_points)

        return valid_lines if valid_lines else None

    def points_to_segmentation_mask(self, points, image_shape):
        """
        Convert line points to binary segmentation mask

        Args:
            points: List of {x, y} dictionaries
            image_shape: (height, width) tuple

        Returns:
            Binary mask (H, W)
        """
        mask = np.zeros(image_shape, dtype=np.uint8)

        pts = np.array([
            [round(p['x']), round(p['y'])]
            for p in points
        ], dtype=np.int32)

        # Draw polyline on mask
        cv2.polylines(mask, [pts], isClosed=False, color=255, thickness=self.line_thickness)

        return mask

    def mask_to_rle(self, mask):
        """
        Convert binary mask to COCO RLE format

        Args:
            mask: Binary mask (H, W)

        Returns:
            RLE dictionary with counts and size
        """
        # Flatten in Fortran order (column-major)
        pixels = mask.flatten(order='F')

        # Find run lengths
        pixels = np.concatenate([[0], pixels, [0]])
        runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
        runs[1::2] -= runs[::2]

        return {
            'counts': runs.tolist(),
            'size': list(mask.shape)
        }

    def mask_to_polygon(self, mask):
        """
        Convert binary mask to polygon format (simplified)

        Args:
            mask: Binary mask (H, W)

        Returns:
            List of polygon coordinates [x1, y1, x2, y2, ...]
        """
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        polygons = []
        for contour in contours:
            if len(contour) >= 3:  # At least 3 points for a valid polygon
                # Flatten contour: [[x,y]] -> [x, y, x, y, ...]
                polygon = contour.flatten().tolist()
                polygons.append(polygon)

        return polygons

    def calculate_bbox(self, mask):
        """
        Calculate bounding box from mask

        Args:
            mask: Binary mask (H, W)

        Returns:
            [x, y, width, height] in COCO format
        """
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)

        if not np.any(rows) or not np.any(cols):
            return [0, 0, 0, 0]

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        return [int(cmin), int(rmin), int(cmax - cmin + 1), int(rmax - rmin + 1)]

    def convert_split(self, icpr_root, split_name, output_root, use_rle=False):
        """
        Convert one split (train/test) of ICPR2022 to COCO format

        Args:
            icpr_root: Path to ICPR2022 dataset root
            split_name: 'Train' or 'Test'
            output_root: Output directory for COCO format
            use_rle: If True, use RLE encoding; if False, use polygon format

        Returns:
            Statistics dictionary
        """
        icpr_root = Path(icpr_root)
        output_root = Path(output_root)

        split_dir = icpr_root / split_name

        # Find images and annotations
        image_dirs = list(split_dir.glob("**/images"))
        annotation_dirs = list(split_dir.glob("**/annotations_JSON"))

        if not image_dirs or not annotation_dirs:
            print(f"Warning: No data found in {split_dir}")
            return None

        # Create output directories
        output_split = output_root / split_name.lower()
        output_images = output_split / 'images'
        output_images.mkdir(parents=True, exist_ok=True)

        # Create COCO structure
        coco_data = self.create_coco_structure()

        # Statistics
        stats = {
            'total_images': 0,
            'line_charts': 0,
            'total_lines': 0,
            'skipped': 0,
            'images_with_lines': {}
        }

        # Collect all image-annotation pairs
        data_pairs = []
        for img_dir, ann_dir in zip(sorted(image_dirs), sorted(annotation_dirs)):
            for ext in ['*.png', '*.jpg', '*.jpeg']:
                for img_path in img_dir.glob(ext):
                    ann_path = ann_dir / f"{img_path.stem}.json"
                    if ann_path.exists():
                        data_pairs.append((img_path, ann_path))

        print(f"\nProcessing {len(data_pairs)} images from {split_name}...")

        image_id = 1
        annotation_id = 1

        for img_path, ann_path in tqdm(data_pairs, desc=f"Converting {split_name}"):
            try:
                stats['total_images'] += 1

                # Load annotation
                with open(ann_path, 'r', encoding='utf-8') as f:
                    ann_data = json.load(f)

                # Extract lines
                lines = self.extract_lines_from_annotation(ann_data)

                if lines is None:
                    stats['skipped'] += 1
                    continue

                stats['line_charts'] += 1

                # Load image to get dimensions
                img = cv2.imread(str(img_path))
                if img is None:
                    stats['skipped'] += 1
                    continue

                height, width = img.shape[:2]

                # Copy image to output directory
                output_img_path = output_images / img_path.name
                shutil.copy2(img_path, output_img_path)

                # Add image to COCO
                coco_data['images'].append({
                    'id': image_id,
                    'file_name': img_path.name,
                    'width': width,
                    'height': height,
                    'license': 1,
                    'date_captured': ""
                })

                # Process each line as a separate instance
                num_lines_added = 0
                for idx, line_points in enumerate(lines[:self.max_lines]):
                    # Convert to mask
                    mask = self.points_to_segmentation_mask(line_points, (height, width))

                    # Calculate area
                    area = int(np.sum(mask > 0))

                    if area == 0:
                        continue

                    # Calculate bbox
                    bbox = self.calculate_bbox(mask)

                    # Convert to segmentation format
                    if use_rle:
                        segmentation = self.mask_to_rle(mask)
                    else:
                        segmentation = self.mask_to_polygon(mask)
                        if not segmentation:
                            continue

                    # Add annotation
                    coco_data['annotations'].append({
                        'id': annotation_id,
                        'image_id': image_id,
                        'category_id': 1,
                        'segmentation': segmentation,
                        'area': area,
                        'bbox': bbox,
                        'iscrowd': 0
                    })

                    annotation_id += 1
                    num_lines_added += 1
                    stats['total_lines'] += 1

                if num_lines_added > 0:
                    stats['images_with_lines'][num_lines_added] = \
                        stats['images_with_lines'].get(num_lines_added, 0) + 1

                image_id += 1

            except Exception as e:
                print(f"\nError processing {img_path.name}: {e}")
                stats['skipped'] += 1

        # Save COCO annotation file
        ann_file = output_split / '_annotations.coco.json'
        with open(ann_file, 'w') as f:
            json.dump(coco_data, f, indent=2)

        # Print statistics
        print(f"\n{split_name} conversion complete:")
        print(f"  Total images: {stats['total_images']}")
        print(f"  Line charts: {stats['line_charts']}")
        print(f"  Total line instances: {stats['total_lines']}")
        print(f"  Skipped: {stats['skipped']}")
        print(f"  Distribution: {stats['images_with_lines']}")
        print(f"  Annotation file: {ann_file}")

        return stats

    def convert_dataset(self, icpr_root, output_root, splits=['Train', 'Test'], use_rle=False):
        """
        Convert entire ICPR2022 dataset to COCO format

        Args:
            icpr_root: Path to ICPR2022 dataset root
            output_root: Output directory for COCO format
            splits: List of splits to convert (e.g., ['Train', 'Test'])
            use_rle: If True, use RLE encoding; if False, use polygon format
        """
        all_stats = {}

        for split in splits:
            print(f"\n{'='*60}")
            print(f"Converting {split} split")
            print(f"{'='*60}")

            stats = self.convert_split(icpr_root, split, output_root, use_rle)
            if stats:
                all_stats[split] = stats

        # Save overall statistics
        output_root = Path(output_root)
        stats_file = output_root / 'conversion_stats.json'
        with open(stats_file, 'w') as f:
            json.dump(all_stats, f, indent=2)

        print(f"\n{'='*60}")
        print("Conversion complete!")
        print(f"Output directory: {output_root}")
        print(f"Statistics saved to: {stats_file}")
        print(f"{'='*60}")

        return all_stats


def main():
    parser = argparse.ArgumentParser(
        description='Convert ICPR2022 dataset to COCO format for finetuning'
    )
    parser.add_argument('--icpr-root', type=str,
                       default='./Data/ICPR2022',
                       help='Path to ICPR2022 dataset root')
    parser.add_argument('--output-root', type=str,
                       default='./Data/ICPR2022_COCO',
                       help='Output directory for COCO format dataset')
    parser.add_argument('--splits', nargs='+', default=['Train', 'Test'],
                       help='Splits to convert (e.g., Train Test)')
    parser.add_argument('--max-lines', type=int, default=10,
                       help='Maximum number of lines per image')
    parser.add_argument('--line-thickness', type=int, default=2,
                       help='Thickness for line rendering')
    parser.add_argument('--use-rle', action='store_true',
                       help='Use RLE encoding instead of polygon format')
    parser.add_argument('--clean', action='store_true',
                       help='Remove output directory if it exists')

    args = parser.parse_args()

    output_path = Path(args.output_root)

    # Clean output directory if requested
    if args.clean and output_path.exists():
        print(f"Removing existing output directory: {output_path}")
        shutil.rmtree(output_path)

    # Create converter
    converter = ICPR2COCOConverter(
        max_lines=args.max_lines,
        line_thickness=args.line_thickness
    )

    # Convert dataset
    print(f"\n{'='*60}")
    print("ICPR2022 to COCO Converter")
    print(f"{'='*60}")
    print(f"Input: {args.icpr_root}")
    print(f"Output: {args.output_root}")
    print(f"Splits: {args.splits}")
    print(f"Max lines per image: {args.max_lines}")
    print(f"Line thickness: {args.line_thickness}")
    print(f"Segmentation format: {'RLE' if args.use_rle else 'Polygon'}")

    converter.convert_dataset(
        icpr_root=args.icpr_root,
        output_root=args.output_root,
        splits=args.splits,
        use_rle=args.use_rle
    )


if __name__ == "__main__":
    main()
