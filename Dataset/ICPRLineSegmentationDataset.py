# C:/Users/mghalaya/ploXt_Unet/Dataset/ICPRLineSegmentationDataset.py
import json
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil

class ICPRLineSegmentationDataset:
    """
    A handler class to prepare the ICPR 2022 dataset for line segmentation.

    This class filters for line charts, extracts data line annotations,
    generates binary segmentation masks, and saves the processed data in a
    U-Net-friendly format (images and corresponding masks in separate folders).
    """

    def __init__(self, root_dir: str, output_dir: str):
        """
        Initializes the dataset handler.

        Args:
            root_dir (str): Path to the root directory of the raw ICPR dataset.
            output_dir (str): Path to the directory where processed data will be saved.
        """
        self.root_path = Path(root_dir)
        if not self.root_path.is_dir():
            raise FileNotFoundError(f"Root directory not found: {self.root_path}")

        # Define base paths for raw data splits
        self.train_path = self.root_path / 'Train'
        self.test_path = self.root_path / 'Test'

        # Define output paths for processed data
        self.output_path = Path(output_dir)
        self.processed_train_images = self.output_path / 'train' / 'images'
        self.processed_train_masks = self.output_path / 'train' / 'masks'
        self.processed_test_images = self.output_path / 'test' / 'images'
        self.processed_test_masks = self.output_path / 'test' / 'masks'

    def _get_data_pairs(self, image_dir: Path, annotation_dir: Path) -> list[tuple[Path, Path]]:
        """Helper function to find matching image and JSON annotation pairs."""
        pairs = []
        for extension in ['*.png', '*.jpg', '*.jpeg']:
            for img_path in image_dir.glob(extension):
                ann_path = annotation_dir / f"{img_path.stem}.json"
                if ann_path.exists():
                    pairs.append((img_path, ann_path))
        return pairs

    def get_train_data(self) -> list[tuple[Path, Path]]:
        """Returns a list of (image_path, annotation_path) tuples for the training set."""
        image_dir = self.train_path / 'images'
        annotation_dir = self.train_path / 'annotations_JSON'
        if not (image_dir.is_dir() and annotation_dir.is_dir()):
            print(f"Warning: Training directories not found in {self.train_path}")
            return []
        return self._get_data_pairs(image_dir, annotation_dir)

    def get_all_test_data(self) -> list[tuple[Path, Path]]:
        """Returns a list of (image_path, annotation_path) tuples for ALL test splits combined."""
        all_test_pairs = []
        for i in range(1, 6):
            split_str = f"split_{i}"
            image_dir = self.test_path / 'chart_images' / split_str / 'images'
            annotation_dir = self.test_path / 'final_full_GT' / split_str / 'annotations_JSON'
            if not (image_dir.is_dir() and annotation_dir.is_dir()):
                print(f"Warning: Test split {i} directories not found, skipping.")
                continue
            all_test_pairs.extend(self._get_data_pairs(image_dir, annotation_dir))
        return all_test_pairs

    def _create_line_mask(self, ann_data: dict, image_shape: tuple[int, int]) -> np.ndarray | None:
        """
        Creates a binary segmentation mask from line annotations if the chart is a line chart.
        This version is more robust to handle inconsistencies in the annotation files.

        Args:
            ann_data: The loaded JSON annotation data for a single image.
            image_shape: The (height, width) of the corresponding image.

        Returns:
            A numpy array representing the binary mask, or None if it's not a valid line chart
            with line annotations.
        """
        # --- Safely check for chart type ---
        # The 'or {}' handles cases where a key exists but its value is null in the JSON.
        task1 = ann_data.get('task1') or {}
        task1_output = task1.get('output') or {}
        is_line_chart = task1_output.get('chart_type') == 'line'

        # --- Safely extract line data ---
        task6 = ann_data.get('task6') or {}
        task6_output = task6.get('output') or {}
        visual_elements = task6_output.get('visual elements') or {}
        lines = visual_elements.get('lines', [])

        # If it's not a line chart or has no line data, skip it.
        if not is_line_chart or not lines:
            return None

        mask = np.zeros(image_shape, dtype=np.uint8)
        for line_points in lines:
            # Add extra checks for malformed line data
            if not line_points or not isinstance(line_points, list):
                continue

            # Filter out any potential malformed points in the list
            valid_points = [p for p in line_points if isinstance(p, dict) and 'x' in p and 'y' in p]
            if len(valid_points) < 2:  # A line needs at least 2 points to be drawn
                continue

            # Convert list of dicts to a numpy array of points
            points = np.array([[round(p['x']), round(p['y'])] for p in valid_points], dtype=np.int32)

            # Draw the polyline on the mask. isClosed=False for lines.
            cv2.polylines(mask, [points], isClosed=False, color=255, thickness=2)

        # Only return a mask if something was actually drawn
        if np.any(mask):
            return mask
        return None

    def _process_split(self, data_pairs: list[tuple[Path, Path]], out_img_dir: Path, out_mask_dir: Path):
        """Helper to process a list of (image, annotation) pairs and save the results."""
        count = 0
        for img_path, ann_path in tqdm(data_pairs, desc=f"Processing {out_img_dir.parent.name} split"):
            try:
                with open(ann_path, 'r', encoding='utf-8') as f:
                    ann_data = json.load(f)

                image = cv2.imread(str(img_path))
                if image is None:
                    print(f"Warning: Could not read image {img_path}, skipping.")
                    continue

                mask = self._create_line_mask(ann_data, image.shape[:2])

                if mask is not None:
                    new_img_path = out_img_dir / img_path.name
                    mask_name = f"{img_path.stem}_mask.png"
                    new_mask_path = out_mask_dir / mask_name

                    shutil.copy(img_path, new_img_path)
                    cv2.imwrite(str(new_mask_path), mask)
                    count += 1
            except Exception as e:
                print(f"\nError processing {img_path.name}: {e}")

        print(f"Successfully processed and saved {count} image-mask pairs for the {out_img_dir.parent.name} split.")

    def prepare_dataset(self):
        """
        Runs the full pre-processing pipeline:
        1. Creates output directories.
        2. Processes training data.
        3. Processes testing data.
        """
        print(f"Preparing dataset. Output will be saved to: {self.output_path}\n")
        # Create output directories
        self.processed_train_images.mkdir(parents=True, exist_ok=True)
        self.processed_train_masks.mkdir(parents=True, exist_ok=True)
        self.processed_test_images.mkdir(parents=True, exist_ok=True)
        self.processed_test_masks.mkdir(parents=True, exist_ok=True)

        print("--- Processing Training Data ---")
        train_pairs = self.get_train_data()
        self._process_split(train_pairs, self.processed_train_images, self.processed_train_masks)

        print("\n--- Processing Testing Data ---")
        test_pairs = self.get_all_test_data()
        self._process_split(test_pairs, self.processed_test_images, self.processed_test_masks)

        print(f"\nDataset preparation complete!")
