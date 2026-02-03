import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
import random
from tqdm import tqdm
import shutil
import yaml


class ICPRDataset:
    """
    A handler class for the ICPR 2022 Chart Understanding dataset.

    This class provides a clean interface to access training, validation,
    and test data, visualize annotations, and convert them to formats
    required by models like YOLO.

    Args:
        root_dir (str): The root directory of the ICPR2022 dataset.
    """
    # Class map for YOLO conversion. The order determines the class ID.
    CLASS_MAP = {'plot_area': 0, 'tick_label': 1, 'axis_title': 2}
    ROLE_COLORS = {
        'tick_label': (255, 100, 100),  # Light Red
        'axis_title': (255, 0, 0),  # Bright Red
        'unknown': (128, 128, 128)  # Gray
    }

    def __init__(self, root_dir: str):
        self.root_path = Path(root_dir)
        if not self.root_path.is_dir():
            raise FileNotFoundError(f"Root directory not found: {self.root_path}")

        # Define base paths for each split
        self.train_path = self.root_path / 'Train'
        self.val_path = self.root_path / 'Val'
        self.test_path = self.root_path / 'Test'

    def _get_data_pairs(self, image_dir: Path, annotation_dir: Path) -> list[tuple[Path, Path]]:
        """Helper function to find matching image and JSON annotation pairs."""
        pairs = []
        # Search for multiple common image extensions
        for extension in ['*.png', '*.jpg', '*.jpeg']:
            for img_path in image_dir.glob(extension):
                # Assumes annotation file has the same name but with a .json extension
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

    def get_val_data(self) -> list[tuple[Path, Path]]:
        """Returns a list of (image_path, annotation_path) tuples for the validation set."""
        # The validation set seems to be nested inside a 'Line' subdirectory
        image_dir = self.val_path / 'Line' / 'images'
        annotation_dir = self.val_path / 'Line' / 'annotations_JSON'
        if not (image_dir.is_dir() and annotation_dir.is_dir()):
            print(f"Warning: Validation directories not found in {self.val_path / 'Line'}")
            return []
        return self._get_data_pairs(image_dir, annotation_dir)

    def get_all_test_data(self) -> list[tuple[Path, Path]]:
        """
        Returns a list of (image_path, annotation_path) tuples for ALL test splits combined.
        """
        all_test_pairs = []
        for i in range(1, 6):
            split_str = f"split_{i}"
            image_dir = self.test_path / 'chart_images' / split_str / 'images'
            annotation_dir = self.test_path / 'final_full_GT' / split_str / 'annotations_JSON'

            if not (image_dir.is_dir() and annotation_dir.is_dir()):
                print(f"Warning: Test split {i} directories not found, skipping.")
                continue

            pairs = self._get_data_pairs(image_dir, annotation_dir)
            all_test_pairs.extend(pairs)
        return all_test_pairs

    @staticmethod
    def _convert_single_to_yolo(annotations: dict, img_width: int, img_height: int) -> str | None:
        """
        Converts a single ICPR JSON annotation object to a YOLO format string.
        A sample is kept if it has AT LEAST ONE valid annotation (either a plot_area
        or a text label). Returns None if the sample is empty of all valid labels.
        """
        yolo_lines = []

        # 1. Attempt to add the plot area from task4
        task4_output = (annotations.get('task4') or {}).get('output') or {}
        plot_bb = task4_output.get('_plot_bb')
        if plot_bb:
            x0, y0, w, h = plot_bb['x0'], plot_bb['y0'], plot_bb['width'], plot_bb['height']
            x_center = (x0 + w / 2) / img_width
            y_center = (y0 + h / 2) / img_height
            norm_w = w / img_width
            norm_h = h / img_height
            yolo_lines.append(
                f"{ICPRDataset.CLASS_MAP['plot_area']} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

        # 2. Attempt to add text blocks from task2/task3
        text_blocks = (annotations.get('task2') or {}).get('output', {}).get('text_blocks', [])
        text_roles_list = (annotations.get('task3') or {}).get('output', {}).get('text_roles', [])

        if text_blocks and text_roles_list:
            text_roles = {role['id']: role['role'] for role in text_roles_list}
            for block in text_blocks:
                role = text_roles.get(block['id'])
                if role not in ICPRDataset.CLASS_MAP:
                    continue

                poly = block['polygon']
                all_x = [poly[f'x{i}'] for i in range(4)]
                all_y = [poly[f'y{i}'] for i in range(4)]
                min_x, max_x = min(all_x), max(all_x)
                min_y, max_y = min(all_y), max(all_y)

                w, h = max_x - min_x, max_y - min_y
                x_center = (min_x + w / 2) / img_width
                y_center = (min_y + h / 2) / img_height
                norm_w = w / img_width
                norm_h = h / img_height

                class_id = ICPRDataset.CLASS_MAP[role]
                yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

        # 3. Final check: If after all attempts, we have no valid labels, skip the file.
        if not yolo_lines:
            return None

        return "\n".join(yolo_lines)

    def process_for_yolo(self, image_output_dir: Path, label_output_dir: Path, data_pairs: list[tuple[Path, Path]]):
        """
        Processes data pairs, copies images, and saves labels in YOLO format.
        """
        image_output_dir.mkdir(parents=True, exist_ok=True)
        label_output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Processing {len(data_pairs)} files...")
        print(f"  - Images will be saved to: {image_output_dir}")
        print(f"  - Labels will be saved to: {label_output_dir}")

        skipped_count = 0
        for img_path, ann_path in tqdm(data_pairs, desc="Creating YOLO data"):
            try:
                with open(ann_path, 'r', encoding='utf-8') as f:
                    annotations = json.load(f)

                image = cv2.imread(str(img_path))
                if image is None:
                    print(f"\nWarning: Could not read image {img_path}, skipping.")
                    skipped_count += 1
                    continue
                img_height, img_width, _ = image.shape

                yolo_str = self._convert_single_to_yolo(annotations, img_width, img_height)

                if yolo_str is None or not yolo_str.strip():
                    skipped_count += 1
                    continue

                # Save the YOLO annotation file
                output_label_file = label_output_dir / f"{img_path.stem}.txt"
                with open(output_label_file, 'w') as f:
                    f.write(yolo_str)

                # Copy the image file
                shutil.copy(img_path, image_output_dir / img_path.name)

            except Exception as e:
                print(f"\nError processing file {ann_path}: {e}")
                skipped_count += 1

        if skipped_count > 0:
            print(f"\nWarning: Skipped {skipped_count} files due to missing any valid annotations or other errors.")

    @staticmethod
    def generate_yolo_yaml(output_dir: Path, class_map: dict, has_test_set: bool = False):
        """Generates the data.yaml file for YOLOv8."""
        # The names should be a list of strings, ordered by class_id
        names = [name for name, _ in sorted(class_map.items(), key=lambda item: item[1])]

        # These paths are relative to the 'path' directory specified in the yaml
        yaml_content = {
            'path': str(output_dir.resolve()),  # Absolute path to dataset root
            'train': 'train/images',
            'val': 'test/images',
        }

        if has_test_set:
            yaml_content['test'] = 'test/images'

        yaml_content['names'] = names

        yaml_path = output_dir / 'data.yaml'
        with open(yaml_path, 'w') as f:
            # Use default_flow_style=False for a more readable block-style YAML
            yaml.dump(yaml_content, f, sort_keys=False, default_flow_style=False)
        print(f"Generated YOLOv8 YAML file at: {yaml_path}")

    @staticmethod
    def visualize_sample(image_path: Path, annotation_path: Path):
        """
        Loads a chart image and its annotations, and displays them visually.
        """
        # This method remains unchanged
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Error: Could not load image at {image_path}")
            return

        display_image = image.copy()

        with open(annotation_path, 'r', encoding='utf-8') as f:
            annotations = json.load(f)

        # Safely access all annotation components that might be null
        text_blocks = (annotations.get('task2') or {}).get('output', {}).get('text_blocks', [])
        text_roles_list = (annotations.get('task3') or {}).get('output', {}).get('text_roles', [])
        text_roles = {role['id']: role['role'] for role in text_roles_list}

        for block in text_blocks:
            poly = block.get('polygon', {})
            if not poly: continue
            pts = np.array([[poly[f'x{i}'], poly[f'y{i}']] for i in range(4)], np.int32)
            pts = pts.reshape((-1, 1, 2))

            role = text_roles.get(block.get('id'), 'unknown')
            color = ICPRDataset.ROLE_COLORS.get(role, (128, 128, 128))

            cv2.polylines(display_image, [pts], isClosed=True, color=color, thickness=1)
            cv2.putText(display_image, role, (pts[0][0][0], pts[0][0][1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        plot_bb = (annotations.get('task4') or {}).get('output', {}).get('_plot_bb')
        if plot_bb:
            x0, y0, w, h = plot_bb['x0'], plot_bb['y0'], plot_bb['width'], plot_bb['height']
            cv2.rectangle(display_image, (x0, y0), (x0 + w, y0 + h), (0, 255, 0), 2)
            cv2.putText(display_image, "Plot Area", (x0, y0 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        lines = (annotations.get('task6') or {}).get('output', {}).get('visual elements', {}).get('lines', [])
        for line in lines:
            pts = np.array([[int(p['x']), int(p['y'])] for p in line], np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(display_image, [pts], isClosed=False, color=(0, 0, 255), thickness=2)

        plt.figure(figsize=(12, 12))
        plt.imshow(cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB))
        plt.title(f"Visualized Annotations for: {image_path.name}")
        plt.axis('off')
        plt.show()
