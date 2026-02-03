# C:/Users/mghalaya/ploXt_Unet/prepare_separator_dataset.py
import cv2
import numpy as np
import argparse
from pathlib import Path
import shutil
from tqdm import tqdm
import json

# The maximum number of lines the separator model can distinguish.
# This will be the number of output channels for the new model.
MAX_LINES = 10


def _create_masks_from_annotation(ann_data: dict, image_shape: tuple[int, int]) -> tuple[
    np.ndarray | None, np.ndarray | None]:
    """
    Creates both a combined binary mask and a multi-channel instance mask from raw annotation data.

    Args:
        ann_data (dict): The loaded JSON annotation data.
        image_shape (tuple): The (height, width) of the source image.

    Returns:
        A tuple containing:
        - np.ndarray | None: The combined binary mask (for model input).
        - np.ndarray | None: The multi-channel instance mask (for ground truth).
        Returns (None, None) if the chart is not a valid line chart.
    """
    # --- Safely check for chart type ---
    task1 = ann_data.get('task1') or {}
    task1_output = task1.get('output') or {}
    is_line_chart = task1_output.get('chart_type') == 'line'

    # --- Safely extract line data ---
    task6 = ann_data.get('task6') or {}
    task6_output = task6.get('output') or {}
    visual_elements = task6_output.get('visual elements') or {}
    lines = visual_elements.get('lines', [])

    if not is_line_chart or not lines:
        return None, None

    # Create two empty masks
    combined_binary_mask = np.zeros(image_shape, dtype=np.uint8)
    instance_mask = np.zeros((*image_shape, MAX_LINES), dtype=np.uint8)

    lines_drawn = 0
    for line_points in lines:
        if lines_drawn >= MAX_LINES:
            print(f"Warning: Found more than {MAX_LINES} lines, capping at {MAX_LINES}.")
            break

        if not line_points or not isinstance(line_points, list):
            continue

        valid_points = [p for p in line_points if isinstance(p, dict) and 'x' in p and 'y' in p]
        if len(valid_points) < 2:
            continue

        points = np.array([[round(p['x']), round(p['y'])] for p in valid_points], dtype=np.int32)

        # Draw on the combined binary mask (this will be the model's input)
        cv2.polylines(combined_binary_mask, [points], isClosed=False, color=255, thickness=2)

        # --- FIX APPLIED HERE ---
        # Instead of drawing on a slice, create a temporary clean mask, draw on it,
        # and then assign it to the correct channel. This ensures memory compatibility.
        temp_channel_mask = np.zeros(image_shape, dtype=np.uint8)
        cv2.polylines(temp_channel_mask, [points], isClosed=False, color=255, thickness=2)
        instance_mask[:, :, lines_drawn] = temp_channel_mask
        # --- END FIX ---

        lines_drawn += 1

    if lines_drawn > 0:
        return combined_binary_mask, instance_mask

    return None, None


def create_separator_data(raw_data_dir: Path, dest_dir: Path, is_test_set: bool = False):
    """
    Processes a raw data split (train or test) to create the separator dataset.
    """
    # Define paths based on whether it's a train or test split
    if is_test_set:
        # For the test set, we need to glob through the sub-splits
        image_dirs = list(raw_data_dir.glob("chart_images/split_*/images"))
        annotation_dirs = list(raw_data_dir.glob("final_full_GT/split_*/annotations_JSON"))
    else:
        image_dirs = [raw_data_dir / "images"]
        annotation_dirs = [raw_data_dir / "annotations_JSON"]

    # The destination 'images' will store the combined binary masks
    dest_images_path = dest_dir / "images"
    dest_masks_path = dest_dir / "masks"
    dest_images_path.mkdir(parents=True, exist_ok=True)
    dest_masks_path.mkdir(parents=True, exist_ok=True)

    # Find all image/annotation pairs
    data_pairs = []
    for img_dir, ann_dir in zip(sorted(image_dirs), sorted(annotation_dirs)):
        if not (img_dir.is_dir() and ann_dir.is_dir()):
            print(f"Warning: Dirs not found, skipping: {img_dir} or {ann_dir}")
            continue
        for extension in ['*.png', '*.jpg', '*.jpeg']:
            for img_path in img_dir.glob(extension):
                ann_path = ann_dir / f"{img_path.stem}.json"
                if ann_path.exists():
                    data_pairs.append((img_path, ann_path))

    # Process each pair
    for img_path, ann_path in tqdm(data_pairs, desc=f"Processing {dest_dir.name}"):
        try:
            with open(ann_path, 'r', encoding='utf-8') as f:
                ann_data = json.load(f)

            # We only need the image shape, not the full image content
            image_info = cv2.imread(str(img_path))
            if image_info is None: continue
            h, w, _ = image_info.shape

            binary_mask, instance_mask = _create_masks_from_annotation(ann_data, (h, w))

            if binary_mask is not None and instance_mask is not None:
                # The file name for the input mask will be based on the original image name
                input_mask_name = f"{img_path.stem}_mask.png"
                gt_mask_name = f"{img_path.stem}_mask.npy"

                # Save the binary mask (model input)
                cv2.imwrite(str(dest_images_path / input_mask_name), binary_mask)
                # Save the instance mask (ground truth)
                np.save(str(dest_masks_path / gt_mask_name), instance_mask)

        except Exception as e:
            print(f"\nError processing {img_path.name}: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare a dataset for training a line separator model directly from raw ICPR data."
    )
    parser.add_argument(
        "--raw_data_dir", type=str, default="./Data/ICPR2022",
        help="Path to the root directory of the raw ICPR dataset (e.g., containing 'Train' and 'Test' folders)."
    )
    parser.add_argument(
        "--dest_dir", type=str, default="./Data/rich_input_dataset",
        help="Directory to save the new separator dataset."
    )
    args = parser.parse_args()

    raw_path = Path(args.raw_data_dir)
    dest_path = Path(args.dest_dir)

    if dest_path.exists():
        print(f"Destination directory {dest_path} exists. Removing it.")
        shutil.rmtree(dest_path)

    print("--- Preparing Line Separator Dataset ---")
    # Process training data
    create_separator_data(raw_path / "Train", dest_path / "train")
    # Process testing data
    create_separator_data(raw_path / "Test", dest_path / "test", is_test_set=True)

    print(f"\n✅ Separator dataset preparation complete. Saved to: {dest_path}")


if __name__ == "__main__":
    main()