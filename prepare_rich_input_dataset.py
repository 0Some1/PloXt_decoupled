# C:/Users/mghalaya/ploXt_Unet/prepare_rich_input_dataset.py
import cv2
import numpy as np
import argparse
from pathlib import Path
import shutil
from tqdm import tqdm
import json

# --- Configuration ---
MAX_LINES = 10
IMG_HEIGHT = 256
IMG_WIDTH = 256


def _create_masks_from_annotation(ann_data: dict, image_shape: tuple[int, int]) -> tuple[
    np.ndarray | None, np.ndarray | None]:
    """Creates a combined binary mask and a multi-channel instance mask."""
    task1 = ann_data.get('task1') or {}
    task1_output = task1.get('output') or {}
    is_line_chart = task1_output.get('chart_type') == 'line'

    task6 = ann_data.get('task6') or {}
    task6_output = task6.get('output') or {}
    visual_elements = task6_output.get('visual elements') or {}
    lines = visual_elements.get('lines', [])

    if not is_line_chart or not lines:
        return None, None

    binary_mask = np.zeros(image_shape, dtype=np.uint8)
    instance_mask = np.zeros((*image_shape, MAX_LINES), dtype=np.uint8)

    lines_drawn = 0
    for line_points in lines:
        if lines_drawn >= MAX_LINES: break
        if not line_points or not isinstance(line_points, list): continue

        valid_points = [p for p in line_points if isinstance(p, dict) and 'x' in p and 'y' in p]
        if len(valid_points) < 2: continue

        points = np.array([[round(p['x']), round(p['y'])] for p in valid_points], dtype=np.int32)

        # Draw on binary mask
        cv2.polylines(binary_mask, [points], isClosed=False, color=255, thickness=2)

        # Draw on its own instance channel
        temp_channel_mask = np.zeros(image_shape, dtype=np.uint8)
        cv2.polylines(temp_channel_mask, [points], isClosed=False, color=255, thickness=2)
        instance_mask[:, :, lines_drawn] = temp_channel_mask
        lines_drawn += 1

    return (binary_mask, instance_mask) if lines_drawn > 0 else (None, None)


def create_rich_input_data(raw_data_dir: Path, dest_dir: Path, is_test_set: bool = False):
    """Processes raw data to create the rich, multi-channel input dataset."""
    image_dirs = list(raw_data_dir.glob("**/images"))
    annotation_dirs = list(raw_data_dir.glob("**/annotations_JSON"))

    dest_images_path = dest_dir / "images"
    dest_masks_path = dest_dir / "masks"
    dest_images_path.mkdir(parents=True, exist_ok=True)
    dest_masks_path.mkdir(parents=True, exist_ok=True)

    data_pairs = []
    for img_dir, ann_dir in zip(sorted(image_dirs), sorted(annotation_dirs)):
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            for img_path in img_dir.glob(ext):
                ann_path = ann_dir / f"{img_path.stem}.json"
                if ann_path.exists():
                    data_pairs.append((img_path, ann_path))

    for img_path, ann_path in tqdm(data_pairs, desc=f"Processing {dest_dir.name}"):
        try:
            with open(ann_path, 'r', encoding='utf-8') as f:
                ann_data = json.load(f)

            original_image = cv2.imread(str(img_path))
            if original_image is None: continue
            h, w, _ = original_image.shape

            binary_mask, instance_mask = _create_masks_from_annotation(ann_data, (h, w))

            if binary_mask is not None:
                # 1. Resize all components to the standard model input size
                resized_rgb = cv2.resize(original_image, (IMG_WIDTH, IMG_HEIGHT))
                resized_binary_mask = cv2.resize(binary_mask, (IMG_WIDTH, IMG_HEIGHT))
                resized_instance_mask = cv2.resize(instance_mask, (IMG_WIDTH, IMG_HEIGHT),
                                                   interpolation=cv2.INTER_NEAREST)

                # 2. Calculate the Distance Transform on the resized binary mask
                dist_transform = cv2.distanceTransform(resized_binary_mask, cv2.DIST_L2, 5)
                cv2.normalize(dist_transform, dist_transform, 0, 255, cv2.NORM_MINMAX)
                dist_transform = dist_transform.astype(np.uint8)

                # 3. Prepare for concatenation (add channel axis to 2D arrays)
                binary_mask_ch = np.expand_dims(resized_binary_mask, axis=-1)
                dist_transform_ch = np.expand_dims(dist_transform, axis=-1)

                # 4. Concatenate into the final 5-channel input
                # (H, W, 1) + (H, W, 3) + (H, W, 1) -> (H, W, 5)
                rich_input_tensor = np.concatenate([binary_mask_ch, resized_rgb, dist_transform_ch], axis=-1)

                # 5. Save the rich input and the instance mask as .npy files
                input_name = dest_images_path / f"{img_path.stem}.npy"
                mask_name = dest_masks_path / f"{img_path.stem}_mask.npy"

                np.save(input_name, rich_input_tensor)
                np.save(mask_name, resized_instance_mask)

        except Exception as e:
            print(f"\nError processing {img_path.name}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Prepare a rich input dataset for the separator model.")
    parser.add_argument("--raw_data_dir", type=str, default="./Data/ICPR2022",
                        help="Path to the root of the raw ICPR dataset.")
    parser.add_argument("--dest_dir", type=str, default="./Data/rich_input_dataset",
                        help="Directory to save the new rich input dataset.")
    args = parser.parse_args()

    raw_path = Path(args.raw_data_dir)
    dest_path = Path(args.dest_dir)

    if dest_path.exists():
        shutil.rmtree(dest_path)

    print("--- Preparing Rich Input Separator Dataset ---")
    create_rich_input_data(raw_path / "Train", dest_path / "train")
    create_rich_input_data(raw_path / "Test", dest_path / "test", is_test_set=True)
    print(f"\n✅ Rich input dataset preparation complete. Saved to: {dest_path}")


if __name__ == "__main__":
    main()