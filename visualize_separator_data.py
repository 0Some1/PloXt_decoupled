# C:/Users/mghalaya/ploXt_Unet/visualize_separator_data.py
import cv2
import numpy as np
import argparse
from pathlib import Path
import random
import shutil
from tqdm import tqdm


def visualize_sample(image_path: Path, mask_path: Path, output_path: Path):
    """
    Creates and saves a visualization for a single sample from the rich_input_dataset.

    The final image shows the Distance Transform on the left and the colored
    ground truth instance mask overlaid on the original image on the right.
    """
    # 1. Load the 5-channel rich input tensor (.npy file)
    try:
        rich_input_tensor = np.load(image_path)
    except FileNotFoundError:
        print(f"Warning: Could not load rich input {image_path}. Skipping.")
        return

    # --- PREPARE LEFT PANEL: DISTANCE TRANSFORM ---
    # a. Extract the Distance Transform component (channel 4)
    dist_transform_channel = rich_input_tensor[:, :, 4].astype(np.uint8)
    # b. Convert the single-channel grayscale image to a 3-channel BGR image for display
    left_panel_viz = cv2.cvtColor(dist_transform_channel, cv2.COLOR_GRAY2BGR)


    # --- PREPARE RIGHT PANEL: GROUND TRUTH OVERLAY ---
    # a. Extract the RGB component for the base image (channels 1, 2, 3)
    rgb_base_image = rich_input_tensor[:, :, 1:4].astype(np.uint8)
    right_panel_viz = rgb_base_image.copy()

    # b. Load the ground truth multi-channel instance mask (.npy file)
    try:
        gt_instance_mask = np.load(mask_path)
    except FileNotFoundError:
        print(f"Warning: Could not find ground truth mask {mask_path}. Skipping.")
        return

    # c. Create a colored visualization from the ground truth instance mask
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255),
        (255, 0, 255), (255, 128, 0), (128, 0, 255), (0, 255, 128), (128, 128, 128)
    ]

    num_channels = gt_instance_mask.shape[2]
    for i in range(num_channels):
        channel_mask = gt_instance_mask[:, :, i]
        if np.any(channel_mask):
            color = colors[i % len(colors)]
            colored_line_mask = np.zeros_like(right_panel_viz)
            colored_line_mask[channel_mask > 0] = color
            right_panel_viz = cv2.addWeighted(right_panel_viz, 1.0, colored_line_mask, 0.7, 0)

    # 4. Add text labels to the visualizations for clarity
    # Use a bright color for the text on the potentially dark distance transform
    cv2.putText(left_panel_viz, "Input (Distance Transform)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(right_panel_viz, "Ground Truth (Overlay)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # 5. Combine the two images side-by-side
    combined_viz = cv2.hconcat([left_panel_viz, right_panel_viz])

    # 6. Save the final visualization
    cv2.imwrite(str(output_path), combined_viz)


def main():
    parser = argparse.ArgumentParser(
        description="Visualize samples from the rich_input_dataset for debugging."
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="./Data/rich_input_dataset/train",  # Point to the new dataset
        help="Path to the rich input dataset directory (e.g., the 'train' or 'test' subfolder)."
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=10,
        help="Number of random samples to visualize."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./debug_visualizations_rich",  # Use a new folder
        help="Directory to save the output visualization images."
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset_dir)
    output_path = Path(args.output_dir)

    # Clean and create the output directory
    if output_path.exists():
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True)

    images_dir = dataset_path / "images"
    masks_dir = dataset_path / "masks"

    if not images_dir.is_dir() or not masks_dir.is_dir():
        print(f"Error: 'images' or 'masks' folder not found in {dataset_path}")
        return

    # Get a list of all input .npy files
    all_images = list(images_dir.glob("*.npy"))
    if not all_images:
        print(f"Error: No .npy files found in {images_dir}")
        return

    # Select random samples
    num_to_visualize = min(args.num_samples, len(all_images))
    selected_samples = random.sample(all_images, num_to_visualize)

    print(f"Visualizing {num_to_visualize} random samples from {dataset_path}...")

    for i, image_file in enumerate(tqdm(selected_samples, desc="Generating visualizations")):
        # The ground truth mask has a specific naming convention
        mask_file = masks_dir / f"{image_file.stem}_mask.npy"

        # Define the output filename, changing extension to .png
        output_file = output_path / f"visualization_{i}_{image_file.stem}.png"

        visualize_sample(image_file, mask_file, output_file)

    print(f"\n✅ Visualization complete. Check the '{output_path}' directory.")


if __name__ == "__main__":
    main()