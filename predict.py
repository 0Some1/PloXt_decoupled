import torch
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path
import shutil

from model import UNet, AttentionUNet  # Your UNet model from model.py

# --- Model & Image Configuration ---
IMG_HEIGHT = 256
IMG_WIDTH = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# This must match the 'out_channels' your separator model was trained with
NUM_CLASSES = 10

# ==============================================================================
# --- USER CONFIGURATION: Set your paths here ---
# ==============================================================================
# Path to the first model that detects all lines (binary segmentation)
DETECTION_MODEL_PATH = "./checkpoints/best_model.pth"

# Path to the NEW 4-channel separator model trained on GT masks
SEPARATOR_MODEL_PATH = "./separator_checkpoints/best_model_4channel_gt.pth"

# Path to the chart image you want to test
INPUT_IMAGE_PATH = "Graph2.png"

# Directory where the final prediction image will be saved
OUTPUT_DIR = "./final_predictions"
# ==============================================================================


def predict_pipeline(
        detection_model,
        separator_model,
        image_path,
        output_dir,
        device,
        confidence_threshold=0.5,
        pixel_threshold=50
):
    """
    Runs the full two-stage prediction pipeline.
    """
    # --- Load and Preprocess Original Image ---
    try:
        original_image = cv2.imread(str(image_path))
        if original_image is None:
            raise FileNotFoundError(f"Could not read image at {image_path}")
        image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    transform = A.Compose([
        A.Resize(height=IMG_HEIGHT, width=IMG_WIDTH),
        A.Normalize(
            mean=[0.0, 0.0, 0.0],
            std=[1.0, 1.0, 1.0],
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ])

    augmented = transform(image=image_rgb)
    # This is the original 3-channel image tensor
    original_image_tensor = augmented['image'].unsqueeze(0).to(device)

    # --- STAGE 1: Run Detection Model ---
    print("Stage 1: Detecting all lines...")
    detection_model.eval()
    with torch.no_grad():
        binary_mask_logits = detection_model(original_image_tensor)
        binary_mask_probs = torch.sigmoid(binary_mask_logits)
        # This is the 1-channel PREDICTED binary mask tensor
        predicted_binary_mask_tensor = (binary_mask_probs > 0.5).float()

    # --- SAVE INTERMEDIATE RESULT (the predicted mask) ---
    intermediate_mask_np = predicted_binary_mask_tensor.squeeze().cpu().numpy()
    intermediate_mask_img = (intermediate_mask_np * 255).astype(np.uint8)
    intermediate_path = output_dir / "intermediate_binary_mask.png"
    cv2.imwrite(str(intermediate_path), intermediate_mask_img)
    print(f"   -> Intermediate binary mask saved.")

    # --- PREPARE INPUT FOR STAGE 2 ---
    # We use the original image and the PREDICTED mask from Stage 1
    separator_input_tensor = torch.cat((original_image_tensor, predicted_binary_mask_tensor), dim=1)
    print(f"   -> Created 4-channel input of shape: {separator_input_tensor.shape}")

    # --- STAGE 2: Run Separator Model ---
    print("Stage 2: Separating detected lines...")
    separator_model.eval()
    with torch.no_grad():
        # The separator model now takes the 4-channel tensor
        instance_logits = separator_model(separator_input_tensor)
        instance_probs = torch.sigmoid(instance_logits)  # Shape: [1, NUM_CLASSES, H, W]

    # --- STAGE 3: Post-process and Visualize ---
    print("Stage 3: Creating visualization...")
    lines_found = 0
    original_display = cv2.resize(original_image, (IMG_WIDTH, IMG_HEIGHT))
    composite_overlay = original_display.copy()

    # Generate a list of distinct BGR colors for visualizing each line
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255),
        (255, 0, 255), (255, 128, 0), (128, 0, 255), (0, 255, 128), (128, 128, 128)
    ]

    legend_info = []

    for i in range(NUM_CLASSES):
        # Get the mask for the current channel
        channel_mask_prob = instance_probs[0, i, :, :]
        # Threshold the probabilities to get a binary mask
        channel_mask_bin = (channel_mask_prob > confidence_threshold).cpu().numpy().astype(np.uint8)

        # Filter out small, noisy predictions
        if np.sum(channel_mask_bin) > pixel_threshold:
            lines_found += 1
            color = colors[i % len(colors)]

            # Save the individual binary mask for this line (0s and 255s)
            individual_mask_path = output_dir / f"separated_line_{lines_found}.png"
            cv2.imwrite(str(individual_mask_path), channel_mask_bin * 255)

            # Thicken the line for better visibility on the final overlay
            kernel = np.ones((3, 3), np.uint8)
            thick_mask = cv2.dilate(channel_mask_bin, kernel, iterations=1)

            # Store info needed to build the legend later
            legend_info.append({"index": lines_found, "color": color})

            # Create a colored mask for the current line using the thickened mask
            colored_line_mask = np.zeros_like(composite_overlay)
            colored_line_mask[thick_mask > 0] = color

            # Blend it onto the composite overlay
            composite_overlay = cv2.addWeighted(composite_overlay, 1.0, colored_line_mask, 0.7, 0)

    if lines_found > 0:
        # --- STAGE 4: Create Legend and Combine with Overlay ---
        legend_width = 180
        legend = np.full((IMG_HEIGHT, legend_width, 3), 255, dtype=np.uint8)  # White background
        cv2.putText(legend, "Detected Lines", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        for item in legend_info:
            line_index = item["index"]
            color_bgr = item["color"]

            y_pos = 25 + (line_index * 30)
            cv2.rectangle(legend, (15, y_pos - 15), (45, y_pos + 5), color_bgr, -1)
            cv2.putText(legend, f"Line {line_index}", (60, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Combine the overlay with the legend horizontally
        final_image_with_legend = cv2.hconcat([composite_overlay, legend])

        # Save the final image with the legend
        overlay_path = output_dir / "final_prediction_with_legend.png"
        cv2.imwrite(str(overlay_path), final_image_with_legend)

        print(f"\n✅ Success! Found and separated {lines_found} lines.")
        print(f"   - Intermediate mask saved to: {intermediate_path}")
        print(f"   - Individual line masks saved in: {output_dir}")
        print(f"   - Final overlay with legend saved to: {overlay_path}")
    else:
        print("\nNo lines found meeting the confidence and pixel thresholds.")


def main():
    """
    Main function to load models and run the prediction pipeline.
    """
    # Create a unique output directory for this prediction run
    output_path = Path(OUTPUT_DIR) / Path(INPUT_IMAGE_PATH).stem
    if output_path.exists():
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True)

    # --- Load Detection Model (Stage 1) ---
    print(f"Loading detection model from {DETECTION_MODEL_PATH}...")
    detection_model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    try:
        detection_model.load_state_dict(torch.load(DETECTION_MODEL_PATH, map_location=DEVICE))
    except Exception as e:
        print(f"Error loading detection model: {e}")
        return

    # --- Load Separator Model (Stage 2) ---
    print(f"Loading separator model from {SEPARATOR_MODEL_PATH}...")
    # *** KEY CHANGE: The separator model must have 4 input channels ***
    separator_model = AttentionUNet(in_channels=4, out_channels=NUM_CLASSES).to(DEVICE)
    try:
        separator_model.load_state_dict(torch.load(SEPARATOR_MODEL_PATH, map_location=DEVICE))
    except Exception as e:
        print(f"Error loading separator model: {e}")
        return

    # --- Run the full pipeline ---
    predict_pipeline(
        detection_model,
        separator_model,
        INPUT_IMAGE_PATH,
        output_path,
        DEVICE
    )


if __name__ == "__main__":
    main()