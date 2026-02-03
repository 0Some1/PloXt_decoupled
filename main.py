# C:/Users/mghalaya/ploXt_Unet/main.py
import argparse
from Dataset.ICPRLineSegmentationDataset import ICPRLineSegmentationDataset

def main():
    """
    Main function to run the dataset preparation script.
    """
    parser = argparse.ArgumentParser(
        description="Prepare the ICPR dataset for line chart segmentation. "
                    "This script filters for line charts, generates masks for data lines, "
                    "and saves them in a U-Net friendly format."
    )
    parser.add_argument(
        '--root_dir',
        type=str,
        required=True,
        help="Path to the root directory of the raw ICPR dataset."
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./processed_dataset',
        help="Path to the directory where the processed images and masks will be saved."
    )
    args = parser.parse_args()

    # Instantiate the dataset preparer with the specified paths
    dataset_preparer = ICPRLineSegmentationDataset(
        root_dir=args.root_dir,
        output_dir=args.output_dir
    )

    # Run the full preparation process
    dataset_preparer.prepare_dataset()

if __name__ == '__main__':
    main()
