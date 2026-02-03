"""
Complete Pipeline: Convert ICPR2022 to COCO and Combine with Existing Data
This script automates the entire process of converting ICPR2022 and combining datasets
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(cmd, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}")
    print()

    result = subprocess.run(cmd, capture_output=False, text=True)

    if result.returncode != 0:
        print(f"\nError: {description} failed with return code {result.returncode}")
        sys.exit(1)

    print(f"\n✓ {description} completed successfully")


def main():
    parser = argparse.ArgumentParser(
        description='Complete pipeline to convert ICPR2022 to COCO and prepare combined finetuning data'
    )

    # Input paths
    parser.add_argument('--icpr-root', type=str,
                       default='./Data/ICPR2022',
                       help='Path to ICPR2022 dataset root')
    parser.add_argument('--original-coco', type=str,
                       default='./Data/dataset.v1i.coco-segmentation',
                       help='Path to original COCO dataset')

    # Output paths
    parser.add_argument('--icpr-coco-output', type=str,
                       default='./Data/ICPR2022_COCO',
                       help='Output directory for converted ICPR2022 COCO format')
    parser.add_argument('--combined-output', type=str,
                       default='./FineTuningData_Combined',
                       help='Output directory for combined finetuning dataset')

    # Conversion options
    parser.add_argument('--max-lines', type=int, default=10,
                       help='Maximum number of lines per image')
    parser.add_argument('--line-thickness', type=int, default=2,
                       help='Thickness for line rendering in ICPR conversion')
    parser.add_argument('--use-rle', action='store_true',
                       help='Use RLE encoding instead of polygon format')

    # Dataset combination options
    parser.add_argument('--icpr-train-to', type=str, default='train',
                       choices=['train', 'valid', 'test'],
                       help='Which split to add ICPR Train data to')
    parser.add_argument('--icpr-test-to', type=str, default='valid',
                       choices=['train', 'valid', 'test'],
                       help='Which split to add ICPR Test data to')

    # Pipeline control
    parser.add_argument('--skip-conversion', action='store_true',
                       help='Skip ICPR to COCO conversion (use existing)')
    parser.add_argument('--conversion-only', action='store_true',
                       help='Only convert ICPR to COCO, skip combining datasets')
    parser.add_argument('--clean', action='store_true',
                       help='Clean output directories before processing')

    args = parser.parse_args()

    print("="*60)
    print("ICPR2022 to COCO Conversion Pipeline")
    print("="*60)
    print(f"ICPR2022 root: {args.icpr_root}")
    print(f"Original COCO: {args.original_coco}")
    print(f"ICPR COCO output: {args.icpr_coco_output}")
    print(f"Combined output: {args.combined_output}")
    print()

    # Step 1: Convert ICPR2022 to COCO format
    if not args.skip_conversion:
        convert_cmd = [
            sys.executable,
            'convert_icpr_to_coco.py',
            '--icpr-root', args.icpr_root,
            '--output-root', args.icpr_coco_output,
            '--max-lines', str(args.max_lines),
            '--line-thickness', str(args.line_thickness)
        ]

        if args.use_rle:
            convert_cmd.append('--use-rle')

        if args.clean:
            convert_cmd.append('--clean')

        run_command(convert_cmd, "Step 1: Converting ICPR2022 to COCO format")
    else:
        print("\n⊙ Skipping ICPR2022 conversion (using existing data)")

    # Check if conversion output exists
    if not Path(args.icpr_coco_output).exists():
        print(f"\nError: ICPR COCO output not found at {args.icpr_coco_output}")
        print("Please run without --skip-conversion first")
        sys.exit(1)

    # Step 2: Combine datasets (unless conversion-only)
    if not args.conversion_only:
        combine_cmd = [
            sys.executable,
            'prepare_combined_finetuning_data.py',
            '--original-coco', args.original_coco,
            '--icpr-coco', args.icpr_coco_output,
            '--output-dir', args.combined_output,
            '--max-instances', str(args.max_lines),
            '--icpr-train-to', args.icpr_train_to,
            '--icpr-test-to', args.icpr_test_to
        ]

        if args.clean:
            combine_cmd.append('--clean')

        run_command(combine_cmd, "Step 2: Combining datasets for finetuning")
    else:
        print("\n⊙ Skipping dataset combination (conversion only)")

    # Final summary
    print("\n" + "="*60)
    print("Pipeline Complete!")
    print("="*60)

    if not args.conversion_only:
        print(f"\nYour combined finetuning dataset is ready at:")
        print(f"  {args.combined_output}")
        print(f"\nTo train with the combined dataset, run:")
        print(f"  python train_finetuning.py --data-root {args.combined_output}")
    else:
        print(f"\nICPR2022 COCO conversion complete at:")
        print(f"  {args.icpr_coco_output}")

    print("\n" + "="*60)


if __name__ == "__main__":
    main()
