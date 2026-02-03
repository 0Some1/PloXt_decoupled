# ICPR2022 to COCO Conversion Guide

This guide explains how to convert the ICPR2022 dataset to COCO format and combine it with your existing COCO dataset for richer fine-tuning.

## Overview

Three new scripts have been created:

1. **`convert_icpr_to_coco.py`** - Converts ICPR2022 format to COCO format
2. **`prepare_combined_finetuning_data.py`** - Combines multiple COCO datasets
3. **`run_icpr_to_coco_pipeline.py`** - Automated pipeline for the entire process

## Quick Start

### Option 1: Automated Pipeline (Recommended)

Run the complete pipeline with one command:

```bash
python run_icpr_to_coco_pipeline.py --clean
```

This will:
1. Convert ICPR2022 to COCO format
2. Combine it with your existing COCO dataset
3. Create a ready-to-use finetuning dataset

### Option 2: Step-by-Step

#### Step 1: Convert ICPR2022 to COCO

```bash
python convert_icpr_to_coco.py \
    --icpr-root ./Data/ICPR2022 \
    --output-root ./Data/ICPR2022_COCO \
    --clean
```

#### Step 2: Combine Datasets

```bash
python prepare_combined_finetuning_data.py \
    --original-coco ./Data/dataset.v1i.coco-segmentation \
    --icpr-coco ./Data/ICPR2022_COCO \
    --output-dir ./FineTuningData_Combined \
    --clean
```

#### Step 3: Train with Combined Dataset

```bash
python train_finetuning.py --data-root ./FineTuningData_Combined
```

## Script Details

### 1. convert_icpr_to_coco.py

Converts ICPR2022 line chart annotations to COCO segmentation format.

**Key Features:**
- Extracts line instances from ICPR2022 JSON annotations
- Converts to COCO polygon or RLE format
- Maintains instance separation (up to max_lines per image)
- Filters only line charts (skips other chart types)

**Arguments:**
```bash
--icpr-root PATH          # Path to ICPR2022 dataset
--output-root PATH        # Output directory for COCO format
--splits [Train Test]     # Which splits to convert
--max-lines 10           # Max line instances per image
--line-thickness 2       # Line rendering thickness
--use-rle                # Use RLE instead of polygon format
--clean                  # Remove existing output directory
```

**Example:**
```bash
python convert_icpr_to_coco.py \
    --icpr-root ./Data/ICPR2022 \
    --output-root ./Data/ICPR2022_COCO \
    --max-lines 10 \
    --line-thickness 2
```

**Output Structure:**
```
ICPR2022_COCO/
├── train/
│   ├── images/          # Copied images
│   └── _annotations.coco.json
├── test/
│   ├── images/
│   └── _annotations.coco.json
└── conversion_stats.json
```

### 2. prepare_combined_finetuning_data.py

Combines multiple COCO datasets into a unified finetuning dataset.

**Key Features:**
- Merges multiple COCO sources
- Prevents filename conflicts with unique prefixes
- Generates multi-channel instance masks
- Flexible split mapping (e.g., ICPR Test → validation split)

**Arguments:**
```bash
--original-coco PATH      # Path to original COCO dataset
--icpr-coco PATH         # Path to converted ICPR COCO dataset
--output-dir PATH        # Output directory
--max-instances 10       # Max instances per image
--icpr-train-to train    # Where to add ICPR Train data
--icpr-test-to valid     # Where to add ICPR Test data
--clean                  # Remove existing output
```

**Example:**
```bash
python prepare_combined_finetuning_data.py 
    --original-coco ./Data/dataset.v1i.coco-segmentation 
    --icpr-coco ./Data/ICPR2022_COCO 
    --output-dir ./FineTuningData_Combined 
    --icpr-train-to train 
    --icpr-test-to valid
```

**Output Structure:**
```
FineTuningData_Combined/
├── train/
│   ├── images/
│   │   ├── original_coco_img1.jpg
│   │   └── icpr2022_img1.png
│   └── masks/
│       ├── original_coco_img1.npy
│       └── icpr2022_img1.npy
├── valid/
│   ├── images/
│   └── masks/
├── test/
│   ├── images/
│   └── masks/
└── combined_stats.json
```

### 3. run_icpr_to_coco_pipeline.py

Automated pipeline that runs both conversion and combination steps.

**Arguments:**
```bash
--icpr-root PATH         # ICPR2022 dataset path
--original-coco PATH     # Original COCO dataset path
--icpr-coco-output PATH  # Output for converted ICPR
--combined-output PATH   # Output for combined dataset
--skip-conversion        # Skip conversion, use existing
--conversion-only        # Only convert, don't combine
--clean                  # Clean output directories
```

**Example - Full Pipeline:**
```bash
python run_icpr_to_coco_pipeline.py --icpr-root ./Data/ICPR2022 --combined-output ./FineTuningData_Combined --clean
```

**Example - Conversion Only:**
```bash
python run_icpr_to_coco_pipeline.py \
    --icpr-root ./Data/ICPR2022 \
    --conversion-only \
    --clean
```

## Configuration Options

### Line Thickness

Controls how thick lines are rendered in segmentation masks:
- `--line-thickness 1`: Thin lines (more precise, less area)
- `--line-thickness 2`: Default (balanced)
- `--line-thickness 3`: Thick lines (easier to detect, more area)

### Segmentation Format

- **Polygon** (default): More compact, human-readable
- **RLE** (`--use-rle`): More efficient for complex shapes

### Split Mapping

Control where ICPR2022 data goes:
```bash
# Add ICPR Train to training set, ICPR Test to validation
--icpr-train-to train --icpr-test-to valid

# Add all ICPR data to training set
--icpr-train-to train --icpr-test-to train

# Use ICPR Test as test set
--icpr-train-to train --icpr-test-to test
```

## Training with Combined Dataset

Once you have the combined dataset, train your model:

```bash
python train_finetuning.py \
    --data-root ./FineTuningData_Combined \
    --pretrained ./checkpoints/distillation/best_model.pth \
    --batch-size 8 \
    --epochs 30 \
    --lr 1e-5
```

## Verification

Check the statistics files to verify your conversion:

```bash
# Check ICPR conversion stats
cat Data/ICPR2022_COCO/conversion_stats.json

# Check combined dataset stats
cat FineTuningData_Combined/combined_stats.json
```

## Troubleshooting

### No data found

**Problem:** "No data found" or "0 images processed"

**Solution:** Check your paths:
```bash
# Verify ICPR2022 structure
ls Data/ICPR2022/Train/images/
ls Data/ICPR2022/Train/annotations_JSON/

# Verify COCO structure
ls Data/dataset.v1i.coco-segmentation/train/
```

### File not found errors

**Problem:** Images or annotations not found

**Solution:** The scripts try multiple directory structures. Check that:
- Images are in `{split}/images/`
- Annotations are in `{split}/annotations_JSON/` (ICPR) or `{split}/_annotations.coco.json` (COCO)

### Memory issues

**Problem:** Out of memory during processing

**Solution:**
- Reduce `--max-lines` or `--max-instances`
- Process splits separately
- Use `--use-rle` for more efficient encoding

### Low conversion rate

**Problem:** Many images skipped during conversion

**Solution:** This is normal - only line charts with valid line annotations are included. Check:
```json
// In conversion_stats.json
{
  "Train": {
    "total_images": 1000,
    "line_charts": 400,  // Only 400 were line charts
    "skipped": 600       // 600 were other chart types or had issues
  }
}
```

## Expected Results

Typical conversion statistics:

```
ICPR2022 Train:
- Total images: ~1000
- Line charts: ~400-500 (only line charts are converted)
- Total line instances: ~1500-2000
- Avg lines per image: 3-4

Combined Dataset:
- Original COCO train: ~100-200 images
- ICPR2022 train: ~400-500 images
- Total training data: ~500-700 images
```

## Next Steps

After creating the combined dataset:

1. **Verify data quality:**
   ```bash
   python evaluate_model.py --data-root ./FineTuningData_Combined
   ```

2. **Train with combined data:**
   ```bash
   python train_finetuning.py --data-root ./FineTuningData_Combined
   ```

3. **Compare results:**
   - Train with original COCO only
   - Train with combined dataset
   - Compare IoU and accuracy metrics

## File Naming Convention

To prevent conflicts, files are prefixed with source names:

```
train/images/
├── original_coco_image1.jpg    # From original COCO
├── original_coco_image2.jpg
├── icpr2022_PMC123.png         # From ICPR2022
└── icpr2022_PMC456.png
```

## Notes

- Only line charts from ICPR2022 are converted (other chart types are skipped)
- Line instances are converted to segmentation masks
- Maximum 10 line instances per image (configurable)
- All images are validated before processing
- Statistics are saved for verification
