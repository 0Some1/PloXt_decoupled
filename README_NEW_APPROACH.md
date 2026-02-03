# PloXt U-Net: Knowledge Distillation and Fine-tuning

A single-stage U-Net model for line instance segmentation in plot images, trained via knowledge distillation from iter_3000.pth and fine-tuned on real annotations.

## Overview

This implementation replaces the two-stage approach with a **single-stage multi-channel U-Net** that:
- Outputs 10 channels for up to 10 line instances
- First learns from iter_3000.pth (Mask2Former) via knowledge distillation
- Then fine-tunes on COCO ground truth annotations
- Provides a drop-in replacement for iter_3000.pth in the existing pipeline

## Architecture

### Multi-Channel U-Net
- **Input**: 512×512 RGB images
- **Output**: 10 channels (one per line instance)
- **Variants**:
  - Standard U-Net (64 base channels, ~31M parameters)
  - Attention U-Net (with attention gates for better feature selection)

## Training Pipeline

### Phase 1: Knowledge Distillation

Generate pseudo-labels from iter_3000.pth and train U-Net to mimic predictions.

```bash
# Step 1: Generate pseudo-labels from iter_3000.pth
python generate_pseudo_labels.py \
    --config D:/PloXt/model/km_swin_t_config.py \
    --checkpoint D:/PloXt/model/iter_3000.pth \
    --data-root D:/PloXt/ploXt_Unet/Data \
    --output-root D:/PloXt/ploXt_Unet/DistillationData \
    --device cuda \
    --max-instances 10 \
    --score-threshold 0.3

# Step 2: Train U-Net on pseudo-labels
python train_distillation.py \
    --data-root D:/PloXt/ploXt_Unet/DistillationData \
    --checkpoint-dir D:/PloXt/ploXt_Unet/checkpoints/distillation \
    --model unet \
    --batch-size 8 \
    --epochs 50 \
    --lr 1e-4 \
    --image-size 512 \
    --device cuda
```

**Expected Results:**
- Pseudo-labels generated for all images in COCO, GraphPlotDigitizer, and ICPR2022 datasets
- Trained model saved to `checkpoints/distillation/best_model.pth`
- TensorBoard logs in `checkpoints/distillation/logs`

### Phase 2: Fine-tuning on Real Annotations

Fine-tune the distilled model on COCO ground truth annotations.

```bash
# Step 1: Prepare fine-tuning data from COCO annotations
python prepare_finetuning_data.py \
    --coco-root D:/PloXt/ploXt_Unet/Data/dataset.v1i.coco-segmentation \
    --output-dir D:/PloXt/ploXt_Unet/FineTuningData \
    --max-instances 10 \
    --min-instances 1 \
    --splits train valid test

# Step 2: Fine-tune on real annotations
python train_finetuning.py \
    --data-root D:/PloXt/ploXt_Unet/FineTuningData \
    --checkpoint-dir D:/PloXt/ploXt_Unet/checkpoints/finetuned \
    --pretrained D:/PloXt/ploXt_Unet/checkpoints/distillation/best_model.pth \
    --model unet \
    --batch-size 8 \
    --epochs 30 \
    --lr 1e-5 \
    --device cuda
```

**Expected Results:**
- Fine-tuned model saved to `checkpoints/finetuned/best_model.pth`
- Final deployment model: `checkpoints/finetuned/ploxt_unet_final.pth`

## Evaluation

Compare the new U-Net model with iter_3000.pth:

```bash
python evaluate_model.py \
    --test-data D:/PloXt/ploXt_Unet/DistillationData/COCO/test \
    --mask2former-config D:/PloXt/model/km_swin_t_config.py \
    --mask2former-checkpoint D:/PloXt/model/iter_3000.pth \
    --unet-checkpoint D:/PloXt/ploXt_Unet/checkpoints/finetuned/ploxt_unet_final.pth \
    --output D:/PloXt/ploXt_Unet/evaluation_results.json \
    --device cuda
```

**Metrics Computed:**
- Precision, Recall, F1 Score
- Mean IoU (Intersection over Union)
- Per-image instance matching

## Inference

### Standalone Inference

```bash
python unet_infer.py \
    --checkpoint D:/PloXt/ploXt_Unet/checkpoints/finetuned/ploxt_unet_final.pth \
    --image path/to/your/image.png \
    --output output_visualization.png \
    --threshold 0.5 \
    --device cuda
```

### Integration with Existing Pipeline

Replace iter_3000.pth in the existing pipeline:

```python
# In model/infer.py or your inference script

# Old approach:
from model.infer import load_model, do_instance
model = load_model(config, checkpoint, device)
masks, scores, labels = do_instance(model, img, score_thr=0.3)

# New approach (drop-in replacement):
from ploXt_Unet.unet_infer import load_unet_model, do_instance_unet
model = load_unet_model(checkpoint_path, device)
masks, scores, labels = do_instance_unet(model, img, score_thr=0.5)
```

## Project Structure

```
ploXt_Unet/
├── multi_channel_unet.py          # U-Net architectures
├── distillation_dataset.py        # Dataset loaders
├── generate_pseudo_labels.py      # Phase 1: Generate pseudo-labels
├── train_distillation.py          # Phase 1: Knowledge distillation training
├── prepare_finetuning_data.py     # Phase 2: Prepare COCO annotations
├── train_finetuning.py            # Phase 2: Fine-tuning training
├── unet_infer.py                  # Inference script
├── evaluate_model.py              # Model comparison
└── README_NEW_APPROACH.md         # This file

Generated directories:
├── DistillationData/              # Pseudo-labels from iter_3000.pth
│   ├── COCO/
│   ├── GraphPlotDigitizer/
│   └── ICPR2022/
├── FineTuningData/                # COCO ground truth annotations
│   ├── train/
│   ├── valid/
│   └── test/
└── checkpoints/                   # Trained models
    ├── distillation/
    │   ├── best_model.pth
    │   └── logs/
    └── finetuned/
        ├── best_model.pth
        ├── ploxt_unet_final.pth
        └── logs/
```

## Key Improvements Over Previous Approach

| Aspect | Old Approach | New Approach |
|--------|--------------|--------------|
| **Architecture** | Two-stage (detect → separate) | Single-stage multi-channel U-Net |
| **Training** | Supervised only | Knowledge distillation + fine-tuning |
| **Data Utilization** | Limited to annotated data | All available images (via distillation) |
| **Inference Speed** | Two forward passes | Single forward pass |
| **Complexity** | Two models to maintain | One unified model |

## Monitoring Training

### TensorBoard

```bash
# For distillation training
tensorboard --logdir D:/PloXt/ploXt_Unet/checkpoints/distillation/logs

# For fine-tuning
tensorboard --logdir D:/PloXt/ploXt_Unet/checkpoints/finetuned/logs
```

### Key Metrics to Monitor

- **Loss**: Should decrease steadily
- **Mean IoU**: Should increase (target: >0.7 for distillation, >0.8 for fine-tuning)
- **Accuracy**: Pixel-wise accuracy on active channels

## Troubleshooting

### Out of Memory

Reduce batch size:
```bash
python train_distillation.py --batch-size 4
```

### Slow Training

- Use fewer workers: `--num-workers 2`
- Use smaller image size: `--image-size 256`
- Use CPU if GPU is unavailable: `--device cpu`

### Poor Performance

- Lower confidence threshold: `--score-threshold 0.2`
- Train for more epochs: `--epochs 100`
- Try attention U-Net: `--model attention_unet`

## Model Checkpoints

### Distillation Phase
- `best_model.pth`: Best model based on validation IoU
- `latest_checkpoint.pth`: Latest training state (for resuming)
- `checkpoint_epoch_X.pth`: Checkpoints every 5 epochs

### Fine-tuning Phase
- `best_model.pth`: Best fine-tuned model
- `ploxt_unet_final.pth`: Final deployment-ready model
- Compatible format for inference integration

## Next Steps

1. **Generate pseudo-labels** from iter_3000.pth
2. **Train via knowledge distillation** on all available data
3. **Prepare COCO fine-tuning data** from annotations
4. **Fine-tune** on real ground truth
5. **Evaluate** against iter_3000.pth
6. **Replace** iter_3000.pth in production pipeline

## Requirements

```
torch>=1.10.0
torchvision>=0.11.0
opencv-python>=4.5.0
numpy>=1.20.0
albumentations>=1.1.0
tensorboard>=2.7.0
tqdm>=4.62.0
scipy>=1.7.0
pycocotools>=2.0.0
mmdet (for iter_3000.pth inference)
```

## License

This implementation is part of the PloXt project.

## Contact

For questions or issues, please refer to the main PloXt project documentation.
