# PloXt U-Net Quick Start Guide

Get your new U-Net model trained and deployed in minutes!

## TL;DR - Run Everything

```bash
cd D:/PloXt/ploXt_Unet

# Run the complete pipeline (this will take several hours)
python run_full_pipeline.py --device cuda
```

That's it! The script will:
1. Generate pseudo-labels from iter_3000.pth ✓
2. Train U-Net via knowledge distillation ✓
3. Prepare COCO fine-tuning data ✓
4. Fine-tune on real annotations ✓
5. Evaluate against iter_3000.pth ✓

## Step-by-Step (Manual Control)

If you prefer to run each step individually:

### 1. Generate Pseudo-Labels (30-60 minutes)

```bash
python generate_pseudo_labels.py --config D:/PloXt/model/km_swin_t_config.py --checkpoint D:/PloXt/model/iter_3000.pth --data-root D:/PloXt/ploXt_Unet/Data --output-root D:/PloXt/ploXt_Unet/DistillationData --device cuda
```

**What this does:** Uses iter_3000.pth to generate training labels for all your images

**Output:** `DistillationData/` folder with pseudo-labels

### 2. Train via Distillation (2-4 hours)

```bash
python train_distillation.py --data-root D:/PloXt/ploXt_Unet/DistillationData --checkpoint-dir D:/PloXt/ploXt_Unet/checkpoints/distillation --batch-size 8 --epochs 50 --device cuda
```

**What this does:** Trains U-Net to replicate iter_3000.pth predictions

**Output:** `checkpoints/distillation/best_model.pth`

**Monitor:** `tensorboard --logdir checkpoints/distillation/logs`

### 3. Prepare Fine-tuning Data (5-10 minutes)

```bash
python prepare_finetuning_data.py --coco-root D:/PloXt/ploXt_Unet/Data/dataset.v1i.coco-segmentation --output-dir D:/PloXt/ploXt_Unet/FineTuningData
```

**What this does:** Extracts ground truth annotations from COCO dataset

**Output:** `FineTuningData/` folder with real labels

### 4. Fine-tune (1-2 hours)

```bash
python train_finetuning.py --data-root D:/PloXt/ploXt_Unet/FineTuningData --checkpoint-dir D:/PloXt/ploXt_Unet/checkpoints/finetuned --pretrained D:/PloXt/ploXt_Unet/checkpoints/distillation/best_model.pth --batch-size 8 --epochs 30 --lr 1e-5 --device cuda
```

**What this does:** Fine-tunes on real COCO annotations

**Output:** `checkpoints/finetuned/ploxt_unet_final.pth`

**Monitor:** `tensorboard --logdir checkpoints/finetuned/logs`

### 5. Evaluate (5-10 minutes)

```bash
python evaluate_model.py \
    --unet-checkpoint D:/PloXt/ploXt_Unet/checkpoints/finetuned/ploxt_unet_final.pth \
    --device cuda
```

**What this does:** Compares U-Net with iter_3000.pth

**Output:** `evaluation_results.json` with metrics

## Test Your Model

```bash
python unet_infer.py --checkpoint checkpoints/finetuned/ploxt_unet_final.pth --image FineTuningData/test/images/PMC5551849___materials-10-00806-g006b_png.rf.e0a1f83c9fd261105201689e1b745dd5.jpg --output result.png
```

## Replace iter_3000.pth in Production

### Option 1: Direct Replacement

Update your inference code:

```python
# Old:
from model.infer import load_model, do_instance
model = load_model('D:/PloXt/model/km_swin_t_config.py',
                   'D:/PloXt/model/iter_3000.pth', 'cuda')

# New:
from ploXt_Unet.unet_infer import load_unet_model, do_instance_unet as do_instance
model = load_unet_model('D:/PloXt/ploXt_Unet/checkpoints/finetuned/ploxt_unet_final.pth',
                        'cuda')
```

### Option 2: Keep Both Models

Use U-Net as primary, fallback to iter_3000.pth:

```python
try:
    from ploXt_Unet.unet_infer import load_unet_model, do_instance_unet
    model = load_unet_model('checkpoints/finetuned/ploxt_unet_final.pth', 'cuda')
    masks, scores, labels = do_instance_unet(model, img, score_thr=0.5)
except:
    # Fallback to original model
    from model.infer import load_model, do_instance
    model = load_model(config, checkpoint, 'cuda')
    masks, scores, labels = do_instance(model, img, score_thr=0.3)
```

## Common Issues

### Out of Memory

Reduce batch size:
```bash
python train_distillation.py --batch-size 4
python train_finetuning.py --batch-size 4
```

### Training is Slow

Use CPU (slower but more stable):
```bash
python run_full_pipeline.py --device cpu --batch-size 2
```

### Resume Training

If training is interrupted:
```bash
python train_distillation.py \
    --resume checkpoints/distillation/latest_checkpoint.pth

python train_finetuning.py \
    --resume checkpoints/finetuned/latest_checkpoint.pth
```

### Skip Completed Steps

If you've already run some steps:
```bash
python run_full_pipeline.py \
    --skip-pseudo-labels \
    --skip-distillation \
    --device cuda
```

## Expected Performance

After training, you should see:

| Metric | iter_3000.pth | U-Net (Target) |
|--------|---------------|----------------|
| **Mean IoU** | ~0.75-0.85 | ~0.70-0.80 (similar) |
| **Precision** | ~0.80-0.90 | ~0.75-0.85 (similar) |
| **Recall** | ~0.75-0.85 | ~0.70-0.80 (similar) |
| **Inference Speed** | ~100-150ms | ~30-50ms (faster!) |
| **Model Size** | 569 MB | ~120 MB (smaller!) |

## Next Steps

1. **Test on your own images** - Try the model on various plot types
2. **Integrate into pipeline** - Replace iter_3000.pth in your production code
3. **Monitor performance** - Compare results with original model
4. **Iterate if needed** - Fine-tune hyperparameters or retrain

## Getting Help

- **Check logs:** Look in `checkpoints/*/logs/` for TensorBoard logs
- **Review metrics:** Check `evaluation_results.json` for detailed comparisons
- **Read documentation:** See `README_NEW_APPROACH.md` for comprehensive docs

## System Requirements

- **GPU:** NVIDIA GPU with 8GB+ VRAM (recommended)
- **RAM:** 16GB+ system RAM
- **Storage:** 50GB+ free space for datasets and checkpoints
- **Time:** 4-8 hours for complete pipeline (depending on hardware)

---

**Pro Tip:** Start with a small test run on just the COCO dataset to verify everything works, then run the full pipeline:

```bash
# Test run (faster)
python run_full_pipeline.py \
    --distillation-epochs 5 \
    --finetuning-epochs 5 \
    --device cuda

# Full training (when ready)
python run_full_pipeline.py \
    --distillation-epochs 50 \
    --finetuning-epochs 30 \
    --device cuda
```
