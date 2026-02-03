"""
Master Pipeline Script
Runs the complete training pipeline: pseudo-label generation → distillation → fine-tuning
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
import time


class PipelineRunner:
    """Run the complete training pipeline"""

    def __init__(self, args):
        self.args = args
        self.project_root = Path(__file__).parent

    def run_command(self, command, description):
        """Run a command and handle errors"""
        print(f"\n{'='*80}")
        print(f"STEP: {description}")
        print(f"{'='*80}")
        print(f"Command: {' '.join(command)}\n")

        start_time = time.time()

        try:
            result = subprocess.run(
                command,
                check=True,
                cwd=str(self.project_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )

            print(result.stdout)

            elapsed = time.time() - start_time
            print(f"\n✓ {description} completed in {elapsed:.2f} seconds")
            return True

        except subprocess.CalledProcessError as e:
            print(f"\n✗ {description} failed!")
            print(f"Error output:\n{e.stdout}")
            return False

    def step1_generate_pseudo_labels(self):
        """Step 1: Generate pseudo-labels from iter_3000.pth"""
        if self.args.skip_pseudo_labels:
            print("\nSkipping pseudo-label generation (--skip-pseudo-labels)")
            return True

        command = [
            sys.executable,
            'generate_pseudo_labels.py',
            '--config', self.args.mask2former_config,
            '--checkpoint', self.args.mask2former_checkpoint,
            '--data-root', self.args.data_root,
            '--output-root', self.args.distillation_data,
            '--device', self.args.device,
            '--max-instances', str(self.args.max_instances),
            '--score-threshold', str(self.args.teacher_threshold)
        ]

        return self.run_command(command, "Generate Pseudo-Labels")

    def step2_train_distillation(self):
        """Step 2: Train via knowledge distillation"""
        if self.args.skip_distillation:
            print("\nSkipping distillation training (--skip-distillation)")
            return True

        command = [
            sys.executable,
            'train_distillation.py',
            '--data-root', self.args.distillation_data,
            '--checkpoint-dir', str(Path(self.args.checkpoint_root) / 'distillation'),
            '--model', self.args.model,
            '--batch-size', str(self.args.batch_size),
            '--epochs', str(self.args.distillation_epochs),
            '--lr', str(self.args.distillation_lr),
            '--image-size', str(self.args.image_size),
            '--num-instances', str(self.args.max_instances),
            '--base-channels', str(self.args.base_channels),
            '--device', self.args.device,
            '--num-workers', str(self.args.num_workers)
        ]

        if self.args.resume_distillation:
            command.extend(['--resume', self.args.resume_distillation])

        return self.run_command(command, "Knowledge Distillation Training")

    def step3_prepare_finetuning_data(self):
        """Step 3: Prepare fine-tuning data from COCO annotations"""
        if self.args.skip_finetuning_prep:
            print("\nSkipping fine-tuning data preparation (--skip-finetuning-prep)")
            return True

        command = [
            sys.executable,
            'prepare_finetuning_data.py',
            '--coco-root', self.args.coco_root,
            '--output-dir', self.args.finetuning_data,
            '--max-instances', str(self.args.max_instances),
            '--min-instances', '1',
            '--splits', 'train', 'valid', 'test'
        ]

        return self.run_command(command, "Prepare Fine-tuning Data")

    def step4_train_finetuning(self):
        """Step 4: Fine-tune on real annotations"""
        if self.args.skip_finetuning:
            print("\nSkipping fine-tuning (--skip-finetuning)")
            return True

        # Path to pre-trained distilled model
        pretrained_path = Path(self.args.checkpoint_root) / 'distillation' / 'best_model.pth'

        if not pretrained_path.exists() and not self.args.skip_distillation:
            print(f"Warning: Pre-trained model not found at {pretrained_path}")
            print("Fine-tuning will start from scratch!")

        command = [
            sys.executable,
            'train_finetuning.py',
            '--data-root', self.args.finetuning_data,
            '--checkpoint-dir', str(Path(self.args.checkpoint_root) / 'finetuned'),
            '--pretrained', str(pretrained_path),
            '--model', self.args.model,
            '--batch-size', str(self.args.batch_size),
            '--epochs', str(self.args.finetuning_epochs),
            '--lr', str(self.args.finetuning_lr),
            '--image-size', str(self.args.image_size),
            '--num-instances', str(self.args.max_instances),
            '--base-channels', str(self.args.base_channels),
            '--device', self.args.device,
            '--num-workers', str(self.args.num_workers)
        ]

        if self.args.freeze_encoder:
            command.append('--freeze-encoder')

        if self.args.resume_finetuning:
            command.extend(['--resume', self.args.resume_finetuning])

        return self.run_command(command, "Fine-tuning Training")

    def step5_evaluate(self):
        """Step 5: Evaluate against iter_3000.pth"""
        if self.args.skip_evaluation:
            print("\nSkipping evaluation (--skip-evaluation)")
            return True

        unet_checkpoint = Path(self.args.checkpoint_root) / 'finetuned' / 'ploxt_unet_final.pth'

        if not unet_checkpoint.exists():
            print(f"Warning: U-Net checkpoint not found at {unet_checkpoint}")
            print("Using best_model.pth instead...")
            unet_checkpoint = Path(self.args.checkpoint_root) / 'finetuned' / 'best_model.pth'

        command = [
            sys.executable,
            'evaluate_model.py',
            '--test-data', self.args.test_data,
            '--mask2former-config', self.args.mask2former_config,
            '--mask2former-checkpoint', self.args.mask2former_checkpoint,
            '--unet-checkpoint', str(unet_checkpoint),
            '--output', str(Path(self.args.checkpoint_root) / 'evaluation_results.json'),
            '--iou-threshold', str(self.args.eval_iou_threshold),
            '--score-threshold', str(self.args.teacher_threshold),
            '--device', self.args.device
        ]

        return self.run_command(command, "Model Evaluation")

    def run(self):
        """Run the complete pipeline"""
        print(f"""
{'='*80}
PloXt U-Net Training Pipeline
{'='*80}

Configuration:
  Model: {self.args.model}
  Image Size: {self.args.image_size}
  Max Instances: {self.args.max_instances}
  Device: {self.args.device}

Pipeline Steps:
  1. Generate Pseudo-Labels {'[SKIP]' if self.args.skip_pseudo_labels else ''}
  2. Knowledge Distillation Training {'[SKIP]' if self.args.skip_distillation else ''}
  3. Prepare Fine-tuning Data {'[SKIP]' if self.args.skip_finetuning_prep else ''}
  4. Fine-tuning Training {'[SKIP]' if self.args.skip_finetuning else ''}
  5. Evaluation {'[SKIP]' if self.args.skip_evaluation else ''}

Output Directory: {self.args.checkpoint_root}
{'='*80}
""")

        start_time = time.time()

        # Run pipeline steps
        steps = [
            self.step1_generate_pseudo_labels,
            self.step2_train_distillation,
            self.step3_prepare_finetuning_data,
            self.step4_train_finetuning,
            self.step5_evaluate
        ]

        for i, step in enumerate(steps, 1):
            success = step()
            if not success and not self.args.continue_on_error:
                print(f"\n✗ Pipeline failed at step {i}")
                return False

        # Pipeline complete
        total_time = time.time() - start_time
        hours = int(total_time // 3600)
        minutes = int((total_time % 3600) // 60)

        print(f"""
{'='*80}
✓ PIPELINE COMPLETE!
{'='*80}

Total Time: {hours}h {minutes}m

Final Model: {Path(self.args.checkpoint_root) / 'finetuned' / 'ploxt_unet_final.pth'}

Next Steps:
  1. Review TensorBoard logs:
     tensorboard --logdir {self.args.checkpoint_root}

  2. Test inference:
     python unet_infer.py --checkpoint {Path(self.args.checkpoint_root) / 'finetuned' / 'ploxt_unet_final.pth'} --image your_image.png

  3. Replace iter_3000.pth in your pipeline with the new U-Net model

{'='*80}
""")

        return True


def main():
    parser = argparse.ArgumentParser(
        description='Run the complete PloXt U-Net training pipeline',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Paths
    parser.add_argument('--data-root', type=str,
                       default='D:/PloXt/ploXt_Unet/Data',
                       help='Root directory containing original datasets')
    parser.add_argument('--coco-root', type=str,
                       default='D:/PloXt/ploXt_Unet/Data/dataset.v1i.coco-segmentation',
                       help='COCO dataset root')
    parser.add_argument('--distillation-data', type=str,
                       default='D:/PloXt/ploXt_Unet/DistillationData',
                       help='Output directory for pseudo-labels')
    parser.add_argument('--finetuning-data', type=str,
                       default='D:/PloXt/ploXt_Unet/FineTuningData',
                       help='Output directory for fine-tuning data')
    parser.add_argument('--test-data', type=str,
                       default='D:/PloXt/ploXt_Unet/DistillationData/COCO/test',
                       help='Test data directory for evaluation')
    parser.add_argument('--checkpoint-root', type=str,
                       default='D:/PloXt/ploXt_Unet/checkpoints',
                       help='Root directory for checkpoints')

    # Teacher model (iter_3000.pth)
    parser.add_argument('--mask2former-config', type=str,
                       default='D:/PloXt/model/km_swin_t_config.py',
                       help='Mask2Former config path')
    parser.add_argument('--mask2former-checkpoint', type=str,
                       default='D:/PloXt/model/iter_3000.pth',
                       help='Mask2Former checkpoint path')
    parser.add_argument('--teacher-threshold', type=float, default=0.3,
                       help='Confidence threshold for teacher model')

    # Model architecture
    parser.add_argument('--model', type=str, default='unet',
                       choices=['unet', 'attention_unet'],
                       help='Model architecture')
    parser.add_argument('--image-size', type=int, default=512,
                       help='Image size')
    parser.add_argument('--max-instances', type=int, default=10,
                       help='Maximum number of line instances')
    parser.add_argument('--base-channels', type=int, default=64,
                       help='Base number of channels in U-Net')

    # Training hyperparameters
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--distillation-epochs', type=int, default=50,
                       help='Number of distillation epochs')
    parser.add_argument('--distillation-lr', type=float, default=1e-4,
                       help='Learning rate for distillation')
    parser.add_argument('--finetuning-epochs', type=int, default=30,
                       help='Number of fine-tuning epochs')
    parser.add_argument('--finetuning-lr', type=float, default=1e-5,
                       help='Learning rate for fine-tuning')
    parser.add_argument('--freeze-encoder', action='store_true',
                       help='Freeze encoder during fine-tuning')

    # System
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda or cpu)')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers')

    # Pipeline control
    parser.add_argument('--skip-pseudo-labels', action='store_true',
                       help='Skip pseudo-label generation')
    parser.add_argument('--skip-distillation', action='store_true',
                       help='Skip distillation training')
    parser.add_argument('--skip-finetuning-prep', action='store_true',
                       help='Skip fine-tuning data preparation')
    parser.add_argument('--skip-finetuning', action='store_true',
                       help='Skip fine-tuning training')
    parser.add_argument('--skip-evaluation', action='store_true',
                       help='Skip evaluation')
    parser.add_argument('--continue-on-error', action='store_true',
                       help='Continue pipeline even if a step fails')

    # Resume training
    parser.add_argument('--resume-distillation', type=str, default=None,
                       help='Resume distillation from checkpoint')
    parser.add_argument('--resume-finetuning', type=str, default=None,
                       help='Resume fine-tuning from checkpoint')

    # Evaluation
    parser.add_argument('--eval-iou-threshold', type=float, default=0.5,
                       help='IoU threshold for evaluation')

    args = parser.parse_args()

    # Create pipeline runner
    runner = PipelineRunner(args)

    # Run pipeline
    success = runner.run()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
