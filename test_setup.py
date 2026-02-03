"""
Setup Test Script
Verify that all dependencies and files are correctly set up before training
"""

import sys
import os
from pathlib import Path
import importlib


class SetupTester:
    """Test system setup and dependencies"""

    def __init__(self):
        self.project_root = Path(__file__).parent
        self.errors = []
        self.warnings = []

    def test_python_version(self):
        """Test Python version"""
        print("Testing Python version...")
        version = sys.version_info
        if version.major < 3 or (version.major == 3 and version.minor < 8):
            self.errors.append(f"Python 3.8+ required, found {version.major}.{version.minor}")
        else:
            print(f"  [OK] Python {version.major}.{version.minor}.{version.micro}")

    def test_imports(self):
        """Test required imports"""
        print("\nTesting required packages...")

        required_packages = {
            'torch': 'PyTorch',
            'torchvision': 'TorchVision',
            'cv2': 'OpenCV (opencv-python)',
            'numpy': 'NumPy',
            'albumentations': 'Albumentations',
            'tqdm': 'tqdm',
            'tensorboard': 'TensorBoard (tensorboardX)',
            'scipy': 'SciPy',
            'pycocotools': 'pycocotools'
        }

        for module_name, package_name in required_packages.items():
            try:
                module = importlib.import_module(module_name)
                version = getattr(module, '__version__', 'unknown')
                print(f"  [OK] {package_name} ({version})")
            except ImportError:
                self.errors.append(f"Missing package: {package_name}")
                print(f"  [ERROR] {package_name} - NOT FOUND")

    def test_cuda(self):
        """Test CUDA availability"""
        print("\nTesting CUDA...")
        try:
            import torch
            if torch.cuda.is_available():
                device_count = torch.cuda.device_count()
                device_name = torch.cuda.get_device_name(0)
                print(f"  [OK] CUDA available")
                print(f"  [OK] {device_count} GPU(s) found")
                print(f"  [OK] Primary GPU: {device_name}")

                # Test memory
                mem = torch.cuda.get_device_properties(0).total_memory / 1e9
                print(f"  [OK] GPU Memory: {mem:.1f} GB")

                if mem < 8:
                    self.warnings.append(f"GPU memory is {mem:.1f}GB, 8GB+ recommended")
            else:
                self.warnings.append("CUDA not available, will use CPU (slow)")
                print("  [WARNING] CUDA not available (will use CPU)")
        except Exception as e:
            self.warnings.append(f"Error checking CUDA: {e}")

    def test_project_structure(self):
        """Test project file structure"""
        print("\nTesting project structure...")

        required_files = [
            'multi_channel_unet.py',
            'distillation_dataset.py',
            'generate_pseudo_labels.py',
            'train_distillation.py',
            'prepare_finetuning_data.py',
            'train_finetuning.py',
            'unet_infer.py',
            'evaluate_model.py',
            'run_full_pipeline.py'
        ]

        for filename in required_files:
            filepath = self.project_root / filename
            if filepath.exists():
                print(f"  [OK] {filename}")
            else:
                self.errors.append(f"Missing file: {filename}")
                print(f"  [ERROR] {filename} - NOT FOUND")

    def test_data_directories(self):
        """Test data directory structure"""
        print("\nTesting data directories...")

        data_root = self.project_root / 'Data'

        if not data_root.exists():
            self.errors.append(f"Data directory not found: {data_root}")
            print(f"  [ERROR] {data_root} - NOT FOUND")
            return

        print(f"  [OK] Data root: {data_root}")

        # Check for datasets
        datasets = [
            'dataset.v1i.coco-segmentation',
            'GraphPlotDigitizerDataset',
            'ICPR2022'
        ]

        for dataset in datasets:
            dataset_path = data_root / dataset
            if dataset_path.exists():
                # Count images
                total_images = 0

                if dataset == 'ICPR2022':
                    # ICPR2022 has special structure
                    train_images = dataset_path / 'train' / 'images'
                    test_images = dataset_path / 'test' / 'chart_images'

                    if train_images.exists():
                        images = list(train_images.glob('*.jpg')) + \
                                list(train_images.glob('*.png')) + \
                                list(train_images.glob('*.jpeg'))
                        total_images += len(images)

                    if test_images.exists():
                        images = list(test_images.glob('*.jpg')) + \
                                list(test_images.glob('*.png')) + \
                                list(test_images.glob('*.jpeg'))
                        total_images += len(images)
                else:
                    # Standard structure for other datasets
                    splits = ['train', 'test', 'valid']
                    for split in splits:
                        split_path = dataset_path / split
                        if split_path.exists():
                            images = list(split_path.glob('*.jpg')) + \
                                    list(split_path.glob('*.png')) + \
                                    list(split_path.glob('*.jpeg'))
                            total_images += len(images)

                print(f"  [OK] {dataset} ({total_images} images)")
            else:
                self.warnings.append(f"Dataset not found: {dataset}")
                print(f"  [WARNING] {dataset} - NOT FOUND")

    def test_teacher_model(self):
        """Test teacher model availability"""
        print("\nTesting teacher model (iter_3000.pth)...")

        model_dir = self.project_root.parent / 'model'
        config_path = model_dir / 'km_swin_t_config.py'
        checkpoint_path = model_dir / 'iter_3000.pth'

        if config_path.exists():
            print(f"  [OK] Config: {config_path}")
        else:
            self.errors.append(f"Config not found: {config_path}")
            print(f"  [ERROR] Config not found")

        if checkpoint_path.exists():
            size_mb = checkpoint_path.stat().st_size / 1e6
            print(f"  [OK] Checkpoint: {checkpoint_path} ({size_mb:.1f} MB)")
        else:
            self.errors.append(f"Checkpoint not found: {checkpoint_path}")
            print(f"  [ERROR] Checkpoint not found")

        # Test MMDetection
        try:
            import mmdet
            print(f"  [OK] MMDetection installed")
        except ImportError:
            self.errors.append("MMDetection not installed (required for teacher model)")
            print(f"  [ERROR] MMDetection not installed")

    def test_disk_space(self):
        """Test available disk space"""
        print("\nTesting disk space...")

        try:
            import shutil
            total, used, free = shutil.disk_usage(str(self.project_root))

            free_gb = free / 1e9
            print(f"  Free space: {free_gb:.1f} GB")

            if free_gb < 50:
                self.warnings.append(f"Only {free_gb:.1f}GB free, 50GB+ recommended")
                print(f"  [WARNING] Low disk space")
            else:
                print(f"  [OK] Sufficient disk space")

        except Exception as e:
            self.warnings.append(f"Could not check disk space: {e}")

    def run_all_tests(self):
        """Run all tests"""
        print("="*80)
        print("PloXt U-Net Setup Test")
        print("="*80)

        self.test_python_version()
        self.test_imports()
        self.test_cuda()
        self.test_project_structure()
        self.test_data_directories()
        self.test_teacher_model()
        self.test_disk_space()

        # Summary
        print("\n" + "="*80)
        print("Test Summary")
        print("="*80)

        if not self.errors and not self.warnings:
            print("[OK] All tests passed! You're ready to start training.")
            print("\nRun the training pipeline with:")
            print("  python run_full_pipeline.py --device cuda")
            return True

        if self.warnings:
            print(f"\n[WARNING] {len(self.warnings)} Warning(s):")
            for warning in self.warnings:
                print(f"  - {warning}")

        if self.errors:
            print(f"\n[ERROR] {len(self.errors)} Error(s):")
            for error in self.errors:
                print(f"  - {error}")
            print("\nPlease fix these errors before training.")
            return False

        if self.warnings and not self.errors:
            print("\n[WARNING] You can proceed with training, but be aware of the warnings above.")
            return True


def main():
    tester = SetupTester()
    success = tester.run_all_tests()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
