# Cooling Tower Detection using Freely Available Aerial Imagery

A comprehensive pipeline for detecting cooling towers in aerial imagery using super-resolution and object detection. This system upscales low-resolution aerial images using a SwinIR super-resolution model, then applies YOLO-based detection with sliced inference to identify cooling towers.

## Features

- **Super-Resolution**: SwinIR-based 4x upscaling for low-resolution aerial images
- **Object Detection**: YOLO-based detection with SAHI sliced inference for large images
- **End-to-End Pipeline**: Combined SR + detection evaluation script
- **Configurable Training**: Support for SR pretraining and joint SR+detection training
- **GPU/CPU Support**: Automatic device detection with CPU fallback

## Quick Start - Testing

### Prerequisites

1. **Python 3.8+** with PyTorch (CPU or GPU)
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Run Detection on Test Images

```bash
cd "/path/to/workspace"

PYTHONPATH="." python3 eval/eval_combined.py \
  --sr_checkpoint checkpoints/E004_joint_finetune_wdet_best.pth \
  --yolo_checkpoint checkpoints/YOLO_SynHR_hs_erasing/weights/best.pt \
  --input_folder data/test_dataset \
  --output_folder test_output
```

**Arguments**:
- `--sr_checkpoint`: Path to super-resolution model checkpoint
- `--yolo_checkpoint`: Path to YOLO detection model checkpoint
- `--input_folder`: Folder containing input aerial images (jpg, jpeg, png)
- `--output_folder`: Output directory for results
- `--device` (optional): "cuda" or "cpu" (auto-detected if omitted)
- `--confidence_threshold` (optional): Minimum confidence score for visualizations (default: 0.4)

**Output Structure**:
```
test_output/
├── upsampled/           # 4x upscaled images
├── detections/
│   ├── detections.pkl   # Pickle file with [image_path, boxes, scores] tuples
│   └── *.png            # Visualization images (only high-confidence detections)
└── summary.txt          # Processing summary
```

### Expected Results

- **Processing**: ~20-30 seconds per image (CPU)
- **Upsampled Images**: All input images saved as 4x resolution PNGs
- **Detection Results**: Bounding boxes and confidence scores for each detection
- **Visualizations**: Annotated images saved for detections with confidence ≥ 0.4

## Training from Scratch

### Dataset Structure

Organize your training data as:
```
data/
├── images/
│   ├── train/           # Training images (jpg, png)
│   └── val/             # Validation images
└── labels/
    ├── train/           # YOLO format labels (txt files)
    └── val/
```

YOLO label format (one file per image):
```
<class_id> <x_center> <y_center> <width> <height>
```
All coordinates are normalized to [0, 1].

### Option 1: Super-Resolution Pretraining Only

Train SwinIR model on SR task:

```bash
PYTHONPATH="." python3 train/train_sr.py --config configs/sr_pretrain.yaml
```

**Configuration** (`configs/sr_pretrain.yaml`):
- `epochs`: 100
- `batch_size`: 16
- `lr`: 1e-4 (AdamW optimizer)
- `sr_loss`: "l1" (L1 loss for SR)
- `scheduler`: Cosine annealing with warmup
- `validation`: Every 5 epochs

**Output**:
- Checkpoints saved to `logs/`
- Best model tracked by validation PSNR

### Option 2: Joint SR + Detection Training

Train SR and YOLO detection jointly:

```bash
PYTHONPATH="." python3 train/train_joint.py --config configs/joint_finetune.yaml
```

**Configuration** (`configs/joint_finetune.yaml`):
- Joint training with weighted losses: `w_sr` (SR weight) and `w_det` (detection weight)
- SR loss: "perceptual" (VGG16-based perceptual loss)
- Detection loss: Standard YOLO loss
- Both models optimize jointly for 50 epochs

**Output**:
- Combined checkpoints with both SR and YOLO weights
- Metrics for both SR (PSNR, SSIM) and detection (mAP, precision, recall)

### Training from Dummy Data (Testing)

To verify the training pipeline works before using real data:

```bash
# Create 5 dummy images in train/val splits
python3 << 'EOF'
import os
from PIL import Image
import numpy as np

for split in ['train', 'val']:
    for dir_type in ['images', 'labels']:
        os.makedirs(f"data/{dir_type}/{split}", exist_ok=True)
    
    for i in range(5):
        # Create random image
        img = Image.fromarray(np.random.randint(0, 256, (48, 48, 3), dtype=np.uint8))
        img.save(f"data/images/{split}/test_{i:03d}.png")
        
        # Create dummy label
        with open(f"data/labels/{split}/test_{i:03d}.txt", 'w') as f:
            f.write("0 0.5 0.5 0.3 0.3\n")
EOF

# Run training
PYTHONPATH="." python3 train/train_sr.py --config configs/sr_pretrain.yaml
```

## Project Structure

```
.
├── eval/
│   ├── eval_combined.py         # Main evaluation script (SR + detection)
│   └── eval_detection.ipynb     # Reference notebook for detection pipeline
├── train/
│   ├── train_sr.py              # SR-only training
│   ├── train_joint.py           # Joint SR + detection training
│   └── train_joint_continous.py # Continuous joint training
├── sr_model/
│   ├── swinir.py                # SwinIR architecture
│   └── transformer_sr.py        # Transformer-based SR model
├── detector/
│   ├── yolo_wrapper.py          # YOLO model wrapper
│   └── YOLO_Finetune_V4/        # YOLO training utilities
├── datasets/
│   └── paired_dataset.py        # PyTorch dataset for SR + detection
├── degradation/
│   ├── HRtoLR.py                # Image degradation module
│   └── naip_degradation.py      # NAIP-specific degradation
├── configs/
│   ├── sr_pretrain.yaml         # SR pretraining config
│   ├── joint_finetune.yaml      # Joint training config
│   └── *.yaml                   # Other training configurations
├── data/
│   ├── images/                  # Training/val images
│   ├── labels/                  # YOLO format labels
│   ├── test_dataset/            # Test images for eval_combined.py
│   └── checkpoints/             # Pretrained models
└── utils/
    ├── config.py                # Configuration loading
    ├── metrics.py               # Evaluation metrics
    └── labels.py                # YOLO label utilities
```

## Configuration Files

All training uses YAML configs with these sections:

```yaml
# Example structure
epochs: 100
batch_size: 16
num_workers: 4
device: cuda  # or cpu

optimization:
  optimizer: adamw
  lr: 1e-4
  weight_decay: 1e-4

scheduler:
  type: cosine
  warmup_epochs: 5
  min_lr: 1e-6

sr_arch:
  type: swinir
  upscale: 4
  img_size: 48
  window_size: 8
  depths: [6, 6, 6, 6, 6, 6]
  num_heads: [6, 6, 6, 6, 6, 6]

sr_loss: l1  # or perceptual, charbonnier
```

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'sahi'"
**Solution**: Make sure you've installed all dependencies:
```bash
pip install -r requirements.txt
```

### Issue: "ModuleNotFoundError: No module named 'sr_model'"
**Solution**: Set PYTHONPATH before running:
```bash
PYTHONPATH="." python3 eval/eval_combined.py ...
```

### Issue: "No images found in data/images/train"
**Solution**: Create training data structure or use dummy data (see "Training from Dummy Data" section)

### Issue: Out of memory during training
**Solution**: Reduce batch_size in config YAML or use `crop_lr_size` parameter

## Performance

- **Inference Time**: ~20-30 sec/image on CPU (M-series Mac), ~5 sec/image on GPU
- **Super-Resolution**: 4x upscaling (e.g., 256×256 → 1024×1024)
- **Detection**: SAHI sliced inference with 256×256 patches, 20% overlap

## Citation

If using this code, please cite the original papers:

- **SwinIR**: Liang et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows" (ICCV 2021)
- **YOLO**: Ultralytics YOLOv8
- **SAHI**: Akyon et al., "Sliced Assisted Hyper Inference"

## License

See LICENSE file for details.

## Contact

For questions or issues, please contact the thesis author.
