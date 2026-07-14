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

# Run training
```
PYTHONPATH="." python3 train/train_sr.py --config configs/sr_pretrain.yaml
```

## Citation

If using this code, please cite the original papers:

- **SwinIR**: Liang et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows" (ICCV 2021)
- **YOLO**: Ultralytics YOLOv8
- **SAHI**: Akyon et al., "Sliced Assisted Hyper Inference"

## License

See LICENSE file for details.

## Contact

For pretrained_weights, any questions or issues, please contact mkatam@asu.edu .
