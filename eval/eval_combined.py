"""
Combined SR + YOLO Detection Pipeline
Takes an input folder of low-resolution images, upscales them using a SR model,
runs YOLO detection on upscaled images, and saves results.

Usage:
  python eval/eval_combined.py \
    --sr_checkpoint path/to/sr_model.pth \
    --yolo_checkpoint path/to/yolo_model.pt \
    --input_folder path/to/input_images \
    --output_folder path/to/output
"""
import argparse
import os
import time
import pickle
from pathlib import Path

import torch
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms as T
from torchvision.transforms.functional import to_pil_image

from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

from sr_model.swinir import SwinIR


def load_sr_model(checkpoint_path, device):
    """Load SwinIR model from checkpoint.
    
    Args:
        checkpoint_path: Path to SR model checkpoint
        device: torch device
        
    Returns:
        sr_model: Loaded and eval-mode SwinIR model
    """
    # Initialize SwinIR model with default parameters
    sr_model = SwinIR(
        img_size=48,
        patch_size=1,
        in_chans=3,
        embed_dim=180,
        depths=[6, 6, 6, 6, 6, 6],
        num_heads=[6, 6, 6, 6, 6, 6],
        window_size=8,
        mlp_ratio=2.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        img_range=1.0,
        upscale=4,
        upsampler='pixelshuffle',
        resi_connection='1conv'
    )
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle both direct state dict and nested checkpoints
    if 'sr_state' in checkpoint:
        # Joint checkpoint format
        sr_state = checkpoint['sr_state']
    elif 'model_state_dict' in checkpoint:
        # Standard training checkpoint
        sr_state = checkpoint['model_state_dict']
    else:
        # Assume checkpoint is the state dict directly
        sr_state = checkpoint
    
    sr_model.load_state_dict(sr_state, strict=True)
    sr_model.to(device)
    sr_model.eval()
    
    return sr_model


def load_yolo_model(yolo_checkpoint_path, device):
    """Load YOLO model and create SAHI detection model.
    
    Args:
        yolo_checkpoint_path: Path to YOLO checkpoint (.pt file)
        device: torch device
        
    Returns:
        detection_model: SAHI detection model for sliced inference
    """
    # Load YOLO directly
    yolo = YOLO(yolo_checkpoint_path)
    yolo.to("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create SAHI detection model
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=yolo_checkpoint_path,
        confidence_threshold=0.3,
        device=device
    )
    
    return detection_model


def upscale_image(image_tensor, sr_model, device):
    """Upscale a single image using SR model.
    
    Args:
        image_tensor: Input image tensor (1, 3, H, W) in [0, 1]
        sr_model: Loaded SwinIR model
        device: torch device
        
    Returns:
        upscaled_tensor: Upscaled image tensor (1, 3, 4H, 4W) in [0, 1]
    """
    with torch.no_grad():
        upscaled = sr_model(image_tensor)
        # Clamp to valid range
        upscaled = upscaled.clamp(0.0, 1.0)
    
    return upscaled


def detect_objects(upscaled_image_path, detection_model, slice_size=256):
    """Run YOLO detection with SAHI on upscaled image.
    
    Args:
        upscaled_image_path: Path to upscaled image file
        detection_model: SAHI detection model
        slice_size: Size of slices for sliced inference
        
    Returns:
        boxes: Tensor of bounding boxes [x1, y1, x2, y2] (N, 4)
        scores: Tensor of confidence scores (N,)
    """
    result = get_sliced_prediction(
        upscaled_image_path,
        detection_model,
        slice_height=slice_size,
        slice_width=slice_size,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2,
        verbose=0
    )
    
    object_predictions = result.object_prediction_list
    
    if len(object_predictions) == 0:
        # Return empty tensors
        return torch.tensor([], dtype=torch.float32), torch.tensor([], dtype=torch.float32)
    
    # Convert SAHI predictions to tensors
    boxes_list = []
    scores_list = []
    
    for obj in object_predictions:
        bbox = obj.bbox.to_xyxy()  # [x1, y1, x2, y2]
        score = obj.score.value
        
        boxes_list.append(bbox)
        scores_list.append(score)
    
    boxes = torch.tensor(boxes_list, dtype=torch.float32)
    scores = torch.tensor(scores_list, dtype=torch.float32)
    
    return boxes, scores


def visualize_detections(image_path, boxes, scores, output_path, score_thresh=0.4):
    """Draw bounding boxes on image and save visualization.
    
    Args:
        image_path: Path to image file
        boxes: Tensor of bounding boxes [x1, y1, x2, y2] (N, 4)
        scores: Tensor of confidence scores (N,)
        output_path: Path to save visualization
        score_thresh: Minimum confidence score to draw (default 0.4)
        
    Returns:
        num_detections: Number of detections above threshold (0 if none, visualization not saved)
    """
    # Convert tensor to numpy if needed
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.detach().cpu().numpy()
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().cpu().numpy()
    
    # Count detections above threshold
    high_conf_mask = scores >= score_thresh
    num_high_conf = np.sum(high_conf_mask)
    
    # Don't save if no detections above threshold
    if num_high_conf == 0:
        return 0
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not load image for visualization: {image_path}")
        return 0
    
    # Draw boxes with confidence >= threshold
    for box, score in zip(boxes, scores):
        if score < score_thresh:
            continue
        
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Put score text
        text = f"{score:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        
        # Background for text
        cv2.rectangle(image, (x1, y1 - text_size[1] - 4), (x1 + text_size[0], y1), (0, 255, 0), -1)
        cv2.putText(image, text, (x1, y1 - 5), font, font_scale, (0, 0, 0), thickness)
    
    # Save visualization
    cv2.imwrite(output_path, image)
    return int(num_high_conf)


def process_images(input_folder, output_folder, sr_model, detection_model, device):
    """Process all images in input folder: upscale and detect.
    
    Args:
        input_folder: Path to input images
        output_folder: Base output folder
        sr_model: Loaded SR model
        detection_model: Loaded YOLO detection model
        device: torch device
        
    Returns:
        detection_results: List of (image_path, boxes, scores) tuples
    """
    # Create output subdirectories
    upsampled_folder = os.path.join(output_folder, 'upsampled')
    detections_folder = os.path.join(output_folder, 'detections')
    
    os.makedirs(upsampled_folder, exist_ok=True)
    os.makedirs(detections_folder, exist_ok=True)
    
    # Get list of image files
    image_files = [
        f for f in os.listdir(input_folder)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]
    
    print(f"Found {len(image_files)} images in {input_folder}")
    
    detection_results = []
    total_objects = 0
    to_tensor = T.ToTensor()
    
    for idx, img_name in enumerate(image_files):
        img_path = os.path.join(input_folder, img_name)
        
        # Load image
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_name}: {e}")
            continue
        
        # Convert to tensor [0, 1]
        img_tensor = to_tensor(img).unsqueeze(0).to(device)
        
        # Upscale
        try:
            upscaled_tensor = upscale_image(img_tensor, sr_model, device)
        except Exception as e:
            print(f"Error upscaling {img_name}: {e}")
            continue
        
        # Save upscaled image
        try:
            upscaled_pil = to_pil_image(upscaled_tensor.squeeze(0).cpu())
            upsampled_path = os.path.join(upsampled_folder, img_name)
            upscaled_pil.save(upsampled_path)
        except Exception as e:
            print(f"Error saving upscaled {img_name}: {e}")
            continue
        
        # Detect objects
        try:
            boxes, scores = detect_objects(upsampled_path, detection_model)
            total_objects += len(boxes)
            
            # Save visualization with detections only if confidence > 0.4
            vis_img_name = img_name.rsplit('.', 1)[0] + '_detected.png'
            vis_img_path = os.path.join(detections_folder, vis_img_name)
            num_high_conf = visualize_detections(upsampled_path, boxes, scores, vis_img_path, score_thresh=0.4)
            
            detection_results.append((upsampled_path, boxes, scores))
        except Exception as e:
            print(f"Error detecting in {img_name}: {e}")
            continue
        
        if (idx + 1) % 10 == 0:
            print(f"Processed {idx + 1}/{len(image_files)} images")
    
    # Save detection results
    results_file = os.path.join(detections_folder, 'detections.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump(detection_results, f)
    
    print(f"\nCompleted processing {len(image_files)} images")
    print(f"Total detected objects: {total_objects}")
    print(f"Results saved to: {output_folder}")
    
    return detection_results


def main():
    parser = argparse.ArgumentParser(
        description="Combined SR + YOLO Detection Pipeline"
    )
    parser.add_argument(
        '--sr_checkpoint',
        required=True,
        help='Path to SR model checkpoint'
    )
    parser.add_argument(
        '--yolo_checkpoint',
        required=True,
        help='Path to YOLO model checkpoint'
    )
    parser.add_argument(
        '--input_folder',
        required=True,
        help='Path to input images folder'
    )
    parser.add_argument(
        '--output_folder',
        required=True,
        help='Path to output folder'
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.sr_checkpoint):
        print(f"Error: SR checkpoint not found at {args.sr_checkpoint}")
        return
    
    if not os.path.exists(args.yolo_checkpoint):
        print(f"Error: YOLO checkpoint not found at {args.yolo_checkpoint}")
        return
    
    if not os.path.exists(args.input_folder):
        print(f"Error: Input folder not found at {args.input_folder}")
        return
    
    # Setup device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output folder
    os.makedirs(args.output_folder, exist_ok=True)
    
    # Load models
    print("Loading SR model...")
    sr_model = load_sr_model(args.sr_checkpoint, device)
    print("SR model loaded successfully")
    
    print("Loading YOLO detection model...")
    detection_model = load_yolo_model(args.yolo_checkpoint, device)
    print("YOLO detection model loaded successfully")
    
    # Process images
    start_time = time.time()
    print("\nStarting image processing...")
    detection_results = process_images(
        args.input_folder,
        args.output_folder,
        sr_model,
        detection_model,
        device
    )
    end_time = time.time()
    
    elapsed_time = end_time - start_time
    print(f"Total processing time: {elapsed_time:.2f} seconds")
    
    if len(detection_results) > 0:
        avg_time = elapsed_time / len(detection_results)
        print(f"Average time per image: {avg_time:.2f} seconds")


if __name__ == '__main__':
    main()
