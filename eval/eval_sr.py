"""
Evaluate a folder of LR images using the best detector checkpoint and output YOLO-format txt files for the 'Cooling Tower' class only.
Usage: python eval/eval_joint.py --ckpt logs/joint_finetune_dummy_cpu_epoch_1.pth --input_folder path/to/lr_images --output_folder path/to/output_txts
"""
import argparse
import os
from pathlib import Path
from PIL import Image
import torch
import torchvision.transforms as T
from detector.yolo_wrapper import YOLOWrapper

def main(ckpt_path, input_folder, output_folder):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(output_folder, exist_ok=True)
    vis_folder = os.path.join(output_folder, "visualizations")
    os.makedirs(vis_folder, exist_ok=True)
    upsampled_folder = os.path.join(output_folder, "upsampled")
    os.makedirs(upsampled_folder, exist_ok=True)
    # Load joint checkpoint
    checkpoint = torch.load(ckpt_path, map_location=device)
    # Load SR model (SwinIR)
    from sr_model.swinir import SwinIR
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
    sr_model.load_state_dict(checkpoint['sr_state'])
    sr_model.to(device)
    sr_model.eval()
    # Load detector
    detector = YOLOWrapper(model_cfg="yolo26m.pt", device=device)
    detector.model.load_state_dict(checkpoint['detector_state'], strict=False)
    detector.to(device)
    detector.eval()
    print(f"[DEBUG] detector.model type: {type(detector.model)}")
    print(f"[DEBUG] YOLOWrapper.ultralytics_available: {getattr(detector, 'ultralytics_available', None)}")
    # Class mapping (assume 0 is Cooling Tower, adjust if needed)
    cooling_tower_class = 1
    to_tensor = T.ToTensor()
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    for img_name in image_files:
        img_path = os.path.join(input_folder, img_name)
        img = Image.open(img_path).convert("RGB")
        img_tensor = to_tensor(img).unsqueeze(0).to(device)
        # Super-resolve LR image
        with torch.no_grad():
            sr_tensor = sr_model(img_tensor)
            # Clamp to [0,1] if needed
            sr_tensor = sr_tensor.clamp(0.0, 1.0)
        # Save upsampled (SR) image before detection, always
        from torchvision.transforms.functional import to_pil_image
        sr_img = to_pil_image(sr_tensor.squeeze(0).cpu())
        sr_img_path = os.path.join(upsampled_folder, img_name)
        sr_img.save(sr_img_path)
        # Now run detection
        # with torch.no_grad():
        #     _, preds = detector.forward(sr_tensor, [None])
        # # preds: list of dicts with 'boxes', 'labels', 'scores'
        # pred = preds[0]
        # boxes = pred.get('boxes', [])
        # labels = pred.get('labels', [])
        # scores = pred.get('scores', [])
        # print(f"[DEBUG] {img_name}: boxes shape: {getattr(boxes, 'shape', type(boxes))}, labels: {labels}, scores: {scores}")
        # # Use SR image size for box normalization
        # _, _, H, W = sr_tensor.shape
        # lines = []
        # # Visualization
        # vis_img = img.copy()
        # from PIL import ImageDraw, ImageFont
        # draw = ImageDraw.Draw(vis_img)
        # for box, label, score in zip(boxes, labels, scores):
        #     if int(label) == cooling_tower_class:
        #         x1, y1, x2, y2 = box.tolist()
        #         x_center = ((x1 + x2) / 2) / W
        #         y_center = ((y1 + y2) / 2) / H
        #         w = (x2 - x1) / W
        #         h = (y2 - y1) / H
        #         lines.append(f"{cooling_tower_class} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f} {score:.4f}")
        #         # Draw box
        #         # Scale box to original image for visualization
        #         scale_x = img.width / W
        #         scale_y = img.height / H
        #         vis_x1 = x1 * scale_x
        #         vis_y1 = y1 * scale_y
        #         vis_x2 = x2 * scale_x
        #         vis_y2 = y2 * scale_y
        #         # Ensure coordinates are in correct order for PIL
        #         x0, x1_sorted = sorted([vis_x1, vis_x2])
        #         y0, y1_sorted = sorted([vis_y1, vis_y2])
        #         draw.rectangle([x0, y0, x1_sorted, y1_sorted], outline=(255,0,0), width=2)
        #         draw.text((vis_x1, vis_y1), f"Cooling Tower {score:.2f}", fill=(255,0,0))
        # # Write txt file
        # txt_name = os.path.splitext(img_name)[0] + ".txt"
        # with open(os.path.join(output_folder, txt_name), "w") as f:
        #     f.write("\n".join(lines))
        # # Save visualization
        # vis_path = os.path.join(vis_folder, img_name)
        # vis_img.save(vis_path)
        # print(f"Processed {img_name}, found {len(lines)} Cooling Tower detections.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Path to detector .pth checkpoint")
    parser.add_argument("--input_folder", required=True, help="Folder of LR images")
    parser.add_argument("--output_folder", required=True, help="Where to save YOLO txts")
    args = parser.parse_args()
    main(args.ckpt, args.input_folder, args.output_folder)
