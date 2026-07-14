"""
Script to perform bicubic upsampling on all images in an input folder and save the results to an output folder.
Usage:
    python tests/bicubic_upsample.py --input_folder path/to/input --output_folder path/to/output --scale 4
"""
import os
import argparse
from PIL import Image

def bicubic_upsample(input_folder, output_folder, scale):
    os.makedirs(output_folder, exist_ok=True)
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    for img_name in image_files:
        img_path = os.path.join(input_folder, img_name)
        img = Image.open(img_path).convert("RGB")
        new_size = (img.width * scale, img.height * scale)
        upsampled_img = img.resize(new_size, resample=Image.BICUBIC)
        out_path = os.path.join(output_folder, img_name)
        upsampled_img.save(out_path)
        print(f"Saved upsampled image: {out_path}")

def main():
    parser = argparse.ArgumentParser(description="Bicubic upsample images in a folder.")
    parser.add_argument("--input_folder", required=True, help="Path to input image folder")
    parser.add_argument("--output_folder", required=True, help="Path to save upsampled images")
    parser.add_argument("--scale", type=int, default=4, help="Upscale factor (default: 4)")
    args = parser.parse_args()
    bicubic_upsample(args.input_folder, args.output_folder, args.scale)

if __name__ == "__main__":
    main()
