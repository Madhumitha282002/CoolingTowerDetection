
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
"""Batch-degrade HR images using the NAIP degradation pipeline.

Usage:
    python comparison.py --input_dir /path/to/HR --output_dir /path/to/LR
    python comparison.py --input_dir /path/to/HR --output_dir /path/to/LR --scale 4 --seed 42
"""

import argparse
import os
from pathlib import Path

from PIL import Image

from degradation.naip_degradation_new import degrade_naip_like

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def main():
    parser = argparse.ArgumentParser(description="Degrade HR images to synthetic LR using NAIP pipeline")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory of HR images")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save LR images")
    parser.add_argument("--scale", type=int, default=4, help="Downscale factor (default: 4)")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed (incremented per image for variety)")
    parser.add_argument("--format", type=str, default="png", choices=["png", "jpg", "tif"],
                        help="Output image format (default: png)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in input_dir.iterdir()
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_paths:
        print(f"No supported images found in {input_dir}")
        return

    print(f"Found {len(image_paths)} images. Degrading with scale={args.scale} ...")

    for idx, img_path in enumerate(image_paths):
        hr = Image.open(img_path).convert("RGB")
        seed = args.seed + idx
        lr = degrade_naip_like(hr, scale=args.scale, seed=seed)

        out_name = f"{img_path.stem}.{args.format}"
        lr.save(output_dir / out_name)

        print(f"  [{idx + 1}/{len(image_paths)}] {img_path.name} -> {out_name}  (seed={seed})")

    print(f"Done. LR images saved to {output_dir}")


if __name__ == "__main__":
    main()
