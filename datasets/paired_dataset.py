"""Paired dataset loader: HR image + YOLO labels -> LR (degraded), HR, targets
Returns: lr_tensor (C,H/4,W/4), hr_tensor (C,H,W), targets dict with 'boxes' (xyxy in HR pixels), 'labels'
"""
import os
import glob
from PIL import Image
import torch
from torch.utils.data import Dataset
import yaml
from degradation.naip_degradation import degrade_naip_like  # NAIP-like final-JP2 degradation (default)

from utils.labels import load_yolo_labels


class PairedDataset(Dataset):
    def get_pos_indices_for_class(self, target_class=1):
        """Return indices where the YOLO label file contains at least one instance of target_class."""
        pos_indices = []
        for idx, img_path in enumerate(self.image_paths):
            base = os.path.basename(img_path)
            name, _ = os.path.splitext(base)
            label_path = os.path.join(self.labels_dir, f"{name}.txt")
            if not os.path.exists(label_path):
                continue
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 1 and parts[0] == str(target_class):
                        pos_indices.append(idx)
                        break
        return pos_indices
    
    def __init__(self, root, split="train", transform=None, scale=4, seed=0, lr_size=None, crop_lr_size=None):
        # root is path to data/ containing images/ and labels/
        self.root = root
        self.split = split
        self.scale = scale
        self.transform = transform
        self.seed = seed
        # lr_size: optional explicit target LR size (W,H) that will be passed to degradation
        # Default to (W//scale, H//scale) if not provided
        self.lr_size = tuple(lr_size) if lr_size is not None else None
        # crop_lr_size: optional (W,H) size for random LR cropping (returns LR/HR patches)
        # Useful for reducing memory during smoke tests / patch-based SR training
        self.crop_lr_size = tuple(crop_lr_size) if crop_lr_size is not None else None

        images_dir = os.path.join(root, "images", split)
        labels_dir = os.path.join(root, "labels", split)
        self.image_paths = sorted(
            glob.glob(os.path.join(images_dir, "*.jpg"))
            + glob.glob(os.path.join(images_dir, "*.jpeg"))
            + glob.glob(os.path.join(images_dir, "*.png"))
        )
        self.labels_dir = labels_dir

        # Precompute which images have label files with at least one box
        self.is_pos = []
        for img_path in self.image_paths:
            base = os.path.basename(img_path)
            name, _ = os.path.splitext(base)
            label_path = os.path.join(self.labels_dir, f"{name}.txt")
            has_label = os.path.exists(label_path) and os.path.getsize(label_path) > 0
            self.is_pos.append(has_label)

        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in {images_dir}. Run scripts/make_dummy_dataset.py to generate test data.")

    def __len__(self):
        return len(self.image_paths)

    def get_sampling_weights(self, pos_fraction=None, pos_weight=1.0, neg_weight=1.0):
        """Return per-sample weights for WeightedRandomSampler.
        If pos_fraction is provided, weights are set to target that expected positive fraction.
        Otherwise, use pos_weight/neg_weight as relative weights.
        """
        num_pos = sum(self.is_pos)
        num_neg = len(self.is_pos) - num_pos
        weights = []
        if pos_fraction is not None and num_pos > 0 and num_neg > 0:
            pos_w = pos_fraction / max(num_pos, 1)
            neg_w = (1.0 - pos_fraction) / max(num_neg, 1)
        else:
            pos_w = float(pos_weight)
            neg_w = float(neg_weight)
        for is_pos in self.is_pos:
            weights.append(pos_w if is_pos else neg_w)
        return weights

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        assert W % self.scale == 0 and H % self.scale == 0, "Image dims must be divisible by scale"

        # Degrade deterministically per-sample using NAIP-like pipeline (JP2 on LR)
        seed = self.seed + idx
        dparams = {}
        if self.lr_size is not None:
            dparams["target_lr_size"] = self.lr_size
        lr_res = degrade_naip_like(img, scale=self.scale, seed=seed, params=dparams if dparams else None)
        # degrade_naip_like may return (lr, meta) if return_meta is requested; handle both
        if isinstance(lr_res, tuple):
            lr, _ = lr_res
        else:
            lr = lr_res

        # Load labels in YOLO normalized format and convert to HR pixel xyxy
        base = os.path.basename(img_path)
        name, _ = os.path.splitext(base)
        label_path = os.path.join(self.labels_dir, f"{name}.txt")
        boxes, labels = load_yolo_labels(label_path, img_size=(W, H))

        # If crop_lr_size is set, extract a deterministic random crop from LR and corresponding HR crop
        if self.crop_lr_size is not None:
            import numpy as _np
            crop_w, crop_h = self.crop_lr_size
            W_lr, H_lr = lr.size
            # Clamp crop size to available LR size
            crop_w = min(crop_w, W_lr)
            crop_h = min(crop_h, H_lr)
            rng = _np.random.default_rng(seed)
            if W_lr - crop_w > 0:
                left = int(rng.integers(0, W_lr - crop_w + 1))
            else:
                left = 0
            if H_lr - crop_h > 0:
                top = int(rng.integers(0, H_lr - crop_h + 1))
            else:
                top = 0
            right = left + crop_w
            bottom = top + crop_h
            # crop LR
            lr = lr.crop((left, top, right, bottom))
            # compute HR crop box
            hr_left = int(left * self.scale)
            hr_top = int(top * self.scale)
            hr_right = int(hr_left + crop_w * self.scale)
            hr_bottom = int(hr_top + crop_h * self.scale)
            img = img.crop((hr_left, hr_top, hr_right, hr_bottom))

            # adjust boxes (HR coordinates) to be relative to HR crop
            new_boxes = []
            new_labels = []
            for box, lab in zip(boxes, labels):
                x1, y1, x2, y2 = box
                # compute intersection with crop
                nx1 = max(x1, hr_left)
                ny1 = max(y1, hr_top)
                nx2 = min(x2, hr_right)
                ny2 = min(y2, hr_bottom)
                if nx2 > nx1 and ny2 > ny1:
                    # adjust to crop-local coordinates
                    adj_box = (nx1 - hr_left, ny1 - hr_top, nx2 - hr_left, ny2 - hr_top)
                    new_boxes.append(adj_box)
                    new_labels.append(lab)
            boxes = new_boxes
            labels = new_labels

        # Convert PIL Images to tensors (C,H,W) floats [0,1]
        # Use torchvision transforms to ensure correct dtype and scaling
        import torchvision.transforms as T
        to_tensor = T.ToTensor()
        hr_t = to_tensor(img)
        lr_t = to_tensor(lr)

        targets = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)
        }

        return lr_t, hr_t, targets


def collate_fn(batch):
    """Custom collate function to batch LR/HR tensors and keep targets as a list.
    Batch: list of (lr_t, hr_t, targets)
    Returns: lr_batch, hr_batch, targets_list
    """
    lrs, hrs, targets = zip(*batch)
    lr_batch = torch.stack(lrs, 0)
    hr_batch = torch.stack(hrs, 0)
    targets_list = list(targets)
    return lr_batch, hr_batch, targets_list
