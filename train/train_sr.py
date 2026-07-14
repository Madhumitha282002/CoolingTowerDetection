"""Pretrain SR model on (LR, HR) pairs using L1 loss.
Usage: python train/train_sr.py --config configs/sr_pretrain.yaml
"""
import argparse
import os
import sys
from pathlib import Path
# Ensure repo root is on sys.path so this script can be run as a standalone subprocess
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from sr_model.transformer_sr import SimpleTransformerSR
from datasets.paired_dataset import PairedDataset
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
import subprocess

# Perceptual loss imports
import torchvision.models as models
import torchvision.transforms as transforms

from utils.config import ConfigError, load_config, save_resolved_config
from utils.metrics import compute_sr_metrics


def get_git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def save_checkpoint(state, path):
    torch.save(state, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    try:
        cfg = load_config(args.config, mode="sr")
    except ConfigError as exc:
        print(str(exc))
        sys.exit(2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = cfg["output_dir"]
    log_dir = cfg["log_dir"]
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    run_id = cfg.get("experiment_id", f"sr_pretrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    checkpoint_dir = cfg["checkpoint"]["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Parse and coerce config fields
    seed = int(cfg.get("seed", 42))
    batch_size = int(cfg.get("batch_size", 2))
    epochs = int(cfg.get("epochs", 1))

    validation_cfg = cfg["validation"]
    checkpoint_cfg = cfg["checkpoint"]
    tracking_cfg = cfg["tracking"]
    optimization_cfg = cfg["optimization"]
    scheduler_cfg = cfg["scheduler"]
    dataloader_cfg = cfg["dataloader"]
    joint_cfg = cfg["joint_training"]

    # dataset
    from datasets.paired_dataset import collate_fn
    lr_size = tuple(cfg.get("lr_size")) if cfg.get("lr_size") else None
    crop_lr_size = tuple(cfg.get("crop_lr_size")) if cfg.get("crop_lr_size") else None
    ds = PairedDataset(root=cfg.get("dataset", "data"), split=cfg.get("split", "train"), seed=seed, lr_size=lr_size, crop_lr_size=crop_lr_size)
    val_split = validation_cfg.get("val_split", "val")
    val_ds = PairedDataset(root=cfg.get("dataset", "data"), split=val_split, seed=seed, lr_size=lr_size, crop_lr_size=crop_lr_size)

    oversample_pos = bool(cfg.get("oversample_pos", False))
    pos_fraction = cfg.get("pos_fraction", None)
    pos_weight = float(cfg.get("pos_weight", 1.0))
    neg_weight = float(cfg.get("neg_weight", 1.0))

    num_workers = int(dataloader_cfg["num_workers"])
    pin_memory = bool(dataloader_cfg["pin_memory"])
    prefetch_factor = int(dataloader_cfg["prefetch_factor"]) if num_workers > 0 else None
    persistent_workers = bool(dataloader_cfg["persistent_workers"]) if num_workers > 0 else False

    if oversample_pos:
        weights = ds.get_sampling_weights(pos_fraction=pos_fraction, pos_weight=pos_weight, neg_weight=neg_weight)
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(ds), replacement=True)
        dl = DataLoader(ds, batch_size=batch_size, sampler=sampler, shuffle=False, collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory, prefetch_factor=prefetch_factor, persistent_workers=persistent_workers)
    else:
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory, prefetch_factor=prefetch_factor, persistent_workers=persistent_workers)

    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory, prefetch_factor=prefetch_factor, persistent_workers=persistent_workers)

    sr_cfg = cfg.get("sr_model", {})
    model = SimpleTransformerSR(**sr_cfg)
    model.to(device)

    betas = tuple(optimization_cfg["betas"])
    if optimization_cfg["optimizer"] == "adamw":
        opt = optim.AdamW(model.parameters(), lr=optimization_cfg["lr"], betas=betas, eps=optimization_cfg["eps"], weight_decay=optimization_cfg["weight_decay"])
    else:
        opt = optim.Adam(model.parameters(), lr=optimization_cfg["lr"], betas=betas, eps=optimization_cfg["eps"], weight_decay=optimization_cfg["weight_decay"])
    l1_loss_fn = nn.L1Loss()

    # Perceptual loss setup
    class PerceptualLoss(nn.Module):
        def __init__(self, resize=True):
            super().__init__()
            vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
            for param in vgg.parameters():
                param.requires_grad = False
            self.vgg = vgg
            self.resize = resize
            self.transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        def forward(self, sr, hr):
            # sr, hr: (B, C, H, W), values in [0, 1]
            if self.resize and sr.shape[2:] != (224, 224):
                sr = nn.functional.interpolate(sr, size=(224, 224), mode='bilinear', align_corners=False)
                hr = nn.functional.interpolate(hr, size=(224, 224), mode='bilinear', align_corners=False)
            sr = self.transform(sr)
            hr = self.transform(hr)
            feat_sr = self.vgg(sr)
            feat_hr = self.vgg(hr)
            return nn.functional.l1_loss(feat_sr, feat_hr)

    perceptual_loss_fn = PerceptualLoss().to(device)

    def compute_sr_loss(sr, hr):
        """Compute SR loss with optional breakdown of components.
        
        Returns:
            loss: Total loss value
            l1_component: L1 loss component (always computed)
            perceptual_component: Perceptual loss component (0 if not used)
        """
        loss_type = joint_cfg.get("sr_loss", "l1")
        l1_component = l1_loss_fn(sr, hr)
        perceptual_component = torch.tensor(0.0, device=sr.device)
        
        if loss_type == "l1":
            loss = l1_component
        elif loss_type == "charbonnier":
            diff = sr - hr
            loss = torch.mean(torch.sqrt(diff * diff + 1.0e-6))
        elif loss_type == "perceptual":
            perceptual_component = perceptual_loss_fn(sr, hr)
            loss = l1_component + 0.1 * perceptual_component
        else:
            raise ValueError(f"Unsupported sr_loss: {loss_type}")
        
        return loss, l1_component, perceptual_component

    # Save config snapshot and git hash
    save_resolved_config(cfg, log_dir, run_id)
    with open(os.path.join(log_dir, f"{run_id}_git.txt"), "w") as f:
        f.write(get_git_hash())

    if tracking_cfg.get("enabled"):
        try:
            import wandb
            wandb.init(project=tracking_cfg.get("project"), name=tracking_cfg.get("run_name"), config=cfg)
        except Exception as exc:
            raise RuntimeError(f"Tracking enabled but wandb failed to initialize: {exc}")

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.get("amp", False))
    scheduler = None
    if scheduler_cfg.get("type") == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    elif scheduler_cfg.get("type") == "step":
        scheduler = optim.lr_scheduler.StepLR(opt, step_size=scheduler_cfg["step_size"], gamma=scheduler_cfg["gamma"])
    elif scheduler_cfg.get("type") == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=scheduler_cfg["plateau_patience"], factor=scheduler_cfg["plateau_factor"])
    base_lr = optimization_cfg["lr"]

    best_metric = None
    early_best = None
    early_stop_count = 0
    last_eval_metrics = {}

    def run_eval():
        model.eval()
        sr_metrics = cfg["metrics"]["sr_metrics"]
        values = {m: [] for m in sr_metrics}
        with torch.no_grad():
            for lr_batch, hr_batch, _targets in val_dl:
                lr_batch = lr_batch.to(device)
                hr_batch = hr_batch.to(device)
                sr_batch = model(lr_batch)
                for m, v in compute_sr_metrics(sr_batch, hr_batch, sr_metrics).items():
                    values[m].append(v)
        return {m: float(sum(vals) / len(vals)) if vals else 0.0 for m, vals in values.items()}

    if validation_cfg.get("eval_on_start"):
        last_eval_metrics = run_eval()
        print(f"Eval start metrics: {last_eval_metrics}")

    for epoch in range(epochs):
        if scheduler_cfg.get("warmup_epochs", 0) > 0 and epoch < scheduler_cfg.get("warmup_epochs", 0):
            scale = float(epoch + 1) / float(scheduler_cfg.get("warmup_epochs", 1))
            for group in opt.param_groups:
                group["lr"] = base_lr * scale
        model.train()
        for i, (lr, hr, targets) in enumerate(dl):
            lr = lr.to(device)
            hr = hr.to(device)

            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=cfg.get("amp", False)):
                sr = model(lr)
                # Clamp output to [0, 1] for perceptual loss
                sr_clamped = torch.clamp(sr, 0, 1)
                hr_clamped = torch.clamp(hr, 0, 1)
                loss, l1_loss, perceptual_loss = compute_sr_loss(sr_clamped, hr_clamped)
            scaler.scale(loss).backward()
            clip_norm = optimization_cfg.get("clip_grad_norm")
            if clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            scaler.step(opt)
            scaler.update()

            if i % 10 == 0:
                print(f"Epoch {epoch} Iter {i} Loss {loss.item():.4f} (L1: {l1_loss.item():.4f}, Perceptual: {perceptual_loss.item():.4f})")

        if validation_cfg.get("eval_on_end") or ((epoch + 1) % validation_cfg.get("eval_every_n_epochs", 1) == 0):
            last_eval_metrics = run_eval()
            print(f"Eval metrics (epoch {epoch + 1}): {last_eval_metrics}")

        metric_name = checkpoint_cfg.get("best_metric")
        metric_val = last_eval_metrics.get(metric_name)
        if checkpoint_cfg.get("save_best") and metric_val is not None:
            if best_metric is None or metric_val > best_metric:
                best_metric = metric_val
                best_path = os.path.join(checkpoint_dir, f"{run_id}_best.pth")
                save_checkpoint({"model_state": model.state_dict(), "opt_state": opt.state_dict(), "epoch": epoch}, best_path)

        if checkpoint_cfg.get("save_last"):
            last_path = os.path.join(checkpoint_dir, f"{run_id}_last.pth")
            save_checkpoint({"model_state": model.state_dict(), "opt_state": opt.state_dict(), "epoch": epoch}, last_path)

        if (epoch + 1) % checkpoint_cfg.get("save_every_n_epochs", 1) == 0:
            epoch_path = os.path.join(checkpoint_dir, f"{run_id}_epoch_{epoch + 1}.pth")
            save_checkpoint({"model_state": model.state_dict(), "opt_state": opt.state_dict(), "epoch": epoch}, epoch_path)

        early_cfg = validation_cfg.get("early_stopping", {})
        if early_cfg.get("enabled"):
            early_metric = early_cfg.get("metric")
            early_val = last_eval_metrics.get(early_metric)
            if early_val is None:
                raise RuntimeError(f"Early stopping metric {early_metric} not available in eval metrics")
            if early_best is None or early_val > early_best + early_cfg.get("min_delta", 0.0):
                early_best = early_val
                early_stop_count = 0
            else:
                early_stop_count += 1
            if early_stop_count >= early_cfg.get("patience", 1):
                print(f"Early stopping triggered at epoch {epoch + 1}")
                break

        if scheduler is not None:
            if scheduler_cfg.get("type") == "plateau":
                metric_name = checkpoint_cfg.get("best_metric")
                scheduler.step(last_eval_metrics.get(metric_name, 0.0))
            else:
                scheduler.step()

    print("Pretrain complete. Checkpoints saved to", checkpoint_dir)


if __name__ == '__main__':
    main()
