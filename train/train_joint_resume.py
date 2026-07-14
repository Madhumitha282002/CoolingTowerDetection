"""Joint fine-tuning script for SR + Detector.
Usage: python train/train_joint.py --config configs/joint_finetune.yaml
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
import torch.distributed as dist
from torch.utils.data import DataLoader, WeightedRandomSampler, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from sr_model.transformer_sr import SimpleTransformerSR
from sr_model.swinir import SwinIR
from datasets.paired_dataset import PairedDataset
from detector.yolo_wrapper import YOLOWrapper
from pipeline.sr_yolo_pipeline import SRYOLOPipeline
import torch.optim as optim
from datetime import datetime
import subprocess
import torch.nn as nn

from utils.config import ConfigError, load_config, save_resolved_config
from utils.metrics import compute_detection_metrics, compute_sr_metrics


def get_git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def save_checkpoint(state, path):
    torch.save(state, path)


class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1.0e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))


class PerceptualLoss(nn.Module):
    def __init__(self, resize=True):
        super().__init__()
        import torchvision.models as models
        import torchvision.transforms as transforms

        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        self.resize = resize
        self.transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def forward(self, sr, hr):
        if self.resize and sr.shape[2:] != (224, 224):
            sr = nn.functional.interpolate(sr, size=(224, 224), mode="bilinear", align_corners=False)
            hr = nn.functional.interpolate(hr, size=(224, 224), mode="bilinear", align_corners=False)
        sr = self.transform(torch.clamp(sr, 0, 1))
        hr = self.transform(torch.clamp(hr, 0, 1))
        feat_sr = self.vgg(sr)
        feat_hr = self.vgg(hr)
        return nn.functional.l1_loss(feat_sr, feat_hr)


def build_sr_loss(loss_name):
    if loss_name == "l1":
        return nn.L1Loss()
    if loss_name == "charbonnier":
        return CharbonnierLoss()
    if loss_name == "perceptual":
        return PerceptualLoss()
    raise ValueError(f"Unsupported sr_loss: {loss_name}")


def build_optimizer(opt_cfg, params):
    betas = tuple(opt_cfg["betas"])
    if opt_cfg["optimizer"] == "adamw":
        return optim.AdamW(params, lr=opt_cfg["lr"], betas=betas, eps=opt_cfg["eps"], weight_decay=opt_cfg["weight_decay"])
    return optim.Adam(params, lr=opt_cfg["lr"], betas=betas, eps=opt_cfg["eps"], weight_decay=opt_cfg["weight_decay"])


def build_scheduler(sched_cfg, optimizer, epochs):
    if sched_cfg["type"] == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if sched_cfg["type"] == "step":
        return optim.lr_scheduler.StepLR(optimizer, step_size=sched_cfg["step_size"], gamma=sched_cfg["gamma"])
    if sched_cfg["type"] == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=sched_cfg["plateau_patience"], factor=sched_cfg["plateau_factor"])
    return None


def apply_warmup_lr(optimizer, base_lr, epoch, warmup_epochs):
    if warmup_epochs <= 0 or epoch >= warmup_epochs:
        return
    scale = float(epoch + 1) / float(warmup_epochs)
    for group in optimizer.param_groups:
        group["lr"] = base_lr * scale


def evaluate_joint(cfg, pipeline, detector, val_loader, device, det_target):
    pipeline.eval()
    detector.eval()
    sr_metrics = cfg["metrics"]["sr_metrics"]
    det_metrics = cfg["metrics"]["det_metrics"]
    sr_values = {m: [] for m in sr_metrics}
    preds_all = []
    targets_all = []
    sizes_all = []

    with torch.no_grad():
        for lr_imgs, hr, targets in val_loader:
            lr_imgs = lr_imgs.to(device)
            hr = hr.to(device)
            targets_list = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in targets]
            out = pipeline(lr_imgs, hr, targets_list, compute_det=True)
            sr_out = out["sr"]
            for m, v in compute_sr_metrics(sr_out, hr, sr_metrics).items():
                sr_values[m].append(v)

            if det_metrics:
                eval_target = det_target if det_target != "both" else "sr_output"
                if eval_target == "lr_input":
                    det_input = lr_imgs
                    image_sizes = [(lr_imgs.shape[3], lr_imgs.shape[2])] * lr_imgs.shape[0]
                    targets_eval = pipeline._scale_targets(targets_list, (hr.shape[3], hr.shape[2]), (lr_imgs.shape[3], lr_imgs.shape[2]))
                else:
                    det_input = sr_out
                    image_sizes = [(hr.shape[3], hr.shape[2])] * hr.shape[0]
                    targets_eval = targets_list
                det_input = det_input.float().clamp(0.0, 1.0)
                det_loss, preds = detector.forward(det_input, targets_eval)
                preds_all.extend(preds)
                targets_all.extend(targets_eval)
                sizes_all.extend(image_sizes)

    metrics = {m: float(sum(vals) / len(vals)) if vals else 0.0 for m, vals in sr_values.items()}
    if det_metrics:
        metrics.update(compute_detection_metrics(preds_all, targets_all, sizes_all, det_metrics))
    return metrics


def _extract_state_dict(ckpt, keys):
    if isinstance(ckpt, dict):
        for key in keys:
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key], key
        if ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            return ckpt, "root"
    return None, None


def _validate_state_dict_shapes(model, state_dict):
    model_state = model.state_dict()
    mismatches = []
    for key, tensor in state_dict.items():
        if key in model_state and model_state[key].shape != tensor.shape:
            mismatches.append((key, tuple(tensor.shape), tuple(model_state[key].shape)))
    if mismatches:
        preview = "\n".join([f"- {k}: ckpt{ckpt_shape} != model{model_shape}" for k, ckpt_shape, model_shape in mismatches[:10]])
        raise RuntimeError(
            "Checkpoint/model shape mismatch detected."
            f"\nFirst mismatches:\n{preview}\n"
            "Verify sr_model config matches the checkpoint architecture."
        )


def init_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        # Allow backend override via env var
        backend = os.environ.get("TORCH_DISTRIBUTED_BACKEND")
        if backend is None:
            backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    try:
        cfg = load_config(args.config, mode="joint")
    except ConfigError as exc:
        print(str(exc))
        sys.exit(2)

    is_distributed, rank, world_size, local_rank = init_distributed()
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}" if is_distributed else "cuda")
    else:
        device = torch.device("cpu")

    output_dir = cfg["output_dir"]
    log_dir = cfg["log_dir"]
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    run_id = cfg.get("experiment_id", f"joint_finetune_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    checkpoint_dir = cfg["checkpoint"]["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Parse and coerce config fields
    seed = int(cfg.get("seed", 42))
    batch_size = int(cfg.get("batch_size", 2))
    epochs = int(cfg.get("epochs", 1))
    w_sr = float(cfg.get("w_sr", 1.0))
    w_det = float(cfg.get("w_det", 1.0))
    amp = bool(cfg.get("amp", False))
    grad_accum_steps = int(cfg.get("grad_accum_steps", 1))
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be >= 1")

    validation_cfg = cfg["validation"]
    metrics_cfg = cfg["metrics"]
    checkpoint_cfg = cfg["checkpoint"]
    tracking_cfg = cfg["tracking"]
    optimization_cfg = cfg["optimization"]
    scheduler_cfg = cfg["scheduler"]
    dataloader_cfg = cfg["dataloader"]
    joint_cfg = cfg["joint_training"]
    sr_plateau_cfg = cfg["sr_plateau"]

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

    if is_distributed and oversample_pos:
        if rank == 0:
            print("Warning: oversample_pos disabled for DDP; using DistributedSampler.")
        oversample_pos = False

    num_workers = int(dataloader_cfg["num_workers"])
    pin_memory = bool(dataloader_cfg["pin_memory"])
    prefetch_factor = int(dataloader_cfg["prefetch_factor"]) if num_workers > 0 else None
    persistent_workers = bool(dataloader_cfg["persistent_workers"]) if num_workers > 0 else False

    if is_distributed:
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True)
        dl = DataLoader(ds, batch_size=batch_size, sampler=sampler, shuffle=False, collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory, prefetch_factor=prefetch_factor, persistent_workers=persistent_workers)
    elif oversample_pos:
        weights = ds.get_sampling_weights(pos_fraction=pos_fraction, pos_weight=pos_weight, neg_weight=neg_weight)
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(ds), replacement=True)
        dl = DataLoader(ds, batch_size=batch_size, sampler=sampler, shuffle=False, collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory, prefetch_factor=prefetch_factor, persistent_workers=persistent_workers)
    else:
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory, prefetch_factor=prefetch_factor, persistent_workers=persistent_workers)

    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory, prefetch_factor=prefetch_factor, persistent_workers=persistent_workers)

    sr_arch = str(cfg.get("sr_arch", "swinir")).lower()
    sr_cfg = dict(cfg.get("sr_model", {}))
    if sr_arch == "swinir":
        if "in_ch" in sr_cfg and "in_chans" not in sr_cfg:
            sr_cfg["in_chans"] = sr_cfg.pop("in_ch")
        if "scale" in sr_cfg and "upscale" not in sr_cfg:
            sr_cfg["upscale"] = sr_cfg.pop("scale")
        if "depth" in sr_cfg and "depths" not in sr_cfg:
            depth_val = int(sr_cfg.pop("depth"))
            sr_cfg["depths"] = [depth_val]
        if "num_heads" in sr_cfg and isinstance(sr_cfg["num_heads"], int):
            num_heads_val = int(sr_cfg["num_heads"])
            depth_count = len(sr_cfg.get("depths", [])) or 1
            sr_cfg["num_heads"] = [num_heads_val] * depth_count
        sr_model = SwinIR(**sr_cfg)
    else:
        sr_model = SimpleTransformerSR(**sr_cfg)
    sr_checkpoint = cfg.get("sr_checkpoint", None)
    if sr_checkpoint:
        ckpt_path = os.path.expanduser(str(sr_checkpoint))
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict, key_used = _extract_state_dict(ckpt, keys=["params", "model_state", "state_dict", "sr_state"])
        if state_dict is None:
            raise RuntimeError(f"No compatible state_dict found in SR checkpoint: {ckpt_path}")
        _validate_state_dict_shapes(sr_model, state_dict)
        missing, unexpected = sr_model.load_state_dict(state_dict, strict=False)
        if rank == 0:
            print(f"Loaded SR checkpoint from {ckpt_path} (key={key_used}).")
            if missing:
                print(f"SR checkpoint missing keys: {missing}")
            if unexpected:
                print(f"SR checkpoint unexpected keys: {unexpected}")
    det_cfg = cfg["detection"]
    model_yaml = det_cfg.get("model_yaml", None)
    if model_yaml:
        model_yaml = os.path.expanduser(str(model_yaml))
        if not os.path.isfile(model_yaml):
            raise FileNotFoundError(f"YOLO weights not found: {model_yaml}")
    detector = YOLOWrapper(model_cfg=model_yaml, device=device, anchors=det_cfg.get("anchors"))
    if model_yaml and not detector.ultralytics_available:
        detail = f" Root cause: {detector.load_error}" if detector.load_error else ""
        raise RuntimeError("Ultralytics YOLO failed to load. Install ultralytics and verify the weights file." + detail)
    detector.to(device)
    sr_loss_fn = build_sr_loss(joint_cfg.get("sr_loss", "l1"))
    pipeline = SRYOLOPipeline(sr_model, detector, sr_loss_fn=sr_loss_fn, w_sr=w_sr, w_det=w_det, detection_target=joint_cfg.get("detection_target", "sr_output"))

    pipeline.to(device)
    if is_distributed:
        pipeline = DDP(pipeline, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=True)

    def set_detector_trainable(is_trainable: bool):
        try:
            for p in detector.model.parameters():
                p.requires_grad = is_trainable
        except Exception:
            pass

    # Configure trainable params
    sr_trainable = not joint_cfg.get("freeze_sr", False)
    det_trainable = not joint_cfg.get("freeze_det", False)
    for p in sr_model.parameters():
        p.requires_grad = sr_trainable
    set_detector_trainable(det_trainable)

    warmup_mode = joint_cfg.get("warmup_mode", "plateau")
    sr_only_warmup_epochs = int(joint_cfg.get("sr_only_warmup_epochs", 0))
    detector_frozen = det_trainable is False or warmup_mode in ("plateau", "epochs")
    if warmup_mode == "epochs" and sr_only_warmup_epochs == 0:
        detector_frozen = det_trainable is False
    if detector_frozen:
        set_detector_trainable(False)

    # Optimizer starts with SR params only
    opt = build_optimizer(optimization_cfg, [p for p in sr_model.parameters() if p.requires_grad])
    # scaler = torch.cuda.amp.GradScaler(enabled=amp)
    # scaler = torch.amp.GradScaler('cuda', enabled=amp)
    scaler = torch.amp.GradScaler('cuda', enabled=amp, init_scale=256, growth_interval=200)
    scheduler = build_scheduler(scheduler_cfg, opt, epochs)
    base_lr = optimization_cfg["lr"]

    # Optional resume from joint checkpoint
    start_epoch = 0
    resume_path = checkpoint_cfg.get("resume_path")
    if resume_path:
        resume_path = os.path.expanduser(str(resume_path))
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu")
        sr_state = ckpt.get("sr_state")
        if isinstance(sr_state, dict):
            sr_model.load_state_dict(sr_state, strict=False)
        det_state = ckpt.get("detector_state")
        if isinstance(det_state, dict):
            try:
                detector.model.load_state_dict(det_state, strict=False)
            except Exception:
                pass
        opt_state = ckpt.get("opt_state")
        if isinstance(opt_state, dict):
            try:
                opt.load_state_dict(opt_state)
            except Exception:
                pass
        ckpt_epoch = ckpt.get("epoch")
        if isinstance(ckpt_epoch, int) and ckpt_epoch >= 0:
            start_epoch = ckpt_epoch + 1
        if rank == 0:
            print(f"Resuming from {resume_path} at epoch {start_epoch}.")

    # Save config snapshot and git hash
    if rank == 0:
        save_resolved_config(cfg, log_dir, run_id)
        with open(os.path.join(log_dir, f"{run_id}_git.txt"), "w") as f:
            f.write(get_git_hash())

    if tracking_cfg.get("enabled"):
        try:
            import wandb
            wandb.init(project=tracking_cfg.get("project"), name=tracking_cfg.get("run_name"), config=cfg)
        except Exception as exc:
            raise RuntimeError(f"Tracking enabled but wandb failed to initialize: {exc}")

    sr_best = None
    sr_plateau_count = 0
    best_metric = None
    early_best = None
    early_stop_count = 0
    last_eval_metrics = {}

    # if validation_cfg.get("eval_on_start") and rank == 0:
    if is_distributed:
        dist.barrier()

    if validation_cfg.get("eval_on_start") and rank == 0:
        eval_pipeline = pipeline.module if is_distributed else pipeline
        last_eval_metrics = evaluate_joint(cfg, pipeline, detector, val_dl, device, joint_cfg.get("detection_target", "sr_output"))
        print(f"Eval start metrics: {last_eval_metrics}")

    if is_distributed:
        dist.barrier()

    for epoch in range(start_epoch, epochs):
        apply_warmup_lr(opt, base_lr, epoch, scheduler_cfg.get("warmup_epochs", 0))
        pipeline.train()
        if is_distributed:
            dl.sampler.set_epoch(epoch)
        if rank == 0:
            progress = tqdm(enumerate(dl), total=len(dl), desc=f"Epoch {epoch+1}/{epochs}")
            iterator = progress
        else:
            progress = None
            iterator = enumerate(dl)
        opt.zero_grad(set_to_none=True)
        for i, (lr_imgs, hr, targets) in iterator:
            lr_imgs = lr_imgs.to(device)
            hr = hr.to(device)
            # targets is a list of per-sample dicts; move tensors to device
            targets_list = []
            for t in targets:
                targets_list.append({"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)})

            # with torch.cuda.amp.autocast(enabled=amp):
            with torch.amp.autocast('cuda', enabled=amp):
                out = pipeline(lr_imgs, hr, targets_list, compute_det=not detector_frozen)
                loss = out["loss"] / grad_accum_steps
            if amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            is_step = ((i + 1) % grad_accum_steps == 0) or (i + 1 == len(dl))
            if is_step:
                clip_norm = optimization_cfg.get("clip_grad_norm")
                if clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(pipeline.parameters(), max_norm=clip_norm)
                if amp:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)

            # Warmup handling
            sr_loss_val = out["sr_loss"].item() if isinstance(out["sr_loss"], torch.Tensor) else float(out["sr_loss"])
            if detector_frozen:
                if warmup_mode == "epochs" and epoch + 1 >= sr_only_warmup_epochs:
                    detector_frozen = False
                    set_detector_trainable(True)
                elif warmup_mode == "plateau":
                    if sr_best is None:
                        sr_best = sr_loss_val
                        sr_plateau_count = 0
                    if sr_loss_val < sr_best - sr_plateau_cfg["sr_plateau_delta"]:
                        sr_best = sr_loss_val
                        sr_plateau_count = 0
                    else:
                        sr_plateau_count += 1

                    if sr_plateau_count >= sr_plateau_cfg["sr_plateau_patience"]:
                        detector_frozen = False
                        set_detector_trainable(True)

                if not detector_frozen:
                    params = [p for p in sr_model.parameters() if p.requires_grad]
                    try:
                        params += list(detector.model.parameters())
                    except Exception:
                        pass
                    opt = build_optimizer(optimization_cfg, params)
                    scheduler = build_scheduler(scheduler_cfg, opt, epochs)
                    opt.zero_grad(set_to_none=True)

            if i % 10 == 0:
                phase = "SR-only" if detector_frozen else "Joint"
                if progress is not None:
                    progress.set_postfix({
                        "phase": phase,
                        "loss": f"{loss.item():.4f}",
                        "sr": f"{out['sr_loss']:.4f}",
                        "det": f"{out['det_loss']:.4f}",
                    })
        if is_distributed:
            dist.barrier()

        if rank == 0:
            if validation_cfg.get("eval_on_end") or ((epoch + 1) % validation_cfg.get("eval_every_n_epochs", 1) == 0):
                eval_pipeline = pipeline.module if is_distributed else pipeline
                last_eval_metrics = evaluate_joint(cfg, eval_pipeline, detector, val_dl, device, joint_cfg.get("detection_target", "sr_output"))
                print(f"Eval metrics (epoch {epoch + 1}): {last_eval_metrics}")

            metric_name = checkpoint_cfg.get("best_metric")
            metric_val = last_eval_metrics.get(metric_name)
            if checkpoint_cfg.get("save_best") and metric_val is not None:
                if best_metric is None or metric_val > best_metric:
                    best_metric = metric_val
                    best_path = os.path.join(checkpoint_dir, f"{run_id}_best.pth")
                    save_checkpoint({
                        "sr_state": sr_model.state_dict(),
                        "detector_state": getattr(detector.model, "state_dict", lambda: None)(),
                        "opt_state": opt.state_dict(),
                        "epoch": epoch,
                    }, best_path)

            if checkpoint_cfg.get("save_last"):
                last_path = os.path.join(checkpoint_dir, f"{run_id}_last.pth")
                save_checkpoint({
                    "sr_state": sr_model.state_dict(),
                    "detector_state": getattr(detector.model, "state_dict", lambda: None)(),
                    "opt_state": opt.state_dict(),
                    "epoch": epoch,
                }, last_path)

            if (epoch + 1) % checkpoint_cfg.get("save_every_n_epochs", 1) == 0:
                epoch_path = os.path.join(checkpoint_dir, f"{run_id}_epoch_{epoch + 1}.pth")
                save_checkpoint({
                    "sr_state": sr_model.state_dict(),
                    "detector_state": getattr(detector.model, "state_dict", lambda: None)(),
                    "opt_state": opt.state_dict(),
                    "epoch": epoch,
                }, epoch_path)

            early_cfg = validation_cfg.get("early_stopping", {})
            should_stop = torch.tensor([0], device=device)
            if rank == 0:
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
                        should_stop[0] = 1

            if is_distributed:
                dist.broadcast(should_stop, src=0)
            if should_stop.item():
                break
            early_cfg = validation_cfg.get("early_stopping", {})
            should_stop = torch.tensor([0], device=device)
            if rank == 0:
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
                        should_stop[0] = 1

            if is_distributed:
                dist.broadcast(should_stop, src=0)
            if should_stop.item():
                break

        if is_distributed:
            dist.barrier()

        if scheduler is not None:
            if scheduler_cfg.get("type") == "plateau":
                metric_name = checkpoint_cfg.get("best_metric")
                scheduler.step(last_eval_metrics.get(metric_name, 0.0))
            else:
                scheduler.step()

    if rank == 0:
        print("Joint training complete. Checkpoints saved to", checkpoint_dir)


if __name__ == '__main__':
    main()
