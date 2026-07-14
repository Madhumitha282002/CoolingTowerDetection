"""Configuration loading, defaults resolution, and validation."""
import copy
import os
from typing import Any, Dict, Iterable, Tuple

import yaml


class ConfigError(ValueError):
    pass


_VALID_SR_METRICS = {"psnr", "ssim"}
_VALID_DET_METRICS = {"map_50", "map_50_95"}
_VALID_OPTIMIZERS = {"adam", "adamw"}
_VALID_SCHEDULERS = {"cosine", "step", "plateau"}
_VALID_SR_LOSSES = {"l1", "charbonnier", "perceptual", "gan"}
_VALID_DET_TARGETS = {"sr_output", "lr_input", "both"}
_VALID_WARMUP_MODES = {"epochs", "plateau"}


def load_config(path: str, mode: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}
    return resolve_config(raw, mode=mode, source_path=path)


def resolve_config(cfg: Dict[str, Any], mode: str, source_path: str = "<config>") -> Dict[str, Any]:
    if not isinstance(cfg, dict):
        raise ConfigError(f"{source_path}: expected YAML mapping at root")
    resolved = copy.deepcopy(cfg)

    _apply_legacy_mappings(resolved)
    _apply_defaults(resolved, mode)
    _validate_config(resolved, mode, source_path)
    return resolved


def _apply_legacy_mappings(cfg: Dict[str, Any]) -> None:
    validation = cfg.setdefault("validation", {})
    if "eval_every" in cfg and "eval_every_n_epochs" not in validation:
        validation["eval_every_n_epochs"] = cfg.pop("eval_every")
    if "save_every" in cfg and "save_every_n_epochs" not in validation:
        validation["save_every_n_epochs"] = cfg.pop("save_every")

    if "sr_plateau" not in cfg:
        sr_plateau = {}
        if "sr_plateau_patience" in cfg:
            sr_plateau["sr_plateau_patience"] = cfg.pop("sr_plateau_patience")
        if "sr_plateau_delta" in cfg:
            sr_plateau["sr_plateau_delta"] = cfg.pop("sr_plateau_delta")
        if sr_plateau:
            cfg["sr_plateau"] = sr_plateau

    detection = cfg.setdefault("detection", {})
    if "yolo_model" in cfg and "model_yaml" not in detection:
        detection["model_yaml"] = cfg.get("yolo_model")

    if "checkpoint" not in cfg:
        cfg["checkpoint"] = {}
    if "output_dir" in cfg and "checkpoint_dir" not in cfg["checkpoint"]:
        cfg["checkpoint"]["checkpoint_dir"] = cfg["output_dir"]


def _apply_defaults(cfg: Dict[str, Any], mode: str) -> None:
    cfg.setdefault("output_dir", "logs")
    cfg.setdefault("log_dir", cfg["output_dir"])

    validation = cfg.setdefault("validation", {})
    validation.setdefault("val_split", "val")
    validation.setdefault("eval_every_n_epochs", 1)
    validation.setdefault("save_every_n_epochs", 1)
    validation.setdefault("eval_on_start", False)
    validation.setdefault("eval_on_end", True)
    early = validation.setdefault("early_stopping", {})
    early.setdefault("enabled", False)
    early.setdefault("metric", "map_50_95")
    early.setdefault("patience", 10)
    early.setdefault("min_delta", 0.0)

    metrics = cfg.setdefault("metrics", {})
    metrics.setdefault("sr_metrics", ["psnr", "ssim"])
    if mode == "sr":
        metrics.setdefault("det_metrics", [])
    else:
        metrics.setdefault("det_metrics", ["map_50", "map_50_95"])

    checkpoint = cfg.setdefault("checkpoint", {})
    checkpoint.setdefault("save_last", True)
    checkpoint.setdefault("save_best", True)
    checkpoint.setdefault("save_every_n_epochs", validation.get("save_every_n_epochs", 1))
    if mode == "sr":
        checkpoint.setdefault("best_metric", "psnr")
    else:
        checkpoint.setdefault("best_metric", "map_50_95")
    checkpoint.setdefault("checkpoint_dir", cfg.get("output_dir", "logs"))

    tracking = cfg.setdefault("tracking", {})
    tracking.setdefault("enabled", False)
    tracking.setdefault("project", None)
    tracking.setdefault("run_name", None)

    optimization = cfg.setdefault("optimization", {})
    if mode == "joint":
        optimization.setdefault("lr", cfg.get("lr", 1.0e-5))
    else:
        optimization.setdefault("lr", cfg.get("lr", 1.0e-4))
    optimization.setdefault("optimizer", "adamw")
    optimization.setdefault("weight_decay", 0.0)
    optimization.setdefault("betas", [0.9, 0.999])
    optimization.setdefault("eps", 1.0e-8)
    optimization.setdefault("clip_grad_norm", None)

    scheduler = cfg.setdefault("scheduler", {})
    scheduler.setdefault("type", "cosine")
    scheduler.setdefault("warmup_epochs", 5)
    scheduler.setdefault("step_size", 30)
    scheduler.setdefault("gamma", 0.1)
    scheduler.setdefault("plateau_patience", 10)
    scheduler.setdefault("plateau_factor", 0.1)

    dataloader = cfg.setdefault("dataloader", {})
    dataloader.setdefault("num_workers", 4)
    dataloader.setdefault("pin_memory", True)
    dataloader.setdefault("prefetch_factor", 2)
    dataloader.setdefault("persistent_workers", True)

    detection = cfg.setdefault("detection", {})
    detection.setdefault("num_classes", 1)
    detection.setdefault("class_names", ["class0"])
    detection.setdefault("input_size", 640)
    detection.setdefault("augmentations", {
        "mosaic": True,
        "mixup": False,
        "hsv": True,
        "scale": True,
        "flip": True,
    })
    detection.setdefault("model_yaml", detection.get("model_yaml", None))
    detection.setdefault("anchors", detection.get("anchors", None))

    joint = cfg.setdefault("joint_training", {})
    joint.setdefault("freeze_sr", False)
    joint.setdefault("freeze_det", False)
    joint.setdefault("sr_only_warmup_epochs", 0)
    joint.setdefault("warmup_mode", "plateau")
    joint.setdefault("sr_loss", "l1")
    joint.setdefault("detection_target", "sr_output")

    sr_plateau = cfg.setdefault("sr_plateau", {})
    sr_plateau.setdefault("sr_plateau_patience", 100)
    sr_plateau.setdefault("sr_plateau_delta", 1.0e-4)


def _validate_config(cfg: Dict[str, Any], mode: str, source_path: str) -> None:
    allowed = _allowed_top_level(mode)
    unknown = sorted(set(cfg.keys()) - allowed)
    if unknown:
        raise ConfigError(f"{source_path}: unknown top-level keys: {unknown}")

    validation = cfg["validation"]
    _require_int(validation, "eval_every_n_epochs", source_path, min_val=1)
    _require_int(validation, "save_every_n_epochs", source_path, min_val=1)
    if not isinstance(validation.get("val_split"), str):
        raise ConfigError(f"{source_path}: validation.val_split must be a string")

    metrics = cfg["metrics"]
    _validate_metrics(metrics, source_path)

    checkpoint = cfg["checkpoint"]
    _require_int(checkpoint, "save_every_n_epochs", source_path, min_val=1)
    if checkpoint.get("best_metric") not in _VALID_DET_METRICS and checkpoint.get("best_metric") not in _VALID_SR_METRICS:
        raise ConfigError(f"{source_path}: checkpoint.best_metric must be one of {sorted(_VALID_DET_METRICS | _VALID_SR_METRICS)}")

    tracking = cfg["tracking"]
    if not isinstance(tracking.get("enabled"), bool):
        raise ConfigError(f"{source_path}: tracking.enabled must be a bool")

    optimization = cfg["optimization"]
    if optimization.get("optimizer") not in _VALID_OPTIMIZERS:
        raise ConfigError(f"{source_path}: optimization.optimizer must be one of {sorted(_VALID_OPTIMIZERS)}")
    _require_float(optimization, "lr", source_path, min_val=0.0, strict_positive=True)
    _require_float(optimization, "weight_decay", source_path, min_val=0.0)
    betas = optimization.get("betas")
    if not (isinstance(betas, (list, tuple)) and len(betas) == 2):
        raise ConfigError(f"{source_path}: optimization.betas must be a 2-element list")
    if not all(isinstance(v, (int, float)) and 0.0 < float(v) < 1.0 for v in betas):
        raise ConfigError(f"{source_path}: optimization.betas values must be in (0,1)")
    _require_float(optimization, "eps", source_path, min_val=0.0, strict_positive=True)
    clip_grad = optimization.get("clip_grad_norm")
    if clip_grad is not None:
        _require_float(optimization, "clip_grad_norm", source_path, min_val=0.0, strict_positive=True)

    scheduler = cfg["scheduler"]
    if scheduler.get("type") not in _VALID_SCHEDULERS:
        raise ConfigError(f"{source_path}: scheduler.type must be one of {sorted(_VALID_SCHEDULERS)}")
    _require_int(scheduler, "warmup_epochs", source_path, min_val=0)
    if scheduler.get("type") == "step":
        _require_int(scheduler, "step_size", source_path, min_val=1)
        _require_float(scheduler, "gamma", source_path, min_val=0.0, strict_positive=True, max_val=1.0)
    if scheduler.get("type") == "plateau":
        _require_int(scheduler, "plateau_patience", source_path, min_val=1)
        _require_float(scheduler, "plateau_factor", source_path, min_val=0.0, strict_positive=True, max_val=1.0)

    dataloader = cfg["dataloader"]
    _require_int(dataloader, "num_workers", source_path, min_val=0)
    _require_int(dataloader, "prefetch_factor", source_path, min_val=1)
    if not isinstance(dataloader.get("pin_memory"), bool):
        raise ConfigError(f"{source_path}: dataloader.pin_memory must be a bool")
    if not isinstance(dataloader.get("persistent_workers"), bool):
        raise ConfigError(f"{source_path}: dataloader.persistent_workers must be a bool")

    detection = cfg["detection"]
    _require_int(detection, "num_classes", source_path, min_val=1)
    class_names = detection.get("class_names")
    if not isinstance(class_names, list) or len(class_names) != detection.get("num_classes"):
        raise ConfigError(f"{source_path}: detection.class_names length must match detection.num_classes")
    input_size = detection.get("input_size")
    if isinstance(input_size, int):
        if input_size <= 0:
            raise ConfigError(f"{source_path}: detection.input_size must be positive")
    elif isinstance(input_size, (list, tuple)):
        if len(input_size) != 2 or any(int(v) <= 0 for v in input_size):
            raise ConfigError(f"{source_path}: detection.input_size must be int or [W,H] > 0")
    else:
        raise ConfigError(f"{source_path}: detection.input_size must be int or [W,H]")

    joint = cfg["joint_training"]
    if joint.get("sr_loss") not in _VALID_SR_LOSSES:
        raise ConfigError(f"{source_path}: joint_training.sr_loss must be one of {sorted(_VALID_SR_LOSSES)}")
    if joint.get("detection_target") not in _VALID_DET_TARGETS:
        raise ConfigError(f"{source_path}: joint_training.detection_target must be one of {sorted(_VALID_DET_TARGETS)}")
    if joint.get("warmup_mode") not in _VALID_WARMUP_MODES:
        raise ConfigError(f"{source_path}: joint_training.warmup_mode must be one of {sorted(_VALID_WARMUP_MODES)}")
    _require_int(joint, "sr_only_warmup_epochs", source_path, min_val=0)

    sr_plateau = cfg["sr_plateau"]
    _require_int(sr_plateau, "sr_plateau_patience", source_path, min_val=1)
    _require_float(sr_plateau, "sr_plateau_delta", source_path, min_val=0.0, strict_positive=True)

    early = validation.get("early_stopping", {})
    if not isinstance(early.get("enabled"), bool):
        raise ConfigError(f"{source_path}: validation.early_stopping.enabled must be a bool")
    if early.get("metric") not in _VALID_DET_METRICS and early.get("metric") not in _VALID_SR_METRICS:
        raise ConfigError(f"{source_path}: validation.early_stopping.metric must be a configured metric name")
    _require_int(early, "patience", source_path, min_val=1)
    _require_float(early, "min_delta", source_path, min_val=0.0)

    if mode == "sr" and metrics.get("det_metrics"):
        raise ConfigError(f"{source_path}: det_metrics are not supported for SR-only training")

    if joint.get("warmup_mode") == "plateau" and "sr_plateau" not in cfg:
        raise ConfigError(f"{source_path}: sr_plateau is required when warmup_mode=plateau")


def _allowed_top_level(mode: str) -> Iterable[str]:
    common = {
        "experiment_id",
        "seed",
        "dataset",
        "split",
        "batch_size",
        "epochs",
        "amp",
        "lr",
        "output_dir",
        "log_dir",
        "validation",
        "metrics",
        "checkpoint",
        "tracking",
        "optimization",
        "scheduler",
        "dataloader",
        "lr_size",
        "crop_lr_size",
        "oversample_pos",
        "pos_fraction",
        "pos_weight",
        "neg_weight",
    }
    if mode == "joint":
        return common | {
            "w_sr",
            "w_det",
            "sr_arch",
            "sr_model",
            "sr_checkpoint",
            "yolo_model",
            "yolo_params",
            "grad_accum_steps",
            "joint_training",
            "sr_plateau",
            "detection",
        }
    if mode == "sr":
        return common | {
            "sr_model",
            "joint_training",
            "sr_plateau",
            "detection",
        }
    if mode == "eval":
        return common | {
            "sr_model",
            "yolo_model",
            "detection",
            "joint_training",
            "sr_plateau",
        }
    raise ConfigError(f"Unknown config mode: {mode}")


def _validate_metrics(metrics: Dict[str, Any], source_path: str) -> None:
    sr_metrics = metrics.get("sr_metrics", [])
    det_metrics = metrics.get("det_metrics", [])
    if not isinstance(sr_metrics, list) or not all(m in _VALID_SR_METRICS for m in sr_metrics):
        raise ConfigError(f"{source_path}: metrics.sr_metrics must be subset of {sorted(_VALID_SR_METRICS)}")
    if not isinstance(det_metrics, list) or not all(m in _VALID_DET_METRICS for m in det_metrics):
        raise ConfigError(f"{source_path}: metrics.det_metrics must be subset of {sorted(_VALID_DET_METRICS)}")


def _require_int(cfg: Dict[str, Any], key: str, source_path: str, min_val: int = None) -> None:
    val = cfg.get(key)
    if not isinstance(val, int):
        raise ConfigError(f"{source_path}: {key} must be an int")
    if min_val is not None and val < min_val:
        raise ConfigError(f"{source_path}: {key} must be >= {min_val}")


def _require_float(cfg: Dict[str, Any], key: str, source_path: str, min_val: float = None, strict_positive: bool = False, max_val: float = None) -> None:
    val = cfg.get(key)
    if not isinstance(val, (int, float)):
        raise ConfigError(f"{source_path}: {key} must be a float")
    val = float(val)
    if strict_positive and val <= 0.0:
        raise ConfigError(f"{source_path}: {key} must be > 0")
    if min_val is not None and val < min_val:
        raise ConfigError(f"{source_path}: {key} must be >= {min_val}")
    if max_val is not None and val >= max_val:
        raise ConfigError(f"{source_path}: {key} must be < {max_val}")


def save_resolved_config(cfg: Dict[str, Any], output_dir: str, run_id: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{run_id}_config.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)
    return path
