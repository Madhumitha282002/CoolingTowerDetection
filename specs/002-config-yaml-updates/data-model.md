# Data Model: Training Config Coverage

## TrainingRunConfig

**Purpose**: Root configuration for training and evaluation runs.

**Fields**:
- `experiment_id`: string, non-empty.
- `output_dir`: string path, required.
- `log_dir`: string path, required.
- `validation`: ValidationConfig.
- `metrics`: MetricsConfig.
- `checkpoint`: CheckpointConfig.
- `tracking`: TrackingConfig.
- `optimization`: OptimizationConfig.
- `scheduler`: SchedulerConfig.
- `dataloader`: DataLoaderConfig.
- `detection`: DetectionConfig.
- `joint_training`: JointTrainingConfig.
- `sr_plateau`: SRPlateauConfig.
- `lr_size`: list[int, int] optional, positive.

**Validation rules**:
- Unknown top-level keys should fail validation.
- Missing optional sections fall back to defaults.

## ValidationConfig

**Fields**:
- `val_split`: string enum, default `val`.
- `eval_every_n_epochs`: int >= 1.
- `save_every_n_epochs`: int >= 1.
- `eval_on_start`: bool default false.
- `eval_on_end`: bool default true.
- `early_stopping`: EarlyStoppingConfig optional.

## MetricsConfig

**Fields**:
- `sr_metrics`: list of enum values in {`psnr`, `ssim`}.
- `det_metrics`: list of enum values in {`map_50`, `map_50_95`}.

**Validation rules**:
- Unknown metric names are rejected with a clear error.

## CheckpointConfig

**Fields**:
- `save_last`: bool default true.
- `save_best`: bool default true.
- `save_every_n_epochs`: int >= 1.
- `best_metric`: string enum, default `map_50_95`.
- `checkpoint_dir`: string path, optional; defaults to `output_dir`.

## TrackingConfig

**Fields**:
- `enabled`: bool default false.
- `project`: string optional.
- `run_name`: string optional.

## OptimizationConfig

**Fields**:
- `optimizer`: string enum in {`adam`, `adamw`}.
- `lr`: float > 0.
- `weight_decay`: float >= 0.
- `betas`: list[float, float] each in (0, 1).
- `eps`: float > 0.
- `clip_grad_norm`: float > 0 optional.

## SchedulerConfig

**Fields**:
- `type`: string enum in {`cosine`, `step`, `plateau`}.
- `warmup_epochs`: int >= 0.
- `step_size`: int >= 1 (for `step`).
- `gamma`: float in (0, 1) (for `step`).
- `plateau_patience`: int >= 1 (for `plateau`).
- `plateau_factor`: float in (0, 1) (for `plateau`).

**Defaults**:
- `type`: `cosine`.
- `warmup_epochs`: 5 (if not specified).

## DataLoaderConfig

**Fields**:
- `num_workers`: int >= 0, default 4.
- `pin_memory`: bool default true.
- `prefetch_factor`: int >= 1, default 2.
- `persistent_workers`: bool default true.

## DetectionConfig

**Fields**:
- `num_classes`: int >= 1.
- `class_names`: list[string] length equals `num_classes`.
- `input_size`: int or list[int, int] (e.g., 640 or [640, 640]).
- `augmentations`: DetectionAugmentations.
- `model_yaml`: string optional (older YOLO variants).
- `anchors`: list optional (if required by model).

## DetectionAugmentations

**Fields**:
- `mosaic`: bool.
- `mixup`: bool.
- `hsv`: bool.
- `scale`: bool.
- `flip`: bool.

## JointTrainingConfig

**Fields**:
- `freeze_sr`: bool default false.
- `freeze_det`: bool default false.
- `sr_only_warmup_epochs`: int >= 0 optional.
- `warmup_mode`: enum {`epochs`, `plateau`} default `plateau`.
- `sr_loss`: enum {`l1`, `charbonnier`, `perceptual`, `gan`}.
- `detection_target`: enum {`sr_output`, `lr_input`, `both`} default `sr_output`.

**Validation rules**:
- If `warmup_mode` is `plateau`, `sr_plateau` is required.
- If `detection_target` is `both`, ensure detection pipeline can accept both inputs.

## SRPlateauConfig

**Fields**:
- `sr_plateau_patience`: int >= 1, default 100.
- `sr_plateau_delta`: float > 0, default 1e-4.

## EarlyStoppingConfig

**Fields**:
- `enabled`: bool default false.
- `metric`: string enum, default `map_50_95`.
- `patience`: int >= 1.
- `min_delta`: float >= 0.

## Relationships

- `TrainingRunConfig` owns all nested configs.
- `MetricsConfig` determines valid `CheckpointConfig.best_metric` and `EarlyStoppingConfig.metric` values.
- `JointTrainingConfig` and `SRPlateauConfig` govern detection warmup behavior.
