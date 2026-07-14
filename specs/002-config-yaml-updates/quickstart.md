# Quickstart: Training Config Coverage

## Goal

Update training configs to include validation, metrics, checkpoints, optimization, scheduling, dataloader performance, detection, and joint-training controls.

## Update a config

Edit a config such as [configs/joint_finetune.yaml](configs/joint_finetune.yaml) and add the new sections.

Example (abbreviated):

```yaml
output_dir: logs
log_dir: logs

validation:
  val_split: val
  eval_every_n_epochs: 5
  save_every_n_epochs: 10
  eval_on_start: false
  eval_on_end: true
  early_stopping:
    enabled: false
    metric: map_50_95
    patience: 10
    min_delta: 0.0

metrics:
  sr_metrics: [psnr, ssim]
  det_metrics: [map_50, map_50_95]

checkpoint:
  save_last: true
  save_best: true
  save_every_n_epochs: 5
  best_metric: map_50_95
  checkpoint_dir: logs

tracking:
  enabled: false
  project: cooling-towers
  run_name: joint-finetune-001

optimization:
  optimizer: adamw
  lr: 1.0e-4
  weight_decay: 1.0e-4
  betas: [0.9, 0.999]
  eps: 1.0e-8
  clip_grad_norm: 1.0

scheduler:
  type: cosine
  warmup_epochs: 5

dataloader:
  num_workers: 4
  pin_memory: true
  prefetch_factor: 2
  persistent_workers: true

detection:
  num_classes: 1
  class_names: [tower]
  input_size: 640
  augmentations:
    mosaic: true
    mixup: false
    hsv: true
    scale: true
    flip: true

joint_training:
  freeze_sr: false
  freeze_det: false
  warmup_mode: plateau
  sr_only_warmup_epochs: 0
  sr_loss: l1
  detection_target: sr_output

sr_plateau:
  sr_plateau_patience: 100
  sr_plateau_delta: 1.0e-4

lr_size: [256, 256]
```

## Run training

- SR pretrain: `python train/train_sr.py --config configs/sr_pretrain.yaml`
- Joint finetune: `python train/train_joint.py --config configs/joint_finetune.yaml`

## Verify outputs

- Resolved config snapshot written to the run directory.
- Checkpoints saved based on `save_every_n_epochs` and `save_best`.
- Metrics computed match `metrics` configuration.
