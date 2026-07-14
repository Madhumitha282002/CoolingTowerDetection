# Config Inventory

## Current training configs

- [configs/joint_finetune.yaml](configs/joint_finetune.yaml)
  - Top-level keys: experiment_id, seed, dataset, split, batch_size, lr, epochs, amp, w_sr, w_det, yolo_model, sr_checkpoint, sr_arch, sr_model, yolo_params, oversample_pos, pos_fraction, pos_weight, neg_weight, crop_lr_size, grad_accum_steps
- [configs/sr_pretrain.yaml](configs/sr_pretrain.yaml)
  - Top-level keys: experiment_id, seed, dataset, split, batch_size, lr, epochs, amp, sr_model, oversample_pos, pos_fraction, pos_weight, neg_weight, crop_lr_size

## Evaluation config usage

- [eval/eval_detector.py](eval/eval_detector.py) reads: dataset, split, seed, yolo_model (and SR model defaults)

## Example experiment config

- [configs/example_experiment.yaml](configs/example_experiment.yaml)
  - Top-level keys: experiment_id, seed, dataset_hash, dataset, degradation, loss_weights, baselines, logging, environment
