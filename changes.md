# Changes Log

## 2026-03-02
- Restructured `degrade_naip_like` in degradation/naip_degradation_new.py to follow a physically-motivated degradation sequence.
- Added atmospheric haze/scatter step (additive path-radiance model: `image = image * (1 - haze_strength) + airlight * haze_strength`; haze_strength from [0.02, 0.15], airlight from [240, 255]; applied with 80% probability before optical blur).
- Added per-channel radiometric perturbation step (simulates color casts and sensor gain variation across flights: `channel = channel * gain + bias`; gain from [0.95, 1.05], bias from [–3.0, 3.0]; applied with 80% probability after blur and before noise).
- Changed sensor noise defaults: both Poisson and Gaussian noise are now enabled by default (`noise_types: ["poisson", "gaussian"]`); increased Gaussian std range from (0.0, 5.0) to (1.0, 8.0) to better model real aerial sensor read noise.
- Randomised downsampling resampler: randomly selects between BOX and LANCZOS (previously BOX only) to simulate different resampling pipelines.
- Improved JP2 compression fallback: when Pillow's JPEG2000 encoder is unavailable, now falls back to JPEG compression (quality 40–85) instead of the blur+unsharp proxy, as JPEG artefacts are more analogous to real compression artefacts. The old blur-based proxy is retained as a last resort if `jp2_fallback_jpeg` is set to False. Added `_jpeg_compress` helper and new params `jp2_fallback_jpeg`, `jpeg_quality_range`.
- Removed BSRGAN-inherited random resize step (factors 0.5/1.0/1.5) from the degradation pipeline. This step was designed for natural images with unknown degradation histories and introduced unrealistic artifacts for NAIP aerial imagery (e.g., shrinking before blurring has no physical counterpart in the aerial imaging chain). Removed `resize_probs`, `resize_factors`, and `resize_interps` params.

## 2026-02-09
- Added DDP multi-GPU support in train/train_joint.py (torchrun + DistributedDataParallel, DistributedSampler, rank-0 logging/checkpoints).

## 2026-02-10
- Added SR checkpoint loading in train/train_joint.py with flexible key detection (params/model_state/state_dict/sr_state).
- Added sr_checkpoint path to configs/joint_finetune.yaml.

## 2026-02-12
- Added AMP support and gradient accumulation in train/train_joint.py; fixed learning-rate variable shadowing in the training loop.
- Adjusted detector forward to run in fp32 under AMP to avoid dtype mismatch (pipeline/sr_yolo_pipeline.py).
- Updated joint finetune config defaults for checkpoint compatibility and memory stability (configs/joint_finetune.yaml).
- Ensured detector model is moved to the training device in train/train_joint.py.
- Added SwinIR implementation and switched joint finetune to use SwinIR-M config parameters (sr_model/swinir.py, train/train_joint.py, configs/joint_finetune.yaml).
- Added checkpoint shape validation before loading SR weights (train/train_joint.py).

## 2026-02-17
- Added structured config loading with defaults, validation, and resolved snapshots (utils/config.py).
- Added SR and detection metric utilities with approximate mAP support (utils/metrics.py).
- Expanded training configs with validation, metrics, checkpointing, tracking, optimizer, scheduler, dataloader, detection, and joint-training sections (configs/*.yaml).
- Updated joint and SR training to honor new config sections, evaluation cadence, checkpoint policies, and early stopping (train/train_joint.py, train/train_sr.py).
- Updated detector evaluation to use resolved config and structured metrics output (eval/eval_detector.py).
- Added config validation and joint-training behavior tests (tests/test_*_config.py, tests/test_joint_training_behavior.py).

## 2026-02-18
- Set joint finetune detection config to use local yolo26m.pt weights (configs/joint_finetune.yaml).
- Added explicit YOLO weight existence check and a hard failure when Ultralytics fails to load, avoiding DummyDetector fallback in joint training (train/train_joint.py).
- Added a CPU-friendly dummy dataset config for quick local runs (configs/joint_finetune_dummy_cpu.yaml).
- Updated Ultralytics wrapper to avoid DummyDetector fallback when loss computation fails, using zero loss with YOLO inference instead (detector/yolo_wrapper.py).
- Pinned ultralytics to 8.3.0 in requirements files (requirements.txt, requirements-gpu.txt).
- Allowlisted Ultralytics DetectionModel for torch safe loading to support YOLO weight deserialization (detector/yolo_wrapper.py).
- Wrapped YOLO weight loading in torch safe_globals to satisfy PyTorch weights-only loading restrictions (detector/yolo_wrapper.py).
- Added YOLO load error propagation for clearer failures when weights cannot be deserialized (detector/yolo_wrapper.py, train/train_joint.py).
- Disabled PyTorch weights-only loading for trusted YOLO checkpoints to allow full deserialization (detector/yolo_wrapper.py).
- Temporarily override torch.load to set weights_only=False while loading YOLO weights (detector/yolo_wrapper.py).
- Reworked Ultralytics loss computation to use the v8+ loss(batch) API with a constructed batch dict (detector/yolo_wrapper.py).
- Added default Ultralytics loss hyperparameters when model args are missing (detector/yolo_wrapper.py).

## 2026-02-08
- Added tqdm progress bar with live loss stats during training (train/train_joint.py).
- Allowed YOLO dataset image extensions .jpg, .jpeg, and .png (datasets/paired_dataset.py).
- Added JPEG2000 encode fallback via temporary file when in-memory buffer fails (degradation/naip_degradation.py).
- Added tqdm dependency (requirements.txt).
- Fixed YAML indentation in configs/joint_finetune.yaml (tabs to spaces).

## 2026-02-05
- Added positional encoding, class token, and layer normalization to SR transformer (sr_model/transformer_sr.py).
- Refined transformer SR model and joint training pipeline (sr_model/transformer_sr.py, pipeline/sr_yolo_pipeline.py, train/train_joint.py, train/train_sr.py).
- Added oversampling of positive images for training (configs/*.yaml, datasets/paired_dataset.py, train/*.py).

## 2026-02-03
- Switched to NAIP degradation (JP2-on-LR), removed BSRGAN, and updated tests/docs/CI (degradation/naip_degradation.py, tests, docs, workflows).
- Added baseline project structure, configs, datasets, training/eval scripts, and dummy data assets (multiple directories).
- Updated dataset resolution to 1024x1024 and adjusted configs/labels/tests (configs, data, datasets, tests, scripts, experiments).

## 2026-02-26
- Added get_pos_indices_for_class(target_class) method to PairedDataset to select positive samples where YOLO label file contains a specific class (e.g., class 1).
- Updated train_joint_customsampler.py to use this method for pos_indices in DistributedOversampleSampler, enabling class-specific positive oversampling.

### Multi-GPU usage
Use torchrun so rank and world size are set:

  torchrun --nproc_per_node=2 train/train_joint.py --config configs/joint_finetune.yaml

Set nproc_per_node to the number of GPUs you want to use on the node.
