# Implementation Plan — Joint SR x4 (Transformer) -> YOLO_v26 Detector

## Overview 🎯
Goal: build an end-to-end joint training pipeline: HR -> (degradation: NAIP-like JP2-on-LR by default) -> LR -> Transformer SR x4 -> Ultralytics YOLO_v26 detector. Primary objective is maximizing detection mAP on degraded inputs while ensuring reproducibility and preventing data leakage.

---

## High-level milestones
1. Finalize dependency & environment strategy and setup scripts (this document). ✅
2. Implement deterministic NAIP-like degradation (degradation/). ✅
3. Implement PairedDataset loader (datasets/). ✅
4. Implement SR model (sr_model/) and ensure exact x4 upsampling. ✅
5. Implement detector wrapper (detector/) integrating Ultralytics when available and falling back to DummyDetector for CI. ✅
6. Implement SRYOLO pipeline (pipeline/) that computes joint loss with no detach. ✅
7. Training scripts (train/train_sr.py and train/train_joint.py) with configs, AMP support, checkpointing, and logging. ✅
8. Evaluation (eval/eval_detector.py) across LR/bicubic/SR/HR and save metrics to artifacts/metrics.json. ✅
9. Tests + CI integration (pytest smoke tests using generated dummy dataset). ✅

---

## Dependencies & Environment (Pinned strategy & usage) 🧩
Pin strategy: **pin major.minor** (e.g., `package>=X.Y,<X.Y+1`) to allow patch updates. For critical binary packages (Torch GPU wheels), use exact builds matching CUDA (e.g., `torch==2.1.0+cu118`) or follow the PyTorch index URL instructions.

### Files to include
- `requirements.txt` — runtime dependencies (CPU-friendly, Ultralytics optional)
- `requirements-dev.txt` — linters & test tools
- `requirements-gpu.txt` — GPU-specific pinned builds (PyTorch+CUDA wheels)
- `scripts/setup_env.sh` — reproducible local setup
- Optionally a `Makefile` with `make env`, `make test`, `make lint`

### Mapping dependencies → modules
- degradation/ : `numpy`, `opencv-python` (image IO + augment), `Pillow` for convenience. (scikit-image only if a specific filter is required)
- sr_model/ : `torch` (>=2.1,<2.2), `timm` (for improved blocks, optional), `einops` (tensor rearrange), `safetensors` (recommended for safedeck checkpoints)
- detector/ : `ultralytics` (>=8.0,<9.0 pinned to a known working version), fallback DummyDetector for CI
- train/ : `torch` (AMP), `tensorboard` (logging), `tqdm` (progress)
- tests/ : `pytest`, `pytest-cov`
- data/ and scripts/ : `pyyaml`, `Pillow`, `numpy`, `opencv-python`
- visualization : `matplotlib`

### System-level packages (for Linux runners)
- `git`, `curl`, `build-essential`, `python3-dev`, `libgl1`, `libglib2.0-0` (for OpenCV), `ssh`
- **GPU runners must have** NVIDIA drivers + CUDA toolkit matching the PyTorch wheel (e.g., CUDA 11.8 for `+cu118` builds). Label the runner `[self-hosted, gpu]`.

---

## Exact pip install commands (examples)

### CPU (CI / local quick setup)
1. Create and activate venv: `python -m venv .venv && source .venv/bin/activate`
2. Install CPU PyTorch (example):
   - `python -m pip install --upgrade pip`
   - `python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision --upgrade`
3. Install repo deps: `pip install -r requirements.txt`
4. Install dev deps: `pip install -r requirements-dev.txt`

### GPU (self-hosted runner)
1. Ensure OS has compatible NVIDIA driver + CUDA toolkit installed.
2. Example install for CUDA 11.8:
   - `python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.1.0+cu118 torchvision==0.16.0+cu118`
   - `pip install -r requirements.txt`
   - `pip install -r requirements-gpu.txt` (if additional GPU-only packages are listed)

Notes: Always match the `+cuXXX` wheel to your installed CUDA toolkit.

---

## CI constraints & configuration 🧪
- **CI runs CPU-only** on GitHub Actions. Use CPU PyTorch wheel and speed-optimized test settings:
  - Install `torch` via the CPU index url
  - Generate a small dummy dataset with `scripts/make_dummy_dataset.py` and run smoke tests (quick epoch counts, small batches)
  - Run `pytest -q` and upload artifacts (configs, logs, artifacts/metrics.json) if present
- Avoid running heavy training in CI. Use the `Manual Experiments` workflow targeted to self-hosted GPU runners for full-scale experiments.

---

## Self-hosted runner guidance
- Runner labels: `self-hosted`, `gpu`, `linux` (add `cuda-11.8` if desired)
- Install system deps, NVIDIA driver, CUDA toolkit, and match pip wheel to CUDA version
- Use `scripts/experiment_runner.sh` to standardize experiment launches and artifact collection

---

## Testing & Validation
- Unit tests: `tests/` covering label parsing, bbox geometry, SR output size, pipeline shape checks
- Smoke end-to-end tests: generate dummy dataset, pretrain SR for 1 epoch, run joint train for 1 epoch, eval to produce `artifacts/metrics.json`
- Use `pytest` in CI and ensure deterministic seeds are used for reproducibility

---

## Versioning policy & upgrade strategy
- Pin major.minor for core packages (e.g., `torch>=2.1,<2.2`), allow patch updates
- For PyTorch GPU wheels, pin exact wheel and CUDA tag in `requirements-gpu.txt` and document the CUDA requirement
- Add a `dependabot` or scheduled job to test minor upgrades in a staging branch and update `requirements.txt` after verification

---

## Deliverables
- `docs/IMPLEMENTATION_PLAN.md` (this file)
- `requirements.txt`, `requirements-dev.txt`, `requirements-gpu.txt`
- `scripts/setup_env.sh` (bootstrap environment)
- CI workflow uses CPU torch and runs tests against dummy dataset
- Self-hosted runner runbook and `scripts/experiment_runner.sh` for experiments

---

If you want, I can now:
1) add `requirements-dev.txt` and `requirements-gpu.txt` (done), and commit them (done), and
2) add a `Makefile` with `make env`, `make test`, `make lint` tasks — should I add the `Makefile` now?
