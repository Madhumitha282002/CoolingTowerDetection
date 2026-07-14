# Project Constitution — Joint HR→(degradation)→LR → Transformer x4 SR → YOLO_v26 Detection 🚀

**Purpose**
Define strict rules, acceptance criteria, and tests for an end-to-end pipeline that:
- Generates LR via NAIP-like (JP2-on-LR) or comparable degradation from HR (configurable)
- Performs Transformer-based x4 Super-Resolution (SR)
- Runs Ultralytics YOLO_v26 on SR outputs to detect cooling towers

**Primary objective:** maximize detection mAP on degraded inputs (LR, bicubic x4, SR x4, HR).

---

## Core Requirements (mandatory) ✅

### 1) Data & Split Policies (No data leakage)
- All datasets must provide immutable manifests: `train.csv`, `val.csv`, `test.csv` with unique scene IDs.
- Splits must be deterministic and documented with a seed; no scene overlap across splits (including augmented variants).
- Degradation parameters and RNG seed (NAIP or other selected method) must be recorded in the experiment config and artifacts.
- Test set is strictly held out for final evaluation only.

### 2) Pipeline & Coordinate Alignment (SR ↔ HR)
- SR output must be spatially aligned to HR coordinates; upscaling factor is exactly x4.
- Enforce coordinate alignment with a **bbox-consistency constraint**: transformed detection boxes on SR must match HR labels within a small tolerance (default ±1 px at HR scale).
- Include an explicit coordinate-consistency loss or validation check for bbox alignment.

### 3) Model & Training Rules
- Joint training (SR + detector) is allowed; detector only receives SR outputs.
- SR must not receive detection labels as inputs.
- Loss composition (SR reconstruction, perceptual, adversarial, detection) must be explicit and configurable.
- Record reproducibility artifacts: config, seeds, commit hash, environment, dataset manifest hash.

### 4) Mandatory Baselines
For every run, compute and report these baselines:
1. **LR baseline**: Detector on LR inputs.
2. **Bicubic x4**: Detector on bicubic upsampled LR.
3. **SR x4**: Detector on SR outputs.
4. **HR (upper bound)**: Detector on HR.

Report detection mAP (primary), AP per-class, inference time, and SR metrics (PSNR/SSIM) per baseline.

### 5) Evaluation Priority
- Primary metric: detection mAP on degraded inputs.
- Secondary metrics: PSNR/SSIM, qualitative inspection, per-size AP, confusion matrix.

---

## Reproducibility & Artifacts 📋
Every experiment run MUST produce:
- Full `config` (YAML/JSON), RNG seeds (`python`, `numpy`, `torch`), `deterministic` CuDNN setting
- Git commit hash and environment spec (`environment.yml` / `requirements.txt`)
- Dataset manifest hash (SHA256) and data version
- Training/validation logs and final checkpoint
- Link to logging artifacts (WandB/MLflow) with immutable records

---

## CI / Tests (mandatory) ✅
- Unit tests must run on every PR.
- Mandatory tests:
  - **BBox transform tests**: HR→LR→HR round-trip (±1 px tolerance), edge cases (edge boxes, tiny boxes), deterministic behavior.
  - **Pipeline shape & dtype tests**: Check HR→degradation→LR shapes and LR→SR output shape: `(C, H*4, W*4)` and dtype preservation.
  - **End-to-end smoke test**: Tiny synthetic dataset forward pass, loss computation, gradient flow check (CPU optional).
- CI must include a minimal reproducibility scenario that verifies deterministic outputs with saved config and seeds.

---

## Acceptance Criteria for Merging ✅
A PR that changes training/eval must include a completed "Constitution Checklist" and be merged only if:
- All unit tests and CI pass
- Required baselines are present and logged
- Reproducibility artifacts (config, seeds, commit hash, environment) are attached
- For joint training, include ablation showing coordinate consistency improvement

---

## Governance & Automation 🔁
- Add `tools/check_constitution.py` to validate run artifacts and configs.
- Add PR template with a **Constitution Compliance** checklist.
- Maintain `EXPERIMENTS.md` ledger with experiment id, commit hash, dataset hash, config path, seeds, and summary metrics.

---

## Minimal Implementation Checklist
- [ ] `CONSTITUTION.md` (this file)
- [ ] `configs/` example YAML with seeds and degradation params
- [ ] `datasets/` manifest files with SHA256 hashes
- [ ] `tests/test_bbox_transforms.py` and `tests/test_pipeline_shapes.py`
- [ ] `tools/check_constitution.py` validator
- [ ] CI: unit + E2E smoke tests
- [ ] Baseline evaluation script and stable evaluator that reports detection mAP per baseline

---

If you want, I can now add the PR template, example config, unit tests, and the `tools/check_constitution.py` stub. ✅
