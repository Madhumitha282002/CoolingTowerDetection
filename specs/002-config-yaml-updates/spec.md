# Feature Specification: Training Config Coverage

**Feature Branch**: `002-config-yaml-updates`  
**Created**: 2026-02-17  
**Status**: Draft  
**Input**: User description: "Add missing training configuration fields for validation, logging, optimization, scheduling, dataloader performance, detection, and joint-training controls, and record the updates in changes.md."

## User Scenarios & Testing *(mandatory)*

<!--
  IMPORTANT: User stories should be PRIORITIZED as user journeys ordered by importance.
  Each user story/journey must be INDEPENDENTLY TESTABLE - meaning if you implement just ONE of them,
  you should still have a viable MVP (Minimum Viable Product) that delivers value.
  
  Assign priorities (P1, P2, P3, etc.) to each story, where P1 is the most critical.
  Think of each story as a standalone slice of functionality that can be:
  - Developed independently
  - Tested independently
  - Deployed independently
  - Demonstrated to users independently
-->

### User Story 1 - Configure validation and logging (Priority: P1)

As a researcher, I want to set validation/evaluation frequency, metrics, output locations, and checkpoint policy in the configuration file so I can run experiments without editing code.

**Why this priority**: This is required for reliable experiment tracking and model selection.

**Independent Test**: Can be fully tested by running a training job with only config changes and confirming evaluation cadence, metrics, and output paths are honored.

**Acceptance Scenarios**:

1. **Given** a configuration with validation split and evaluation/save frequency, **When** a training run starts, **Then** evaluations and checkpoint saves occur at the configured cadence.
2. **Given** a configuration with output and log directories, **When** a training run completes, **Then** artifacts are written to those directories.

---

### User Story 2 - Control optimization and schedule (Priority: P2)

As a researcher, I want to set optimizer, regularization, gradient clipping, and learning-rate schedule details in the configuration file so I can tune training stability and convergence.

**Why this priority**: These knobs are required for stable joint training across datasets and objectives.

**Independent Test**: Can be fully tested by running a training job and verifying that the chosen optimizer and schedule settings are applied and recorded.

**Acceptance Scenarios**:

1. **Given** a configuration with optimizer, betas, epsilon, weight decay, clipping, and scheduler settings, **When** a training run starts, **Then** the run summary reflects the specified values.

---

### User Story 3 - Configure detection and joint-training controls (Priority: P3)

As a researcher, I want to set detector-related options and joint-training controls (freeze, warmup, loss type, and detection target) in the configuration file so I can run consistent SR + detection experiments.

**Why this priority**: These controls are needed to reproduce joint-training behavior and avoid manual code changes.

**Independent Test**: Can be fully tested by running a training job that uses the detector options and confirms the selected freeze/warmup and loss settings are active.

**Acceptance Scenarios**:

1. **Given** a configuration with detector and joint-training options, **When** a training run starts, **Then** the run uses those options and records them for reproducibility.

---

[Add more user stories as needed, each with an assigned priority]

### Edge Cases

- Missing optional fields should fall back to documented defaults without failing the run.
- Invalid values (negative frequencies, unknown metric names, unsupported optimizer type) should be rejected with a clear configuration error before training starts.
- Incompatible combinations (e.g., detection frozen while detection-only metrics are required) should be flagged during configuration validation.

## Requirements *(mandatory)*

<!--
  ACTION REQUIRED: The content in this section represents placeholders.
  Fill them out with the right functional requirements.
-->

### Functional Requirements

- **FR-001**: The system MUST accept configuration fields for validation split selection and evaluation/save frequency.
- **FR-002**: The system MUST allow configuration of SR metrics (PSNR, SSIM) and detection metrics (mAP@0.5, mAP@0.5:0.95).
- **FR-003**: The system MUST allow configuration of early stopping and best-checkpoint criteria, using detection metric mAP@0.5:0.95 as the default selection signal.
- **FR-004**: The system MUST allow configuration of output and log directories and checkpoint policies (save_last, save_best, save_every_n_epochs).
- **FR-005**: The system MUST allow configuration of experiment tracking (enable flag, project name, run name) and do nothing externally when disabled.
- **FR-006**: The system MUST allow configuration of optimizer type (adam or adamw), weight decay, betas, epsilon, and gradient clipping.
- **FR-007**: The system MUST allow configuration of learning-rate scheduling (cosine, step, or plateau) and warmup epochs, with cosine + warmup as the default.
- **FR-008**: The system MUST allow configuration of dataloader performance options (num_workers, pin_memory, prefetch_factor, persistent_workers), with defaults num_workers=4, pin_memory=true, prefetch_factor=2, persistent_workers=true.
- **FR-009**: The system MUST allow configuration of detector options including number of classes, class names, detector input size, and augmentation flags.
- **FR-010**: The system MUST allow configuration of optional detector model or anchor definitions when required by the chosen detector.
- **FR-011**: The system MUST allow configuration of joint-training controls: freeze_sr, freeze_det, SR-only warmup epochs or plateau-based warmup, SR loss type, and detection target (SR output, LR input, or both), with SR output as the default target.
- **FR-012**: The system MUST allow configuration of SR plateau controls (sr_plateau_patience, sr_plateau_delta) and use defaults when not provided.
- **FR-013**: The system MUST allow configuration of LR resize size (lr_size) to choose resizing behavior when supported.
- **FR-014**: The system MUST validate configuration values and fail fast with clear error messages for unknown or invalid settings.
- **FR-015**: The system MUST record the resolved configuration values in run outputs for reproducibility.

### Key Entities *(include if feature involves data)*

- **TrainingRunConfig**: Top-level configuration for a training run, including paths and global settings.
- **ValidationConfig**: Validation split, evaluation cadence, and early stopping criteria.
- **MetricsConfig**: Selected SR and detection metrics to compute and report.
- **CheckpointConfig**: Checkpoint save policy and best-model selection rules.
- **OptimizationConfig**: Optimizer, regularization, clipping, and scheduler settings.
- **DataLoaderConfig**: Data loading performance parameters.
- **DetectionConfig**: Detector-related parameters and augmentation settings.
- **JointTrainingConfig**: Freeze/warmup controls and detection target selection.

## Assumptions

- If a configuration field is omitted, current default behavior applies.
- Default SR plateau controls are sr_plateau_patience = 100 and sr_plateau_delta = 1e-4.
- Detection target defaults to SR output when not specified.
- Experiment tracking is disabled unless explicitly enabled.

## Clarifications

### Session 2026-02-17

- Q: Which metric should drive best-checkpoint and early stopping? → A: Use detection metric (mAP@0.5:0.95).
- Q: Where should detection be applied in joint training? → A: Apply detection on SR output only.
- Q: When should detection loss be enabled? → A: Enable after SR plateau (plateau-based warmup).
- Q: Which scheduler should be the default for 500 epochs? → A: Cosine scheduler with warmup epochs.
- Q: What default dataloader performance settings should be used? → A: num_workers=4, pin_memory=true, prefetch_factor=2, persistent_workers=true.

## Success Criteria *(mandatory)*

<!--
  ACTION REQUIRED: Define measurable success criteria.
  These must be technology-agnostic and measurable.
-->

### Measurable Outcomes

- **SC-001**: 100% of the listed configuration fields are accepted in YAML and appear in the resolved run configuration output.
- **SC-002**: A training run can be launched with no code edits while changing validation frequency, optimizer settings, and scheduler type via configuration.
- **SC-003**: In at least three sample runs, the configured metrics and checkpoint policy are recorded and match the configuration values.
- **SC-004**: Re-running a job with the stored resolved configuration reproduces the same configuration values for all listed settings.
