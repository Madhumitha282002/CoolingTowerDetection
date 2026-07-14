# Phase 0 Research: Training Config Coverage

## Decision 1: Python version support

- **Decision**: Treat the project as Python 3.x with no pinned minor version; document support as aligned with the installed PyTorch build (commonly 3.9+).
- **Rationale**: The repo does not pin a Python version; dependencies are listed without a version constraint in requirements. Aligning with PyTorch support avoids false guarantees.
- **Alternatives considered**: Pin to Python 3.11 in docs; rejected because it is not stated anywhere in the repo and might conflict with user environments.

## Decision 2: Performance goals

- **Decision**: No explicit throughput/latency targets; focus on correctness, reproducibility, and CI-friendly smoke runtimes.
- **Rationale**: Repository docs emphasize research outcomes (mAP comparisons) and CPU-only smoke tests rather than performance SLAs.
- **Alternatives considered**: Define fixed training-time targets; rejected because dataset sizes and hardware vary widely.

## Decision 3: Constraints

- **Decision**: Treat CI constraints as primary: short CPU-only smoke runs, small batch sizes, and minimal training steps.
- **Rationale**: README and tests indicate CI runs smoke training with dummy data; the config updates must not increase baseline CI load.
- **Alternatives considered**: Add GPU-specific constraints; rejected because GPU is optional in this repo.

## Decision 4: Scale/scope

- **Decision**: Scope is a single-repo research pipeline with multiple YAML configs and script entry points.
- **Rationale**: The repo structure and docs show script-driven training/eval and a small test suite.
- **Alternatives considered**: Model as a multi-service system; rejected because there are no services or APIs.

## Decision 5: Config validation best practices

- **Decision**: Centralize config loading, defaults resolution, and validation, and fail fast with clear, path-aware error messages.
- **Rationale**: Current validation is shallow and duplicated across scripts; centralized validation reduces drift and prevents runtime surprises.
- **Alternatives considered**: Keep per-script validation; rejected due to inconsistency and maintenance risk.

## Decision 6: Resolved config snapshotting

- **Decision**: Persist a resolved config snapshot (including defaults and derived values) alongside run logs and checkpoints.
- **Rationale**: Reproducibility requires knowing the actual values used, not only the raw YAML input.
- **Alternatives considered**: Store raw YAML only; rejected because it omits defaults and derived values.

## Decision 7: Experiment metadata

- **Decision**: Record run metadata (git hash, dataset hash, environment summary) alongside config snapshots.
- **Rationale**: The repo already tracks git state and dataset hash; making this consistent improves traceability.
- **Alternatives considered**: Skip metadata logging; rejected because it weakens experiment reproducibility.
