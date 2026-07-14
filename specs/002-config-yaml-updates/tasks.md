---

description: "Task list for training config coverage"
---

# Tasks: Training Config Coverage

**Input**: Design documents from [specs/002-config-yaml-updates/](specs/002-config-yaml-updates/)
**Prerequisites**: [specs/002-config-yaml-updates/plan.md](specs/002-config-yaml-updates/plan.md), [specs/002-config-yaml-updates/spec.md](specs/002-config-yaml-updates/spec.md), [specs/002-config-yaml-updates/research.md](specs/002-config-yaml-updates/research.md), [specs/002-config-yaml-updates/data-model.md](specs/002-config-yaml-updates/data-model.md), [specs/002-config-yaml-updates/contracts/config-api.yaml](specs/002-config-yaml-updates/contracts/config-api.yaml)

**Tests**: Included (explicitly requested in the plan input)

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Inventory current configuration usage to scope missing keys.

- [ ] T001 Create config inventory notes in specs/002-config-yaml-updates/inventory.md

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Shared config loading, defaults resolution, and validation used by all stories.

- [ ] T002 Implement config loader/defaults/validation helpers in utils/config.py
- [ ] T003 Update config loading and resolved snapshot writing in train/train_joint.py
- [ ] T004 Update config loading and resolved snapshot writing in train/train_sr.py
- [ ] T005 Update config loading and validation in eval/eval_detector.py

**Checkpoint**: Foundation ready - user story implementation can now begin in parallel

---

## Phase 3: User Story 1 - Configure validation and logging (Priority: P1) 🎯 MVP

**Goal**: Add validation/eval cadence, metrics selection, checkpoint policy, tracking stubs, and output paths to YAML.

**Independent Test**: Run a training job using only config changes and confirm evaluation cadence, metric selection, and output paths are honored.

### Tests for User Story 1

- [ ] T006 [P] [US1] Add validation/metrics/checkpoint/tracking config tests in tests/test_config_validation.py
- [ ] T007 [P] [US1] Add resolved config snapshot test in tests/test_config_snapshot.py
- [ ] T008 [P] [US1] Add integration smoke test for eval/save cadence in tests/test_config_smoke.py
- [ ] T009 [P] [US1] Add early stopping validation tests in tests/test_early_stopping_config.py

### Implementation for User Story 1

- [ ] T010 [US1] Extend validation/metrics/checkpoint/tracking defaults in utils/config.py
- [ ] T011 [US1] Add early stopping defaults/validation in utils/config.py
- [ ] T012 [US1] Apply validation/metrics/checkpoint/tracking config in train/train_joint.py
- [ ] T013 [US1] Apply validation/metrics/checkpoint/tracking config in train/train_sr.py
- [ ] T014 [US1] Wire early stopping into train/train_joint.py and train/train_sr.py
- [ ] T015 [P] [US1] Update configs/joint_finetune.yaml with validation/metrics/checkpoint/tracking sections
- [ ] T016 [P] [US1] Update configs/sr_pretrain.yaml with validation/metrics/checkpoint/tracking sections
- [ ] T017 [P] [US1] Update configs/example_experiment.yaml to demonstrate full config sections

**Checkpoint**: User Story 1 can be validated independently

---

## Phase 4: User Story 2 - Control optimization and schedule (Priority: P2)

**Goal**: Configure optimizer/regularization, gradient clipping, and scheduling with defaults and validation.

**Independent Test**: Run a training job and verify optimizer/scheduler settings in resolved config and logs.

### Tests for User Story 2

- [ ] T018 [P] [US2] Add optimizer/scheduler validation tests in tests/test_optimizer_scheduler_config.py

### Implementation for User Story 2

- [ ] T019 [US2] Add optimization and scheduler defaults/validation in utils/config.py
- [ ] T020 [US2] Wire optimizer/clip/scheduler settings into train/train_joint.py
- [ ] T021 [US2] Wire optimizer/clip/scheduler settings into train/train_sr.py

**Checkpoint**: User Story 2 can be validated independently

---

## Phase 5: User Story 3 - Configure detection and joint-training controls (Priority: P3)

**Goal**: Configure dataloader performance, detection options, and joint-training controls (freeze/warmup/loss/target).

**Independent Test**: Run a training job confirming freeze/warmup behavior and detection target routing follow config.

### Tests for User Story 3

- [ ] T022 [P] [US3] Add dataloader/detection/joint-training validation tests in tests/test_dataloader_detection_config.py
- [ ] T023 [P] [US3] Add joint-training behavior test in tests/test_joint_training_behavior.py

### Implementation for User Story 3

- [ ] T024 [US3] Add dataloader/detection/joint-training defaults/validation in utils/config.py
- [ ] T025 [US3] Add detector model/anchor passthrough validation in utils/config.py
- [ ] T026 [US3] Wire detector model/anchor config into detector/yolo_wrapper.py usage
- [ ] T027 [US3] Apply dataloader/joint-training controls in train/train_joint.py
- [ ] T028 [US3] Add detection target routing support in pipeline/sr_yolo_pipeline.py
- [ ] T029 [US3] Apply lr_size behavior in datasets/paired_dataset.py

**Checkpoint**: User Story 3 can be validated independently

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Documentation and change tracking updates.

- [ ] T030 [P] Update change log entry in changes.md
- [ ] T031 [P] Refresh quickstart documentation in specs/002-config-yaml-updates/quickstart.md

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies - can start immediately
- **Foundational (Phase 2)**: Depends on Setup completion - BLOCKS all user stories
- **User Stories (Phase 3+)**: All depend on Foundational phase completion
- **Polish (Phase 6)**: Depends on desired user stories being complete

### User Story Dependencies

- **User Story 1 (P1)**: Can start after Foundational - no dependencies on other stories
- **User Story 2 (P2)**: Can start after Foundational - no dependencies on other stories
- **User Story 3 (P3)**: Can start after Foundational - no dependencies on other stories

### Parallel Opportunities

- Tasks marked [P] can run in parallel (different files, no dependencies)
- Once Foundational is complete, US1/US2/US3 can be developed in parallel

---

## Parallel Execution Examples

### User Story 1

- T006 and T007 can run in parallel (tests in different files)
- T015, T016, and T017 can run in parallel (config files)

### User Story 2

- T018 can run in parallel with other story tests

### User Story 3

- T022 and T023 can run in parallel (tests in different files)
- T027 and T028 can run in parallel (training vs pipeline)

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1: Setup
2. Complete Phase 2: Foundational
3. Complete Phase 3: User Story 1
4. Validate US1 independently

### Incremental Delivery

1. Setup + Foundational
2. User Story 1 → validate
3. User Story 2 → validate
4. User Story 3 → validate
5. Polish and documentation updates
