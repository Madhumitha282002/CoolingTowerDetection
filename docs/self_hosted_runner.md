# Self-hosted Runner Runbook 🧭

This runbook explains how to provision a self-hosted runner for heavy experiments and how to use the `Manual Experiments` workflow (`.github/workflows/experiments.yml`).

## Why use self-hosted runners
- Heavy experiments (long GPU training jobs) should NOT run on GitHub-hosted runners to avoid cost and time limits.
- Self-hosted runners let you attach hardware (GPUs, larger disks) and control dependencies and data locality.

## High-level steps
1. Prepare a machine (or cluster node) with required hardware (GPU(s), sufficient RAM/disk).
2. Install OS-level prerequisites (NVIDIA drivers / CUDA / Docker as needed).
3. Register the runner with your repository and tag it (recommended labels: `self-hosted`, `linux`, `gpu`).
4. Ensure runner has access to datasets and artifact storage (shared disk, S3, or other artifact store).
5. Install Python environment and required packages for experiments.
6. Run experiments through the `Manual Experiments` workflow from the Actions UI (workflow_dispatch) or trigger the training script directly on the runner.

## Setup details (Ubuntu example)
- Install NVIDIA drivers and CUDA (if using GPU): follow official NVIDIA instructions for your GPU and Ubuntu version.
- Install Docker (optional but recommended): `sudo apt-get install -y docker.io` and add your user to the `docker` group.
- Install GitHub runner:
  1. In your repository, go to Settings → Actions → Runners → Add runner
  2. Follow the instructions to download and configure the runner.
  3. During registration, assign useful labels like `self-hosted`, `gpu`, `linux`.
  4. Start the runner service (systemd unit is provided by the runner setup script).

## Software environment
- Install a Python environment (conda or venv). Example with conda:
  - `conda create -n experiments python=3.10 -y`
  - `conda activate experiments`
  - `pip install -r requirements.txt`
- Ensure `requirements.txt` includes heavy dependencies (torch with correct CUDA version).

## Storage & Artifacts
- Configure a central artifact store (S3, NFS, or local shared disk) to keep large checkpoints and logs.
- The workflow will upload `checkpoints/**`, `logs/**`, and `configs/**` as artifacts; ensure these folders are writable by the runner.

## Security & Best Practices
- Limit access to self-hosted runners to trusted users and teams.
- Use runner labels to restrict which workflows may run on which runners.
- Don't expose credentials directly in workflow YAML; use secrets for credentials and artifact endpoints.

## Running experiments
- From GitHub Actions → Workflows → `Manual Experiments` → Run workflow, set `config` input to the config path (e.g., `configs/example_experiment.yaml`).
- Or run training locally on the runner using your usual experiment script and then commit the run metadata (experiment id, commit hash, config, seed, checkpoint path) to `EXPERIMENTS.md`.

## Verification
- After a workflow run, verify artifacts uploaded in the workflow run page (Artifacts section).
- Ensure the `EXPERIMENTS.md` ledger is updated with experiment metadata and reported metrics.

## Troubleshooting
- If the runner does not pick up jobs, confirm labels match the workflow `runs-on` selector and the runner is online.
- For GPU issues, check `nvidia-smi` and CUDA driver compatibility.

---

If you'd like, I can add a sample `scripts/experiment_runner.sh` to standardize launches on the runner and automatic artifact uploads. Would you like that?