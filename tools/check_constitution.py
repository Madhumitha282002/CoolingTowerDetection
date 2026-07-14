#!/usr/bin/env python3
"""Simple validator for experiment config files against the project constitution.
Usage: tools/check_constitution.py --config configs/example_experiment.yaml
Exits non-zero if required fields are missing.
"""
import argparse
import sys
import yaml

REQUIRED_FIELDS = ["experiment_id", "seed", "dataset_hash", "loss_weights", "baselines", "degradation"]
REQUIRED_BASELINES = {"lr", "bicubic_x4", "sr_x4", "hr"}


def validate_config(cfg):
    missing = [k for k in REQUIRED_FIELDS if k not in cfg]
    if missing:
        print("Missing required config fields:", missing)
        return False

    baselines = set(cfg.get("baselines", []))
    if not REQUIRED_BASELINES.issubset(baselines):
        print("Baselines missing required entries. Found:", baselines)
        return False

    print("Config validation passed.")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to experiment config YAML")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    ok = validate_config(cfg)
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
