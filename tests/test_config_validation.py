from utils.config import ConfigError, resolve_config


def test_resolve_joint_defaults():
    cfg = {
        "experiment_id": "unit",
        "seed": 1,
        "dataset": "data",
        "split": "train",
        "batch_size": 1,
        "epochs": 1,
        "lr": 1.0e-4,
        "w_sr": 1.0,
        "w_det": 0.1,
        "sr_arch": "simple_transformer",
        "sr_model": {"in_ch": 3, "embed_dim": 8, "depth": 1, "num_heads": 1, "window_size": 4, "scale": 4},
        "yolo_model": None,
    }
    resolved = resolve_config(cfg, mode="joint")
    assert resolved["validation"]["val_split"] == "val"
    assert resolved["metrics"]["det_metrics"] == ["map_50", "map_50_95"]
    assert resolved["checkpoint"]["best_metric"] == "map_50_95"


def test_invalid_metric_name():
    cfg = {
        "experiment_id": "unit",
        "seed": 1,
        "dataset": "data",
        "split": "train",
        "batch_size": 1,
        "epochs": 1,
        "lr": 1.0e-4,
        "w_sr": 1.0,
        "w_det": 0.1,
        "sr_arch": "simple_transformer",
        "sr_model": {"in_ch": 3, "embed_dim": 8, "depth": 1, "num_heads": 1, "window_size": 4, "scale": 4},
        "yolo_model": None,
        "metrics": {"sr_metrics": ["psnr"], "det_metrics": ["map_10"]},
    }
    try:
        resolve_config(cfg, mode="joint")
    except ConfigError as exc:
        assert "det_metrics" in str(exc)
    else:
        raise AssertionError("Expected ConfigError for invalid metric")
