from utils.config import ConfigError, resolve_config


def test_invalid_dataloader_workers():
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
        "dataloader": {"num_workers": -1},
    }
    try:
        resolve_config(cfg, mode="joint")
    except ConfigError as exc:
        assert "num_workers" in str(exc)
    else:
        raise AssertionError("Expected ConfigError for invalid num_workers")


def test_class_names_length_mismatch():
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
        "detection": {"num_classes": 2, "class_names": ["a"], "input_size": 640},
    }
    try:
        resolve_config(cfg, mode="joint")
    except ConfigError as exc:
        assert "class_names" in str(exc)
    else:
        raise AssertionError("Expected ConfigError for class_names length mismatch")
