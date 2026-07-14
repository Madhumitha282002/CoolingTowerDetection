from utils.config import resolve_config, save_resolved_config


def test_save_resolved_config(tmp_path):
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
    path = save_resolved_config(resolved, str(tmp_path), "unit")
    with open(path, "r") as f:
        content = f.read()
    assert "validation" in content
    assert "metrics" in content
