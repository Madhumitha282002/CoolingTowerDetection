from utils.config import resolve_config


def test_resolve_sr_config_smoke():
    cfg = {
        "experiment_id": "unit",
        "seed": 1,
        "dataset": "data",
        "split": "train",
        "batch_size": 1,
        "epochs": 1,
        "lr": 1.0e-4,
        "sr_model": {"in_ch": 3, "embed_dim": 8, "depth": 1, "num_heads": 1, "window_size": 4, "scale": 4},
    }
    resolved = resolve_config(cfg, mode="sr")
    assert resolved["validation"]["eval_every_n_epochs"] >= 1
