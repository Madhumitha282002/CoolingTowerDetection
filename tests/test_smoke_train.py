import subprocess
import sys
import os
import shutil


def test_smoke_sr_and_joint(tmp_path):
    root = tmp_path / "data"
    cmd = [sys.executable, "scripts/make_dummy_dataset.py", "--out", str(root)]
    subprocess.check_call(cmd)

    # copy generated dummy data into repository data/ so training scripts can find it
    repo_data = os.path.abspath("data")
    if os.path.exists(repo_data):
        shutil.rmtree(repo_data)
    shutil.copytree(str(root), repo_data)

    # Run SR pretrain
    cfg_sr = "configs/sr_pretrain.yaml"
    cmd_sr = [sys.executable, "train/train_sr.py", "--config", cfg_sr]
    subprocess.check_call(cmd_sr)

    # Run joint train (will use dummy detector)
    cfg_joint = "configs/joint_finetune.yaml"
    cmd_joint = [sys.executable, "train/train_joint.py", "--config", cfg_joint]
    subprocess.check_call(cmd_joint)

    # Run eval on small test split
    cmd_eval = [sys.executable, "eval/eval_detector.py", "--config", cfg_joint]
    subprocess.check_call(cmd_eval)

    # Ensure artifacts produced
    assert os.path.exists("artifacts/metrics.json")
