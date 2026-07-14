import sys
import shutil
from pathlib import Path
import subprocess
from datasets.paired_dataset import PairedDataset


def list_images(root, split):
    p = Path(root) / "images" / split
    return set([x.name for x in p.glob("*.jpg")])


def test_splits_no_overlap_and_dataset_loader(tmp_path):
    # Generate a tiny dummy dataset into a temporary folder
    root = tmp_path / "data"
    subprocess.check_call([sys.executable, "scripts/make_dummy_dataset.py", "--out", str(root), "--seed", "42"])

    train_imgs = list_images(root, "train")
    val_imgs = list_images(root, "val")
    test_imgs = list_images(root, "test")

    # No overlap between splits
    assert train_imgs.isdisjoint(val_imgs)
    assert train_imgs.isdisjoint(test_imgs)
    assert val_imgs.isdisjoint(test_imgs)

    # Instantiate PairedDataset for each split and check lengths
    ds_train = PairedDataset(root=str(root), split="train", seed=42)
    ds_val = PairedDataset(root=str(root), split="val", seed=42)
    assert len(ds_train) == len(train_imgs)
    assert len(ds_val) == len(val_imgs)

    # Check one sample shapes and target structure
    lr, hr, targets = ds_train[0]
    # lr: C,h,w ; hr: C,H,W with H = 4*h
    assert lr.dim() == 3 and hr.dim() == 3
    _, h, w = lr.shape
    _, H, W = hr.shape
    assert H == h * 4 and W == w * 4

    assert isinstance(targets, dict)
    assert 'boxes' in targets and 'labels' in targets

    # Cleanup not necessary; tmp_path will be removed by pytest
