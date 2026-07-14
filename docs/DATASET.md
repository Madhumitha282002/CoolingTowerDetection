# Dataset format (Ultralytics/YOLO style)

This project expects datasets in the Ultralytics/YOLO structure:

```
data/
  images/train/  # jpg images
  images/val/
  images/test/  # optional
  labels/train/  # .txt files matching image names
  labels/val/
  labels/test/
  dataset.yaml
```

- Labels: one `.txt` per image. Each line is:
  `class x_center y_center width height` (normalized to 0–1)
- `dataset.yaml` should include fields: `train`, `val`, `test` (paths to image folders) and `names` mapping class ids to names.

Example `dataset.yaml`:
```yaml
train: data/YOLO_data/images/train
val: data/YOLO_data/images/val
test: data/YOLO_data/images/test
names:
  0: Not Cooling Tower
  1: Cooling Tower
```

To run CI smoke tests without real data, use `scripts/make_dummy_dataset.py --out data --seed 42`.
