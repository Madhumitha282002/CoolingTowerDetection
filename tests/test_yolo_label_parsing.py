import os
from utils.labels import load_yolo_labels


def test_load_yolo_labels(tmp_path):
    labels = tmp_path / "labels"
    labels.mkdir()
    f = labels / "img_001.txt"
    f.write_text("0 0.5 0.5 0.2 0.2\n")
    boxes, cls = load_yolo_labels(str(f), img_size=(100, 100))
    assert len(boxes) == 1
    x1, y1, x2, y2 = boxes[0]
    assert x2 > x1 and y2 > y1
    assert cls[0] == 0
