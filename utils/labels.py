"""Utilities for parsing YOLO label files and converting to pixel coordinates."""
import os


def load_yolo_labels(label_path, img_size):
    """Load YOLO-format label file and return boxes in xyxy pixel coords and labels list.
    Each line: cls x_center y_center w h (normalized 0..1)
    Returns: boxes: list of [x1,y1,x2,y2] in pixel coords (HR), labels: list of ints
    """
    W, H = img_size
    boxes = []
    labels = []
    if not os.path.exists(label_path):
        return boxes, labels
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls, cx, cy, w, h = parts
            cls = int(cls)
            cx, cy, w, h = map(float, (cx, cy, w, h))
            x1 = (cx - w / 2.0) * W
            y1 = (cy - h / 2.0) * H
            x2 = (cx + w / 2.0) * W
            y2 = (cy + h / 2.0) * H
            boxes.append([x1, y1, x2, y2])
            labels.append(cls)
    return boxes, labels


def xyxy_to_xywh_normalized(box, img_size):
    x1, y1, x2, y2 = box
    W, H = img_size
    cx = (x1 + x2) / 2.0 / W
    cy = (y1 + y2) / 2.0 / H
    w = (x2 - x1) / W
    h = (y2 - y1) / H
    return cx, cy, w, h
