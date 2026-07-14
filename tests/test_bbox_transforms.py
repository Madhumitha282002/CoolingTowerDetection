import numpy as np
import pytest

# Local helper transforms used for tests. Replace with project implementations when available.

def hr_to_lr_bbox(bbox, scale=4):
    x, y, w, h = bbox
    return (x / scale, y / scale, w / scale, h / scale)


def lr_to_hr_bbox(bbox, scale=4):
    x, y, w, h = bbox
    return (x * scale, y * scale, w * scale, h * scale)


def iou(boxA, boxB):
    # boxes in x,y,w,h format
    ax1, ay1, aw, ah = boxA
    bx1, by1, bw, bh = boxB
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    areaA = aw * ah
    areaB = bw * bh
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


def test_bbox_round_trip_recoverable():
    hr_bbox = (64.0, 48.0, 32.0, 40.0)  # x, y, w, h at HR scale
    lr_bbox = hr_to_lr_bbox(hr_bbox, scale=4)
    hr_recovered = lr_to_hr_bbox(lr_bbox, scale=4)

    # Coordinate closeness (pixel tolerance at HR scale)
    x_err = abs(hr_bbox[0] - hr_recovered[0])
    y_err = abs(hr_bbox[1] - hr_recovered[1])

    assert x_err <= 1.0, f"x error too large: {x_err}"
    assert y_err <= 1.0, f"y error too large: {y_err}"

    # IoU should be high for typical boxes
    assert iou(hr_bbox, hr_recovered) >= 0.95


@pytest.mark.parametrize("bbox", [
    (0.0, 0.0, 8.0, 8.0),  # corner
    (124.0, 124.0, 4.0, 4.0),  # small near edge
    (0.5, 0.5, 1.0, 1.0),  # subpixel small box
])
def test_bbox_edge_cases(bbox):
    lr = hr_to_lr_bbox(bbox, scale=4)
    hr_back = lr_to_hr_bbox(lr, scale=4)

    assert abs(bbox[0] - hr_back[0]) <= 1.0
    assert abs(bbox[1] - hr_back[1]) <= 1.0
    assert iou(bbox, hr_back) >= 0.90


def test_deterministic_with_fixed_seed():
    # pure math round trip is deterministic; this is a placeholder to ensure
    # any future RNG-based transforms should accept a seed for reproducibility.
    hr_bbox = (32.0, 16.0, 20.0, 10.0)
    lr_bbox1 = hr_to_lr_bbox(hr_bbox, scale=4)
    lr_bbox2 = hr_to_lr_bbox(hr_bbox, scale=4)
    assert lr_bbox1 == lr_bbox2
