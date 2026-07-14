import io
import numpy as np
import pytest
from PIL import Image
from degradation.naip_degradation import degrade_naip_like


def _image_gradient(w=128, h=128):
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            val = (x + y) % 256
            arr[y, x] = (val, val // 2, val // 3)
    return Image.fromarray(arr)


def img_to_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_naip_determinism_and_meta():
    img = _image_gradient(1204, 1024)
    lr1, meta1 = degrade_naip_like(img, seed=123, params={"return_meta": True, "target_lr_size": (256, 256)})
    lr2, meta2 = degrade_naip_like(img, seed=123, params={"return_meta": True, "target_lr_size": (256, 256)})
    assert img_to_bytes(lr1) == img_to_bytes(lr2), "Same seed should produce identical LR"
    assert meta1.get("seed") == 123
    assert "jp2_backend" in meta1
    assert meta1.get("final_lr_size") == (256, 256)


def test_naip_force_proxy_backend():
    img = _image_gradient(64, 64)
    lr, meta = degrade_naip_like(img, scale=4, seed=5, params={"return_meta": True, "jp2_force_proxy": True})
    assert meta.get("jp2_backend") == "proxy"
    assert lr.size == (16, 16)
