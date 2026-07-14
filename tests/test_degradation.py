import numpy as np
from PIL import Image
from degradation.naip_degradation import degrade_naip_like


def test_degrade_deterministic_and_scale():
    img = Image.new("RGB", (1204, 1024), (128, 128, 128))
    out1 = degrade_naip_like(img, seed=123, params={"target_lr_size": (256, 256)})
    out2 = degrade_naip_like(img, seed=123, params={"target_lr_size": (256, 256)})

    np1 = np.array(out1) if not isinstance(out1, tuple) else np.array(out1[0])
    np2 = np.array(out2) if not isinstance(out2, tuple) else np.array(out2[0])

    # Deterministic: same seed must produce identical arrays
    assert np.array_equal(np1, np2)

    # Shape and dtype checks
    assert np1.shape == (256, 256, 3)
    assert np1.dtype == np.uint8

    # Different seed should usually produce a different output (sanity check)
    out3 = degrade_naip_like(img, seed=124, params={"target_lr_size": (256, 256)})
    np3 = np.array(out3) if not isinstance(out3, tuple) else np.array(out3[0])
    assert not np.array_equal(np1, np3)
