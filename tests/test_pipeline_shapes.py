import numpy as np


def degrade_mock(hr_image, scale=4):
    """Simple deterministic downsample by block averaging (no dependencies).
    hr_image: (C, H, W)
    Returns LR image (C, H/scale, W/scale)
    """
    C, H, W = hr_image.shape
    assert H % scale == 0 and W % scale == 0
    hr_reshaped = hr_image.reshape(C, H // scale, scale, W // scale, scale)
    lr = hr_reshaped.mean(axis=(2, 4))
    return lr


def sr_upsample_mock(lr_image, scale=4):
    """Deterministic upsample by repetition (for shape checking).
    lr_image: (C, h, w) -> sr_image: (C, h*scale, w*scale)
    """
    C, h, w = lr_image.shape
    return np.repeat(np.repeat(lr_image, scale, axis=1), scale, axis=2)


def test_degradation_shape_and_dtype():
    hr = np.ones((3, 128, 128), dtype=np.float32)
    lr = degrade_mock(hr, scale=4)
    assert lr.shape == (3, 32, 32)
    assert lr.dtype == hr.dtype
    assert not np.isnan(lr).any()


def test_sr_output_shape_and_no_nans():
    lr = np.ones((3, 32, 32), dtype=np.float32) * 2.0
    sr = sr_upsample_mock(lr, scale=4)
    assert sr.shape == (3, 128, 128)
    assert sr.dtype == lr.dtype
    assert not np.isinf(sr).any()
    assert not np.isnan(sr).any()


def test_batch_preserved_across_pipeline():
    batch_hr = np.ones((2, 3, 128, 128), dtype=np.float32)
    out_batch = np.stack([sr_upsample_mock(degrade_mock(x, scale=4), scale=4) for x in batch_hr])
    assert out_batch.shape == (2, 3, 128, 128)
