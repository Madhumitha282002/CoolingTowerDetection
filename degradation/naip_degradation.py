"""NAIP-like deterministic degradation pipeline (JP2 on LR)

This module provides `degrade_naip_like` which simulates NAIP delivery:
  - random resize
  - anisotropic/isotropic blur
  - Poisson/Gaussian noise
  - downscale to LR
  - final JPEG2000 encode->decode (Pillow if available, otherwise proxy)

All randomness is seeded by provided `seed` for determinism.
"""
from PIL import Image, ImageFilter
import numpy as np
import io
import random
import math
import tempfile
import os
from typing import Optional, Tuple


# Reuse anisotropic kernel and small FFT fallback from bsrgan module style
def _anisotropic_gaussian_kernel(sigma_x, sigma_y, theta=0.0):
    sig_max = max(sigma_x, sigma_y)
    k = max(3, int(2 * math.ceil(3 * sig_max) + 1))
    if k % 2 == 0:
        k += 1
    ax = np.arange(-(k // 2), (k // 2) + 1)
    xx, yy = np.meshgrid(ax, ax)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    xr = cos_t * xx + sin_t * yy
    yr = -sin_t * xx + cos_t * yy
    kernel = np.exp(-0.5 * ((xr ** 2) / (sigma_x ** 2 + 1e-8) + (yr ** 2) / (sigma_y ** 2 + 1e-8)))
    kernel = kernel / kernel.sum()
    return kernel


def _apply_kernel_pil(img: Image.Image, kernel: np.ndarray) -> Image.Image:
    k_h, k_w = kernel.shape
    kernel = kernel.astype(np.float32)
    s = float(kernel.sum())
    if s == 0:
        return img
    kernel = kernel / s

    if k_h <= 5 and k_w <= 5:
        flat = kernel.flatten().astype(np.float32)
        pil_kernel = ImageFilter.Kernel((k_w, k_h), flat.tolist(), scale=float(flat.sum()))
        return img.filter(pil_kernel)

    arr = np.array(img).astype(np.float32)
    H, W = arr.shape[:2]
    pad_kernel = np.zeros((H, W), dtype=np.float32)
    pad_kernel[:k_h, :k_w] = kernel
    # Roll so the kernel centre (k_h//2, k_w//2) lands at index (0, 0)
    pad_kernel = np.roll(pad_kernel, -(k_h // 2), axis=0)
    pad_kernel = np.roll(pad_kernel, -(k_w // 2), axis=1)
    fft_k = np.fft.fft2(pad_kernel)

    out = np.empty_like(arr)
    for c in range(arr.shape[2]):
        fft_img = np.fft.fft2(arr[:, :, c])
        conv = np.fft.ifft2(fft_img * fft_k).real
        out[:, :, c] = conv

    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


# JPEG2000 helpers

def _jp2_compress_pillow(img: Image.Image, rate: float) -> Image.Image:
    save_kwargs = {"format": "JPEG2000", "quality_mode": "rates", "quality_layers": [float(rate)]}
    try:
        buf = io.BytesIO()
        img.save(buf, **save_kwargs)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    except Exception:
        tmp = tempfile.NamedTemporaryFile(suffix=".jp2", delete=False)
        try:
            tmp.close()
            img.save(tmp.name, **save_kwargs)
            out = Image.open(tmp.name)
            out.load()
            return out.convert("RGB")
        finally:
            try:
                os.remove(tmp.name)
            except Exception:
                pass


def _jp2_proxy(img: Image.Image, strength: float) -> Image.Image:
    strength = float(np.clip(strength, 0.0, 1.0))
    blur_r = 0.6 + 1.2 * strength
    low = img.filter(ImageFilter.GaussianBlur(radius=blur_r))

    low_np = np.array(low).astype(np.float32)
    blur2 = np.array(low.filter(ImageFilter.GaussianBlur(radius=1.0))).astype(np.float32)
    k = 0.35 * strength
    out = low_np + k * (low_np - blur2)

    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def _jp2_encode_decode(img: Image.Image, rnd: random.Random, params: dict, return_meta: bool, meta: dict) -> Image.Image:
    jp2_rate_range: Tuple[float, float] = params.get("jp2_rate_range", (0.25, 1.5))
    jp2_force_proxy = bool(params.get("jp2_force_proxy", False))
    jp2_proxy_strength_range: Tuple[float, float] = params.get("jp2_proxy_strength_range", (0.2, 0.7))

    rate = float(rnd.uniform(jp2_rate_range[0], jp2_rate_range[1]))

    if not jp2_force_proxy:
        try:
            out = _jp2_compress_pillow(img, rate=rate)
            if return_meta:
                meta.update({"jp2_backend": "pillow_jpeg2000", "jp2_rate": rate})
            return out
        except Exception as e:
            if return_meta:
                meta.update({"jp2_backend": "proxy_fallback", "jp2_rate": rate, "jp2_error": str(e)})

    strength = float(rnd.uniform(jp2_proxy_strength_range[0], jp2_proxy_strength_range[1]))
    out = _jp2_proxy(img, strength=strength)
    if return_meta:
        meta.update({"jp2_backend": "proxy", "jp2_proxy_strength": strength, "jp2_rate": rate})
    return out


def degrade_naip_like(hr_pil_image: Image.Image, scale: int = 4, seed: int = 0, params: Optional[dict] = None):
    if params is None:
        params = {}

    rnd = random.Random(seed)
    rng = np.random.default_rng(seed)

    img = hr_pil_image.convert("RGB")
    W, H = img.size

    # Support explicit target LR size via params for non-integer scales
    target_lr_size = None
    if params is not None and "target_lr_size" in params:
        t = params.get("target_lr_size")
        if isinstance(t, (list, tuple)) and len(t) == 2:
            target_lr_size = (int(t[0]), int(t[1]))
        else:
            raise ValueError("params['target_lr_size'] must be a (W,H) tuple")

    if target_lr_size is None:
        # fall back to integer scale behavior and validate divisibility
        assert W % scale == 0 and H % scale == 0, f"HR size must be divisible by scale={scale} or provide params['target_lr_size']"
        target_lr_size = (W // scale, H // scale)

    resize_probs = params.get("resize_probs", (0.2, 0.6, 0.2))
    resize_factors = params.get("resize_factors", (0.5, 1.0, 1.5))
    resize_interps = params.get(
        "resize_interps",
        [Image.Resampling.BICUBIC, Image.Resampling.BILINEAR, Image.Resampling.LANCZOS]
    )

    if len(resize_probs) != len(resize_factors):
        raise ValueError("`resize_probs` must have same length as `resize_factors`")
    sum_probs = float(sum(resize_probs))
    if not (0.999 <= sum_probs <= 1.001):
        resize_probs = tuple(float(p) / sum_probs for p in resize_probs)

    blur_prob = float(params.get("blur_prob", 0.9))
    aniso_prob = float(params.get("aniso_prob", 0.5))
    sigma_range = params.get("sigma_range", (0.1, 2.0))

    noise_types = params.get("noise_types", ["gaussian"])  # ["gaussian"], ["poisson"], or both
    gaussian_std_range = params.get("gaussian_std_range", (0.0, 5.0))
    poisson_photons = params.get("poisson_photons", 30)

    jp2_prob = float(params.get("jp2_prob", 1.0))

    return_meta = bool(params.get("return_meta", False))
    meta = {"seed": int(seed), "scale": int(scale), "target_lr_size": target_lr_size}

    r_choice = rng.choice(len(resize_factors), p=resize_probs)
    r_factor = float(resize_factors[r_choice])
    if r_factor != 1.0:
        new_size = (max(1, int(W * r_factor)), max(1, int(H * r_factor)))
        interp = rnd.choice(resize_interps)
        img = img.resize(new_size, resample=interp)
        if return_meta:
            meta.update({"resize_factor": r_factor, "resize_interp": str(interp)})

    if rnd.random() < blur_prob:
        use_aniso = rnd.random() < aniso_prob
        if use_aniso:
            sigma_x = float(rnd.uniform(*sigma_range))
            sigma_y = float(rnd.uniform(*sigma_range))
            theta = float(rnd.uniform(0, math.pi))
            kernel = _anisotropic_gaussian_kernel(sigma_x, sigma_y, theta)
            img = _apply_kernel_pil(img, kernel)
            if return_meta:
                meta.update({"blur_type": "anisotropic", "sigma_x": sigma_x, "sigma_y": sigma_y, "theta": theta})
        else:
            sigma = float(rnd.uniform(*sigma_range))
            img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
            if return_meta:
                meta.update({"blur_type": "isotropic", "sigma": sigma})

    np_img = np.array(img).astype(np.float32)

    if "poisson" in noise_types:
        photons = float(poisson_photons)
        lam = np.clip(np_img / 255.0 * photons, 1e-6, None)
        pois = rng.poisson(lam)
        np_img = (pois / photons) * 255.0
        if return_meta:
            meta["poisson_photons"] = photons

    if "gaussian" in noise_types:
        sigma = float(rnd.uniform(*gaussian_std_range))
        if sigma > 0.0:
            np_img += rng.normal(0, sigma, size=np_img.shape)
        if return_meta:
            meta["gaussian_sigma"] = sigma

    np_img = np.clip(np_img, 0, 255).astype(np.uint8)
    img = Image.fromarray(np_img)

    lr = img.resize(target_lr_size, resample=Image.Resampling.BOX)

    if rnd.random() < jp2_prob:
        lr = _jp2_encode_decode(lr, rnd=rnd, params=params, return_meta=return_meta, meta=meta)
    else:
        if return_meta:
            meta["jp2_backend"] = "skipped"
            meta["jp2_prob"] = jp2_prob

    if return_meta:
        meta["final_lr_size"] = lr.size
        return lr, meta

    return lr
