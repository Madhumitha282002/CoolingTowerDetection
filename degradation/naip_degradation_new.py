"""NAIP-like deterministic degradation pipeline (JP2 on LR)

This module provides `degrade_naip_like` which simulates NAIP delivery
following a physically-motivated sequence:
  1. atmospheric haze/scatter (additive path-radiance model)
  2. optical blur (anisotropic/isotropic Gaussian PSF)
  3. per-channel radiometric perturbation (gain + bias)
  4. sensor noise (Poisson shot noise + Gaussian read noise)
  5. downsampling (randomised BOX / LANCZOS resampling)
  6. JP2 / JPEG compression artefacts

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


def _jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    """JPEG compress/decompress as a proxy for real compression artefacts."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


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

    jp2_fallback_jpeg = bool(params.get("jp2_fallback_jpeg", True))
    jpeg_quality_range: Tuple[int, int] = params.get("jpeg_quality_range", (40, 85))

    if not jp2_force_proxy:
        try:
            out = _jp2_compress_pillow(img, rate=rate)
            if return_meta:
                meta.update({"jp2_backend": "pillow_jpeg2000", "jp2_rate": rate})
            return out
        except Exception as e:
            if return_meta:
                meta.update({"jp2_fallback_reason": str(e)})
            # Fall through to JPEG or blur-proxy fallback

    # Prefer JPEG artefact proxy (more physically analogous to real
    # compression artefacts than the blur+unsharp proxy).
    if jp2_fallback_jpeg:
        quality = int(rnd.randint(*jpeg_quality_range))
        out = _jpeg_compress(img, quality=quality)
        if return_meta:
            meta.update({"jp2_backend": "jpeg_fallback", "jpeg_quality": quality, "jp2_rate": rate})
        return out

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

    blur_prob = float(params.get("blur_prob", 0.9))
    aniso_prob = float(params.get("aniso_prob", 0.5))
    sigma_range = params.get("sigma_range", (0.1, 2.0))

    # --- Atmospheric haze params ---
    haze_prob = float(params.get("haze_prob", 0.8))
    haze_strength_range = params.get("haze_strength_range", (0.02, 0.15))
    airlight_range = params.get("airlight_range", (240, 255))

    # --- Per-channel radiometric perturbation params ---
    radiometric_prob = float(params.get("radiometric_prob", 0.8))
    radiometric_gain_range = params.get("radiometric_gain_range", (0.95, 1.05))
    radiometric_bias_range = params.get("radiometric_bias_range", (-3.0, 3.0))

    # --- Sensor noise params ---
    noise_types = params.get("noise_types", ["poisson", "gaussian"])  # both by default
    gaussian_std_range = params.get("gaussian_std_range", (1.0, 8.0))
    poisson_photons = params.get("poisson_photons", 30)

    # --- Downsampling params ---
    downsample_resamplers = params.get(
        "downsample_resamplers",
        [Image.Resampling.BOX, Image.Resampling.LANCZOS],
    )

    jp2_prob = float(params.get("jp2_prob", 1.0))

    return_meta = bool(params.get("return_meta", False))
    meta = {"seed": int(seed), "scale": int(scale), "target_lr_size": target_lr_size}

    # ----- Step 4: Atmospheric haze / scatter -----
    if rnd.random() < haze_prob:
        haze_strength = float(rnd.uniform(*haze_strength_range))
        airlight = float(rnd.uniform(*airlight_range))
        np_haze = np.array(img).astype(np.float32)
        np_haze = np_haze * (1.0 - haze_strength) + airlight * haze_strength
        img = Image.fromarray(np.clip(np_haze, 0, 255).astype(np.uint8))
        if return_meta:
            meta.update({"haze_strength": haze_strength, "airlight": airlight})

    # ----- Step 5: Optical blur (PSF + atmospheric turbulence) -----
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

    # ----- Step 6: Per-channel radiometric perturbation -----
    np_img = np.array(img).astype(np.float32)
    if rnd.random() < radiometric_prob:
        gains = np.array([float(rnd.uniform(*radiometric_gain_range)) for _ in range(3)], dtype=np.float32)
        biases = np.array([float(rnd.uniform(*radiometric_bias_range)) for _ in range(3)], dtype=np.float32)
        np_img = np_img * gains[np.newaxis, np.newaxis, :] + biases[np.newaxis, np.newaxis, :]
        if return_meta:
            meta.update({"radiometric_gains": gains.tolist(), "radiometric_biases": biases.tolist()})

    # ----- Step 7: Sensor noise (shot + read noise) -----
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

    # ----- Step 8: Downsampling (randomised resampler) -----
    ds_resampler = rnd.choice(downsample_resamplers)
    lr = img.resize(target_lr_size, resample=ds_resampler)
    if return_meta:
        meta["downsample_resampler"] = str(ds_resampler)

    # ----- Step 9: JP2 / JPEG compression -----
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
