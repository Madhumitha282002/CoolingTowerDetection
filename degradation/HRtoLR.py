"""
Context: 
As part of my research on super-resolution for remote sensing, 
I needed a way to simulate how high-resolution (HR) satellite imagery might degrade into low-resolution (LR) imagery that is commonly available
from sources like NAIP. This module implements a deterministic degradation pipeline that takes an HR image and produces a degraded LR version, 
mimicking the effects of blur, noise, downsampling, and JPEG2000 compression artifacts.

Each function in this code has clear docstrings explaining its purpose, parameters, and return values. 
The main function `degrade_naip_like` orchestrates the entire pipeline, and it is designed to be flexible with user-configurable parameters for each step of the degradation process.
"""

"""
NAIP-like deterministic degradation pipeline (JP2 on LR)

This module provides `degrade_naip_like`, a function that takes a high-resolution
(HR) image and simulates how it might look after going through a remote-sensing /
NAIP-like degradation process.

The pipeline includes:
  1. Random resize
  2. Blur (anisotropic or isotropic)
  3. Noise addition (Poisson and/or Gaussian)
  4. Downscaling to low resolution (LR)
  5. JPEG2000 compression/decompression on the LR image

All randomness is controlled by the provided `seed`, so the same input + seed
will always produce the same degraded output.
"""

# -----------------------------------------------------------------------------
# Libraries and imports
# -----------------------------------------------------------------------------

from PIL import Image, ImageFilter
import numpy as np
import io
import random
import math
import tempfile
import os
from typing import Optional, Tuple


# -----------------------------------------------------------------------------
# Blur kernel creation utilities
# -----------------------------------------------------------------------------

def _anisotropic_gaussian_kernel(sigma_x, sigma_y, theta=0.0):
    """
    Create an anisotropic Gaussian blur kernel.

    An anisotropic Gaussian is a blur that can be stretched differently in the
    x and y directions, and rotated by an angle `theta`. This is useful for
    simulating directional blur rather than simple circular blur.

    Parameters:
        sigma_x: standard deviation of blur along x-axis
        sigma_y: standard deviation of blur along y-axis
        theta: rotation angle in radians

    Returns:
        A 2D NumPy array representing the blur kernel.
    """
    # Choose kernel size large enough to capture most of the Gaussian energy.
    sig_max = max(sigma_x, sigma_y)
    k = max(3, int(2 * math.ceil(3 * sig_max) + 1))

    # Ensure the kernel size is odd so it has a clear center pixel.
    if k % 2 == 0:
        k += 1

    # Create a coordinate grid centered at zero.
    ax = np.arange(-(k // 2), (k // 2) + 1)
    xx, yy = np.meshgrid(ax, ax)

    # Rotation matrix components for rotating the coordinate system.
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    # Rotate coordinates.
    xr = cos_t * xx + sin_t * yy
    yr = -sin_t * xx + cos_t * yy

    # Evaluate the anisotropic Gaussian formula.
    kernel = np.exp(-0.5 * ((xr ** 2) / (sigma_x ** 2 + 1e-8) + (yr ** 2) / (sigma_y ** 2 + 1e-8)))

    # Normalize so that kernel sums to 1 (important to preserve brightness).
    kernel = kernel / kernel.sum()
    return kernel


def _apply_kernel_pil(img: Image.Image, kernel: np.ndarray) -> Image.Image:
    """
    Apply a 2D blur kernel to a PIL image.

    For small kernels (<= 5x5), this uses Pillow's built-in kernel filter.
    For larger kernels, it falls back to FFT-based convolution using NumPy.

    Parameters:
        img: input PIL image
        kernel: 2D convolution kernel

    Returns:
        A new PIL image after convolution.
    """
    k_h, k_w = kernel.shape
    kernel = kernel.astype(np.float32)

    # Compute the sum of the kernel. If zero, convolution would be invalid.
    s = float(kernel.sum())
    if s == 0:
        return img

    # Normalize again for safety.
    kernel = kernel / s

    # For very small kernels, Pillow can handle convolution directly.
    if k_h <= 5 and k_w <= 5:
        flat = kernel.flatten().astype(np.float32)
        pil_kernel = ImageFilter.Kernel((k_w, k_h), flat.tolist(), scale=float(flat.sum()))
        return img.filter(pil_kernel)

    # Convert image to NumPy for manual FFT-based convolution.
    arr = np.array(img).astype(np.float32)
    H, W = arr.shape[:2]

    # Create a padded kernel the same size as the image.
    pad_kernel = np.zeros((H, W), dtype=np.float32)
    pad_kernel[:k_h, :k_w] = kernel

    # Shift kernel so its center aligns with frequency-domain convolution rules.
    pad_kernel = np.roll(pad_kernel, -(k_h // 2), axis=0)
    pad_kernel = np.roll(pad_kernel, -(k_w // 2), axis=1)

    # FFT of kernel.
    fft_k = np.fft.fft2(pad_kernel)

    # Output array with same shape as input image.
    out = np.empty_like(arr)

    # Convolve each color channel independently.
    for c in range(arr.shape[2]):
        fft_img = np.fft.fft2(arr[:, :, c])
        conv = np.fft.ifft2(fft_img * fft_k).real
        out[:, :, c] = conv

    # Clamp pixel values to valid image range and convert back to uint8.
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


# -----------------------------------------------------------------------------
# JPEG2000 helpers
# -----------------------------------------------------------------------------

def _jp2_compress_pillow(img: Image.Image, rate: float) -> Image.Image:
    """
    Try to compress and decompress an image using Pillow's JPEG2000 support.

    This simulates the compression artifacts that may appear in delivered
    low-resolution imagery.

    Parameters:
        img: input PIL image
        rate: compression rate parameter for JPEG2000

    Returns:
        Reconstructed PIL image after JPEG2000 encode/decode.
    """
    save_kwargs = {
        "format": "JPEG2000",
        "quality_mode": "rates",
        "quality_layers": [float(rate)]
    }

    try:
        # First try in-memory encode/decode.
        buf = io.BytesIO()
        img.save(buf, **save_kwargs)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    except Exception:
        # If in-memory fails, try using a temporary .jp2 file on disk.
        tmp = tempfile.NamedTemporaryFile(suffix=".jp2", delete=False)
        try:
            tmp.close()
            img.save(tmp.name, **save_kwargs)
            out = Image.open(tmp.name)
            out.load()
            return out.convert("RGB")
        finally:
            # Clean up temp file no matter what.
            try:
                os.remove(tmp.name)
            except Exception:
                pass


def _jp2_proxy(img: Image.Image, strength: float) -> Image.Image:
    """
    Approximate JPEG2000-like degradation when true JPEG2000 support is
    unavailable.

    This is only a proxy, not a real JPEG2000 codec. It adds a blur-like,
    softened, slightly sharpened effect to mimic compression artifacts.

    Parameters:
        img: input PIL image
        strength: controls how strong the proxy artifact effect is

    Returns:
        PIL image with proxy compression effect applied.
    """
    # Clamp strength to [0, 1].
    strength = float(np.clip(strength, 0.0, 1.0))

    # Stronger proxy compression -> more blur.
    blur_r = 0.6 + 1.2 * strength
    low = img.filter(ImageFilter.GaussianBlur(radius=blur_r))

    # Convert to arrays for additional detail manipulation.
    low_np = np.array(low).astype(np.float32)
    blur2 = np.array(low.filter(ImageFilter.GaussianBlur(radius=1.0))).astype(np.float32)

    # Add a small edge-like residual to imitate compression ringing / overshoot.
    k = 0.35 * strength
    out = low_np + k * (low_np - blur2)

    # Return valid image.
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def _jp2_encode_decode(img: Image.Image, rnd: random.Random, params: dict, return_meta: bool, meta: dict) -> Image.Image:
    """
    Apply JPEG2000 compression/decompression to the image.

    It first tries real JPEG2000 via Pillow. If that fails, or if proxy mode is
    forced, it falls back to a synthetic approximation.

    Parameters:
        img: PIL image to compress
        rnd: Python random generator for deterministic sampling
        params: user parameter dictionary
        return_meta: whether metadata should be recorded
        meta: metadata dictionary to update in-place

    Returns:
        JPEG2000-degraded PIL image.
    """
    jp2_rate_range: Tuple[float, float] = params.get("jp2_rate_range", (0.25, 1.5))
    jp2_force_proxy = bool(params.get("jp2_force_proxy", False))
    jp2_proxy_strength_range: Tuple[float, float] = params.get("jp2_proxy_strength_range", (0.2, 0.7))

    # Randomly sample compression rate.
    rate = float(rnd.uniform(jp2_rate_range[0], jp2_rate_range[1]))

    # Try real JPEG2000 unless proxy mode is explicitly forced.
    if not jp2_force_proxy:
        try:
            out = _jp2_compress_pillow(img, rate=rate)
            if return_meta:
                meta.update({"jp2_backend": "pillow_jpeg2000", "jp2_rate": rate})
            return out
        except Exception as e:
            # If real JPEG2000 fails, note that and continue with proxy.
            if return_meta:
                meta.update({
                    "jp2_backend": "proxy_fallback",
                    "jp2_rate": rate,
                    "jp2_error": str(e)
                })

    # Proxy fallback path.
    strength = float(rnd.uniform(jp2_proxy_strength_range[0], jp2_proxy_strength_range[1]))
    out = _jp2_proxy(img, strength=strength)

    if return_meta:
        meta.update({
            "jp2_backend": "proxy",
            "jp2_proxy_strength": strength,
            "jp2_rate": rate
        })

    return out


# -----------------------------------------------------------------------------
# Main degradation pipeline
# -----------------------------------------------------------------------------

def degrade_naip_like(hr_pil_image: Image.Image, scale: int = 4, seed: int = 0, params: Optional[dict] = None):
    """
    Degrade a high-resolution image to simulate NAIP-like low-resolution imagery.

    Steps:
        1. Convert HR input to RGB
        2. Optionally resize the image randomly
        3. Optionally blur the image
        4. Add noise
        5. Downscale to LR target size
        6. Optionally apply JPEG2000 compression artifacts

    Parameters:
        hr_pil_image: input high-resolution PIL image
        scale: downscaling factor (used if target LR size is not explicitly given)
        seed: random seed for deterministic output
        params: optional dictionary controlling pipeline behavior

    Returns:
        If return_meta=False:
            lr_image
        If return_meta=True:
            (lr_image, meta_dict)
    """
    if params is None:
        params = {}

    # Two random generators:
    # - rnd for Python's random module
    # - rng for NumPy-based randomness
    # Both are seeded identically for deterministic behavior.
    rnd = random.Random(seed)
    rng = np.random.default_rng(seed)

    # Ensure image is in RGB format.
    img = hr_pil_image.convert("RGB")
    W, H = img.size

    # -------------------------------------------------------------------------
    # Determine target low-resolution size
    # -------------------------------------------------------------------------

    # User may provide an explicit target LR size, useful for non-integer scaling.
    target_lr_size = None
    if params is not None and "target_lr_size" in params:
        t = params.get("target_lr_size")
        if isinstance(t, (list, tuple)) and len(t) == 2:
            target_lr_size = (int(t[0]), int(t[1]))
        else:
            raise ValueError("params['target_lr_size'] must be a (W,H) tuple")

    if target_lr_size is None:
        # If no explicit size is given, infer LR size from HR size and scale.
        # HR dimensions must be divisible by the scale factor.
        assert W % scale == 0 and H % scale == 0, (
            f"HR size must be divisible by scale={scale} "
            f"or provide params['target_lr_size']"
        )
        target_lr_size = (W // scale, H // scale)

    # -------------------------------------------------------------------------
    # Random resize settings
    # -------------------------------------------------------------------------

    # The pipeline may randomly resize the image before blur/noise/downsampling.
    # Example factors:
    #   0.5 = shrink first
    #   1.0 = keep original size
    #   1.5 = enlarge first
    resize_probs = params.get("resize_probs", (0.2, 0.6, 0.2))
    resize_factors = params.get("resize_factors", (0.5, 1.0, 1.5))

    # Possible interpolation methods used during resizing.
    resize_interps = params.get(
        "resize_interps",
        [Image.Resampling.BICUBIC, Image.Resampling.BILINEAR, Image.Resampling.LANCZOS]
    )

    # Validate probability/factor configuration.
    if len(resize_probs) != len(resize_factors):
        raise ValueError("`resize_probs` must have same length as `resize_factors`")

    # Normalize probabilities if they do not sum exactly to 1.
    sum_probs = float(sum(resize_probs))
    if not (0.999 <= sum_probs <= 1.001):
        resize_probs = tuple(float(p) / sum_probs for p in resize_probs)

    # -------------------------------------------------------------------------
    # Blur and noise settings
    # -------------------------------------------------------------------------

    blur_prob = float(params.get("blur_prob", 0.9))          # chance to apply blur
    aniso_prob = float(params.get("aniso_prob", 0.5))       # if blurred, chance of anisotropic blur
    sigma_range = params.get("sigma_range", (0.1, 2.0))     # blur strength range

    # Allowed noise types:
    #   ["gaussian"]
    #   ["poisson"]
    #   ["poisson", "gaussian"]
    noise_types = params.get("noise_types", ["gaussian"])

    gaussian_std_range = params.get("gaussian_std_range", (0.0, 5.0))
    poisson_photons = params.get("poisson_photons", 30)

    # Probability of applying JPEG2000 degradation at the end.
    jp2_prob = float(params.get("jp2_prob", 1.0))

    # Whether to return metadata describing random choices made in the pipeline.
    return_meta = bool(params.get("return_meta", False))
    meta = {"seed": int(seed), "scale": int(scale), "target_lr_size": target_lr_size}

    # -------------------------------------------------------------------------
    # Step 1: Random resize
    # -------------------------------------------------------------------------

    # Choose one resize factor according to the configured probabilities.
    r_choice = rng.choice(len(resize_factors), p=resize_probs)
    r_factor = float(resize_factors[r_choice])

    if r_factor != 1.0:
        new_size = (max(1, int(W * r_factor)), max(1, int(H * r_factor)))
        interp = rnd.choice(resize_interps)
        img = img.resize(new_size, resample=interp)

        if return_meta:
            meta.update({"resize_factor": r_factor, "resize_interp": str(interp)})

    # -------------------------------------------------------------------------
    # Step 2: Blur
    # -------------------------------------------------------------------------

    if rnd.random() < blur_prob:
        use_aniso = rnd.random() < aniso_prob

        if use_aniso:
            # Apply directionally stretched blur.
            sigma_x = float(rnd.uniform(*sigma_range))
            sigma_y = float(rnd.uniform(*sigma_range))
            theta = float(rnd.uniform(0, math.pi))

            kernel = _anisotropic_gaussian_kernel(sigma_x, sigma_y, theta)
            img = _apply_kernel_pil(img, kernel)

            if return_meta:
                meta.update({
                    "blur_type": "anisotropic",
                    "sigma_x": sigma_x,
                    "sigma_y": sigma_y,
                    "theta": theta
                })
        else:
            # Apply standard circular Gaussian blur.
            sigma = float(rnd.uniform(*sigma_range))
            img = img.filter(ImageFilter.GaussianBlur(radius=sigma))

            if return_meta:
                meta.update({"blur_type": "isotropic", "sigma": sigma})

    # -------------------------------------------------------------------------
    # Step 3: Convert to NumPy for noise addition
    # -------------------------------------------------------------------------

    np_img = np.array(img).astype(np.float32)

    # -------------------------------------------------------------------------
    # Step 4: Add Poisson noise
    # -------------------------------------------------------------------------

    if "poisson" in noise_types:
        # Poisson noise is often used to simulate photon/counting noise.
        photons = float(poisson_photons)

        # Convert image intensity to expected photon counts.
        lam = np.clip(np_img / 255.0 * photons, 1e-6, None)

        # Sample from Poisson distribution.
        pois = rng.poisson(lam)

        # Convert back to 0-255 range.
        np_img = (pois / photons) * 255.0

        if return_meta:
            meta["poisson_photons"] = photons

    # -------------------------------------------------------------------------
    # Step 5: Add Gaussian noise
    # -------------------------------------------------------------------------

    if "gaussian" in noise_types:
        sigma = float(rnd.uniform(*gaussian_std_range))

        if sigma > 0.0:
            np_img += rng.normal(0, sigma, size=np_img.shape)

        if return_meta:
            meta["gaussian_sigma"] = sigma

    # Convert noisy image back to valid image format.
    np_img = np.clip(np_img, 0, 255).astype(np.uint8)
    img = Image.fromarray(np_img)

    # -------------------------------------------------------------------------
    # Step 6: Downscale to low resolution
    # -------------------------------------------------------------------------

    # BOX resampling is often used to simulate simple averaging/downsampling.
    lr = img.resize(target_lr_size, resample=Image.Resampling.BOX)

    # -------------------------------------------------------------------------
    # Step 7: Apply JPEG2000 compression artifacts on LR image
    # -------------------------------------------------------------------------

    if rnd.random() < jp2_prob:
        lr = _jp2_encode_decode(lr, rnd=rnd, params=params, return_meta=return_meta, meta=meta)
    else:
        if return_meta:
            meta["jp2_backend"] = "skipped"
            meta["jp2_prob"] = jp2_prob

    # -------------------------------------------------------------------------
    # Return final result
    # -------------------------------------------------------------------------

    if return_meta:
        meta["final_lr_size"] = lr.size
        return lr, meta

    return lr