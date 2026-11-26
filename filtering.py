"""Linear filtering, gradients and frequency-domain analysis (Task 1.2 / requirement b).

Everything returns plain NumPy arrays so the same functions are reused by the report scripts
and by the Streamlit/Gradio app.
"""

from __future__ import annotations
import numpy as np
import cv2
from numpy.lib.stride_tricks import sliding_window_view
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim


# --------------------------------------------------------------------------- #
# Noise models
# --------------------------------------------------------------------------- #
def add_gaussian_noise(img, sigma=20.0, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount=0.05, seed=0):
    rng = np.random.default_rng(seed)
    out = img.copy()
    mask = rng.random(img.shape[:2])
    out[mask < amount / 2] = 0
    out[mask > 1 - amount / 2] = 255
    return out


# --------------------------------------------------------------------------- #
# Linear filtering: kernels + convolution from scratch
# --------------------------------------------------------------------------- #
def box_kernel(k=5):
    return np.ones((k, k), np.float32) / (k * k)


def gaussian_kernel(k=5, sigma=1.0):
    ax = np.arange(k) - (k - 1) / 2
    g = np.exp(-(ax**2) / (2 * sigma**2))
    kern = np.outer(g, g)
    return (kern / kern.sum()).astype(np.float32)


def correlate2d(gray, kernel, border="reflect"):
    """2-D correlation implemented from scratch with a sliding window (no cv2.filter2D)."""
    kh, kw = kernel.shape
    padded = np.pad(gray.astype(np.float32), ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode=border)
    windows = sliding_window_view(padded, (kh, kw))
    return np.einsum("ijkl,kl->ij", windows, kernel.astype(np.float32))


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def denoise_all(noisy):
    """Apply the four classic denoisers. Returns {name: image}."""
    return {
        "box 5x5": cv2.blur(noisy, (5, 5)),
        "gaussian 5x5 s=1.2": cv2.GaussianBlur(noisy, (5, 5), 1.2),
        "median 5x5": cv2.medianBlur(noisy, 5),
        "bilateral": cv2.bilateralFilter(noisy, 7, 50, 5),
    }


def denoise_report(clean_gray, noisy_gray):
    """PSNR / SSIM of every denoiser against the clean reference."""
    rows = {"noisy input": (psnr(clean_gray, noisy_gray), ssim(clean_gray, noisy_gray))}
    for name, out in denoise_all(noisy_gray).items():
        rows[name] = (psnr(clean_gray, out), ssim(clean_gray, out))
    return rows


# --------------------------------------------------------------------------- #
# Gradients and edges
# --------------------------------------------------------------------------- #
def sobel_gradients(gray, ksize=3, blur_sigma=1.0):
    g = cv2.GaussianBlur(gray, (0, 0), blur_sigma) if blur_sigma > 0 else gray
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=ksize)
    return gx, gy, np.hypot(gx, gy), np.arctan2(gy, gx)


def canny_auto(gray, sigma=0.33, blur_sigma=1.2):
    """Canny with thresholds derived from the median intensity (parameter-free in practice)."""
    g = cv2.GaussianBlur(gray, (0, 0), blur_sigma)
    m = float(np.median(g))
    return cv2.Canny(g, int(max(0, (1 - sigma) * m)), int(min(255, (1 + sigma) * m)))


def laplacian_sharpness(gray):
    """Variance of the Laplacian - a standard blur / focus score (low = blurry photo)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def gradient_stats(gray):
    _, _, mag, _ = sobel_gradients(gray)
    return {
        "mean gradient magnitude": float(mag.mean()),
        "edge density (Canny)": float((canny_auto(gray) > 0).mean()),
        "sharpness (var Laplacian)": laplacian_sharpness(gray),
    }


# --------------------------------------------------------------------------- #
# Frequency domain
# --------------------------------------------------------------------------- #
def fft_spectrum(gray):
    """Centred FFT; returns (complex spectrum, log-magnitude image for display)."""
    F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    return F, np.log1p(np.abs(F))


def _radius_grid(shape):
    h, w = shape
    y, x = np.ogrid[:h, :w]
    return np.hypot(y - h / 2, x - w / 2)


def fft_filter(gray, cutoff=30, kind="lowpass"):
    """Gaussian low-/high-pass filtering in the Fourier domain (no ringing, unlike an ideal mask)."""
    F, _ = fft_spectrum(gray)
    low = np.exp(-(_radius_grid(gray.shape) ** 2) / (2 * cutoff**2))
    H = low if kind == "lowpass" else 1 - low
    out = np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))
    if kind == "highpass":
        out = out - out.min()
    return (
        np.clip(out, 0, 255).astype(np.uint8)
        if kind == "lowpass"
        else cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    )


def high_frequency_energy_ratio(gray, cutoff=30):
    """Share of spectral energy above ``cutoff`` px - rises with texture, spots and sensor noise."""
    F, _ = fft_spectrum(gray)
    p = np.abs(F) ** 2
    p[gray.shape[0] // 2, gray.shape[1] // 2] = 0  # drop DC term
    return float(p[_radius_grid(gray.shape) > cutoff].sum() / p.sum())


# --------------------------------------------------------------------------- #
# Multi-scale analysis (Gaussian pyramid)
# --------------------------------------------------------------------------- #
def gaussian_pyramid(gray, levels=4):
    pyr = [gray]
    for _ in range(levels - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr
