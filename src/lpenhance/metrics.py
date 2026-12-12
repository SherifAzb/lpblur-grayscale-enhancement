"""Full-reference quality metrics.

MSE and PSNR are direct definitions.  SSIM follows Wang et al. (2004) with an
11x11 Gaussian window (sigma = 1.5), K1 = 0.01, K2 = 0.03 and the sample
covariance correction N/(N-1) used by the reference implementations.  The
implementation is verified against scikit-image in tests/test_units.py; the
agreement is reported in the report's validation section.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

K1 = 0.01
K2 = 0.03
WIN_SIZE = 11
SIGMA = 1.5
TRUNCATE = 3.5


def mse(ref: np.ndarray, test: np.ndarray) -> float:
    """Mean squared error between two uint8 images."""
    d = ref.astype(np.float64) - test.astype(np.float64)
    return float(np.mean(d * d))


def mae(ref: np.ndarray, test: np.ndarray) -> float:
    """Mean absolute error between two uint8 images."""
    return float(np.mean(np.abs(ref.astype(np.float64) - test.astype(np.float64))))


def psnr(ref: np.ndarray, test: np.ndarray, data_range: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB.  Identical images give ``inf``."""
    e = mse(ref, test)
    if e <= 0.0:
        return float("inf")
    return float(10.0 * np.log10(data_range ** 2 / e))


def _gaussian_window(win_size: int = WIN_SIZE, sigma: float = SIGMA) -> np.ndarray:
    r = win_size // 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    g /= g.sum()
    return np.outer(g, g)


def ssim(ref: np.ndarray, test: np.ndarray, data_range: float = 255.0,
         win_size: int = WIN_SIZE, sigma: float = SIGMA) -> float:
    """Mean structural similarity index in [-1, 1]."""
    x = ref.astype(np.float64)
    y = test.astype(np.float64)
    win = _gaussian_window(win_size, sigma)
    cov_norm = data_range / (data_range - 1.0)

    ux = ndi.correlate(x, win, mode="reflect")
    uy = ndi.correlate(y, win, mode="reflect")
    uxx = ndi.correlate(x * x, win, mode="reflect")
    uyy = ndi.correlate(y * y, win, mode="reflect")
    uxy = ndi.correlate(x * y, win, mode="reflect")

    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)

    c1 = (K1 * data_range) ** 2
    c2 = (K2 * data_range) ** 2
    a1 = 2.0 * ux * uy + c1
    a2 = 2.0 * vxy + c2
    b1 = ux * ux + uy * uy + c1
    b2 = vx + vy + c2
    s = (a1 * a2) / (b1 * b2)
    return float(np.mean(s))


def all_metrics(ref: np.ndarray, test: np.ndarray) -> dict:
    """Every full-reference metric we report, in one call."""
    return {
        "mse": mse(ref, test),
        "mae": mae(ref, test),
        "psnr": psnr(ref, test),
        "ssim": ssim(ref, test),
    }


def gradient_energy(img: np.ndarray) -> float:
    """Mean squared Sobel gradient magnitude: a sharpness / edge proxy."""
    x = img.astype(np.float64)
    gx = ndi.sobel(x, axis=1, mode="reflect")
    gy = ndi.sobel(x, axis=0, mode="reflect")
    return float(np.mean(gx * gx + gy * gy))


def levenshtein(a: str, b: str) -> int:
    """Edit distance between two strings (insert / delete / substitute)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
