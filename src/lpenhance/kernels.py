"""Motion point-spread functions and their blind estimation from a single image.

The Wiener filter needs a PSF.  The blurred plate images have unknown,
spatially varying motion blur, so the PSF has to be estimated from the blurred
image itself.  We use the power-cepstrum method (Cannon 1976; Rom 1997): a
linear motion blur of length L convolves the sharp image with a line kernel,
which multiplies the spectrum by a sinc-like pattern.  Taking the log of the
spectrum and then the inverse FFT again (the cepstrum) turns that periodic
pattern into a pair of peaks located at distance L from the origin, in the
direction of the motion.  Reading the strongest peak outside a small guard
radius gives (L, theta).

This is a real, classical estimator, not a placeholder.  It is also only
approximate on real, spatially varying blur, and the report says so.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def motion_psf(length: float, angle_deg: float) -> np.ndarray:
    """A normalised line PSF of the given length, rotated to ``angle_deg``.

    The line is drawn horizontally through the centre of a square kernel and
    then rotated with a real (interpolating) affine warp, so the kernel is
    anti-aliased and sub-pixel accurate.  ``angle_deg`` is in OpenCV's image
    convention (positive = counter-clockwise on screen, y pointing down).
    """
    length = float(max(1.0, length))
    size = int(np.ceil(length)) + 2
    if size % 2 == 0:
        size += 1
    k = np.zeros((size, size), dtype=np.float32)
    c = size // 2
    half = int(round(length / 2.0))
    k[c, max(0, c - half):min(size, c + half + 1)] = 1.0
    if angle_deg % 180.0 != 0.0:
        m = cv2.getRotationMatrix2D((size / 2.0 - 0.5, size / 2.0 - 0.5), angle_deg, 1.0)
        k = cv2.warpAffine(k, m, (size, size), flags=cv2.INTER_LINEAR)
    s = float(k.sum())
    if s <= 0:
        return np.ones((1, 1), dtype=np.float64)
    return (k / s).astype(np.float64)


def gaussian_psf(sigma: float) -> np.ndarray:
    """A normalised isotropic Gaussian PSF of the given standard deviation."""
    sigma = float(max(0.3, sigma))
    r = int(max(1, np.ceil(2.5 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    g /= g.sum()
    k = np.outer(g, g)
    return k / k.sum()


def estimate_motion(img: np.ndarray, min_len: float = 6.0, max_len: float = 70.0,
                    guard: float = 4.0) -> tuple:
    """Estimate (length, angle, confidence) of motion blur from one grey image.

    ``confidence`` is the cepstral peak divided by the median of the searched
    annulus; values near 1 mean the estimate is indistinguishable from noise.
    """
    x = img.astype(np.float64)
    x = x - x.mean()
    win = np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
    spec = np.fft.fft2(x * win)
    log_mag = np.log1p(np.abs(spec))
    cep = np.abs(np.fft.fftshift(np.fft.ifft2(log_mag)))
    cep = ndi.gaussian_filter(cep, 1.0)

    h, w = cep.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy - cy, xx - cx)
    mask = (r >= max(min_len, guard)) & (r <= min(max_len, min(cy, cx) - 1))
    if not mask.any():
        return 0.0, 0.0, 0.0
    vals = np.where(mask, cep, -np.inf)
    dy, dx = np.unravel_index(int(np.argmax(vals)), cep.shape)
    length = float(np.hypot(dy - cy, dx - cx))
    # Image convention: +angle is counter-clockwise on screen.  With y pointing
    # down, a vector (dy, dx) corresponds to a screen angle of atan2(-dy, dx).
    angle = float(np.degrees(np.arctan2(-(dy - cy), dx - cx)))
    base = float(np.median(cep[mask]))
    conf = float(cep[dy, dx] / base) if base > 0 else 0.0
    return length, angle, conf


def wiener_deconvolve(img: np.ndarray, psf: np.ndarray, K: float = 0.01) -> np.ndarray:
    """Wiener deconvolution of an 8-bit grey image.

    F = conj(H) / (|H|^2 + K) * G, with K the noise-to-signal power ratio.
    The image is reflect-padded by half the PSF size so the circular
    convolution of the FFT does not wrap the plate borders into the result.
    """
    f = img.astype(np.float64) / 255.0
    ph, pw = psf.shape
    py, px = ph // 2, pw // 2
    fp = np.pad(f, ((py, py), (px, px)), mode="reflect")

    h, w = fp.shape
    H = np.zeros((h, w), dtype=np.float64)
    H[:ph, :pw] = psf
    H = np.roll(np.roll(H, -py, axis=0), -px, axis=1)

    G = np.fft.fft2(fp)
    Hf = np.fft.fft2(H)
    F = np.conj(Hf) / (np.abs(Hf) ** 2 + float(K)) * G
    out = np.real(np.fft.ifft2(F))
    out = out[py:py + f.shape[0], px:px + f.shape[1]]
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


# ------------------------------------------------------- Richardson-Lucy
def _conv_same(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """'same'-size 2-D convolution, done in the frequency domain."""
    from scipy.signal import fftconvolve
    return fftconvolve(a, k, mode="same")


def richardson_lucy(img: np.ndarray, psf: np.ndarray, iters: int = 30,
                    eps: float = 1e-6) -> np.ndarray:
    """Richardson-Lucy maximum-likelihood deconvolution (Poisson noise model).

    The classic multiplicative update
        x <- x * ( (y / (x * h)) * h_flipped )
    with the observation y in [0, 1].  It preserves total intensity and cannot
    produce negative values, but it amplifies noise as iterations grow, which is
    why the iteration count is a tuned parameter and the report shows what it
    costs.
    """
    y = np.clip(img.astype(np.float64) / 255.0, 0.0, 1.0)
    h = psf / psf.sum()
    hf = h[::-1, ::-1]
    x = np.full_like(y, max(y.mean(), 1e-3))
    for _ in range(int(iters)):
        conv = _conv_same(x, h)
        x *= _conv_same(y / np.maximum(conv, eps), hf)
        x = np.clip(x, 0.0, 1.0)
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def blind_richardson_lucy(img: np.ndarray, psf_size: int = 15, iters: int = 12,
                          inner: int = 6, eps: float = 1e-6) -> tuple:
    """Alternating (Ayers-Dainty) blind deconvolution.

    Estimates the PSF and the sharp image jointly from the blurred observation
    alone: each outer iteration runs ``inner`` Richardson-Lucy image updates with
    the current PSF, then one Richardson-Lucy update of the PSF with the current
    image, followed by re-normalisation and a support constraint.  Nothing here
    ever looks at the sharp reference.

    Returns (restored uint8 image, estimated PSF).
    """
    y = np.clip(img.astype(np.float64) / 255.0, 0.0, 1.0)
    s = int(psf_size) | 1
    h = np.full((s, s), 1.0 / (s * s))
    x = np.full_like(y, max(y.mean(), 1e-3))
    for _ in range(int(iters)):
        hf = h[::-1, ::-1]
        for _ in range(int(inner)):
            conv = _conv_same(x, h)
            x *= _conv_same(y / np.maximum(conv, eps), hf)
            x = np.clip(x, 0.0, 1.0)
        # PSF update: the same multiplicative rule with the roles exchanged
        conv = _conv_same(x, h)
        full = _conv_same(x[::-1, ::-1], y / np.maximum(conv, eps))
        cy, cx = full.shape[0] // 2, full.shape[1] // 2
        r = s // 2
        h = h * full[cy - r:cy + r + 1, cx - r:cx + r + 1]
        h = np.clip(h, 0.0, None)
        h /= max(h.sum(), eps)
    out = np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)
    return out, h
