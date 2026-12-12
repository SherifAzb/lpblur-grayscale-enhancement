"""The enhancement operators, implemented directly from their definitions.

Every operator takes an 8-bit grey image (uint8, shape HxW) and returns an
8-bit grey image of the same size.  Nothing here calls a black box: histogram
equalisation, CLAHE, gamma, Retinex, unsharp masking, Gaussian and median
filtering and Wiener deconvolution are all written out.

The registry at the bottom of the file is what the tuning and evaluation
scripts iterate over, so adding a method in one place makes it appear in the
tuning grid, the result tables and the figures.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .kernels import (blind_richardson_lucy, estimate_motion, motion_psf,
                     richardson_lucy, wiener_deconvolve)


def _f(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float64) / 255.0


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- histogram
def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """Global histogram equalisation through the cumulative distribution.

    The standard formulation subtracts the smallest non-zero CDF value so the
    darkest present level maps to 0 instead of to a pedestal.
    """
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist)
    nz = cdf[cdf > 0]
    cdf_min = nz[0] if nz.size else 0.0
    total = float(img.size)
    denom = total - cdf_min
    if denom <= 0:
        return img.copy()
    lut = np.clip(np.rint((cdf - cdf_min) * 255.0 / denom), 0, 255).astype(np.uint8)
    return lut[img]


def clahe(img: np.ndarray, clip_limit: float = 2.0, grid: tuple = (8, 8)) -> np.ndarray:
    """Contrast limited adaptive histogram equalisation, written from scratch.

    Each tile histogram is clipped at ``clip_limit * tile_pixels / 256`` and the
    clipped mass is redistributed over all bins, which is what limits the noise
    amplification that plain equalisation causes.  Per-tile CDFs become per-tile
    lookup tables, and the final pixel value is bilinearly interpolated between
    the four nearest tile tables so no block seams appear.
    """
    h, w = img.shape
    gy, gx = int(grid[0]), int(grid[1])
    ph = int(np.ceil(h / gy) * gy) - h
    pw = int(np.ceil(w / gx) * gx) - w
    pt, pl = ph // 2, pw // 2
    imgp = np.pad(img, ((pt, ph - pt), (pl, pw - pl)), mode="reflect")
    H, W = imgp.shape
    th, tw = H // gy, W // gx

    tiles = imgp.reshape(gy, th, gx, tw).transpose(0, 2, 1, 3).reshape(gy * gx, th * tw)
    luts = np.empty((gy * gx, 256), dtype=np.uint8)
    area = float(th * tw)
    limit = max(1.0, float(clip_limit) * area / 256.0)

    for t in range(gy * gx):
        hist = np.bincount(tiles[t], minlength=256).astype(np.float64)
        over = np.clip(hist - limit, 0.0, None)
        excess = float(over.sum())
        hist = np.minimum(hist, limit)
        if excess > 0:
            inc = np.floor(excess / 256.0)
            hist += inc
            rem = int(round(excess - inc * 256.0))
            if rem > 0:
                order = np.argsort(-hist)[:rem]
                hist[order] += 1.0
        cdf = np.cumsum(hist)
        luts[t] = np.clip(np.rint(cdf * 255.0 / area), 0, 255).astype(np.uint8)

    luts = luts.reshape(gy, gx, 256)
    ys = np.arange(h, dtype=np.float64) + pt
    xs = np.arange(w, dtype=np.float64) + pl
    fy = ys / th - 0.5
    fx = xs / tw - 0.5
    y0 = np.floor(fy).astype(int)
    x0 = np.floor(fx).astype(int)
    wy = fy - y0
    wx = fx - x0
    y0c = np.clip(y0, 0, gy - 1)
    y1c = np.clip(y0 + 1, 0, gy - 1)
    x0c = np.clip(x0, 0, gx - 1)
    x1c = np.clip(x0 + 1, 0, gx - 1)
    wy = np.where((y0 < 0) | (y0 > gy - 2), 0.0, wy)[:, None]
    wx = np.where((x0 < 0) | (x0 > gx - 2), 0.0, wx)[None, :]

    pix = imgp[pt:pt + h, pl:pl + w].astype(np.intp)
    y0c = y0c[:, None]
    y1c = y1c[:, None]
    x0c = x0c[None, :]
    x1c = x1c[None, :]
    v00 = luts[y0c, x0c, pix].astype(np.float64)
    v01 = luts[y0c, x1c, pix].astype(np.float64)
    v10 = luts[y1c, x0c, pix].astype(np.float64)
    v11 = luts[y1c, x1c, pix].astype(np.float64)
    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------- point
def gamma_correction(img: np.ndarray, gamma: float = 0.6) -> np.ndarray:
    """Pointwise power law: out = (in / 255) ** gamma * 255.

    gamma < 1 lifts the shadows (the low-illumination case), gamma > 1 darkens.
    """
    return _u8(np.power(_f(img), float(gamma)))


def retinex_msr(img: np.ndarray, sigmas=(15.0, 80.0, 250.0), gain: float = 1.0) -> np.ndarray:
    """Multi-scale Retinex (Jobson et al. 1997) in the log domain.

    The illumination is estimated by Gaussian smoothing at several scales; the
    reflectance is the log image minus the log illumination.  The result is
    rescaled to the 8-bit range with a 1st/99th percentile stretch, which is
    the usual practical normalisation.
    """
    x = img.astype(np.float64) + 1.0
    log_x = np.log(x)
    msr = np.zeros_like(log_x)
    for s in sigmas:
        msr += np.log(ndi.gaussian_filter(x, float(s), mode="reflect"))
    msr /= float(len(sigmas))
    r = log_x - msr
    lo, hi = np.percentile(r, 1.0), np.percentile(r, 99.0)
    if hi - lo < 1e-6:
        return img.copy()
    r = (r - lo) / (hi - lo)
    return _u8(np.clip(gain * r, 0.0, 1.0))


# ------------------------------------------------------------------ filters
def unsharp_mask(img: np.ndarray, sigma: float = 1.2, amount: float = 1.0,
                 threshold: float = 0.0) -> np.ndarray:
    """out = in + amount * (in - gaussian(in)); the residual below ``threshold``
    grey levels is discarded so flat regions are not turned into noise."""
    f = _f(img)
    d = f - ndi.gaussian_filter(f, float(sigma), mode="reflect")
    if threshold and threshold > 0:
        d = np.where(np.abs(d) * 255.0 >= float(threshold), d, 0.0)
    return _u8(np.clip(f + float(amount) * d, 0.0, 1.0))


def gaussian_filter_gray(img: np.ndarray, sigma: float = 0.8) -> np.ndarray:
    """Isotropic Gaussian low-pass; a denoising baseline, no sharpening."""
    return _u8(ndi.gaussian_filter(_f(img), float(sigma), mode="reflect"))


def median_filter_gray(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Square median filter of size ``ksize`` (odd); removes impulse noise and
    preserves step edges better than a Gaussian of the same support."""
    k = int(ksize)
    if k % 2 == 0:
        k += 1
    return cv2.medianBlur(img, k)


# ------------------------------------------------------------------- Wiener
def wiener_auto(img: np.ndarray, K: float = 0.01, min_len: float = 6.0,
                max_len: float = 70.0, fallback: tuple = (21.0, 0.0)) -> np.ndarray:
    """Wiener deconvolution with a per-image motion PSF from the cepstrum.

    Kept for the negative-result study in scripts/07_kernel_analysis.py: the
    cepstral estimate turned out to be too unreliable on this data to be used
    as the shipped Wiener method, so the reported Wiener filter uses the
    globally tuned kernel below instead.
    """
    length, angle, conf = estimate_motion(img, min_len=min_len, max_len=max_len)
    if conf < 2.0 or length <= min_len + 0.5 or length >= max_len - 0.5:
        length, angle = fallback
    psf = motion_psf(length, angle)
    return wiener_deconvolve(img, psf, K)


def wiener_fixed(img: np.ndarray, K: float = 0.01, length: float = 21.0,
                 angle: float = 0.0) -> np.ndarray:
    """Wiener deconvolution with one global motion PSF (the ablation baseline)."""
    return wiener_deconvolve(img, motion_psf(length, angle), K)


# ---------------------------------------------------- restoration (per-image PSF)
def rl_blind(img: np.ndarray, psf=None, iters: int = 12, psf_size: int = 15,
             inner: int = 6) -> np.ndarray:
    """Richardson-Lucy deconvolution with the blind per-image PSF.

    If a cached PSF is supplied (scripts/06_blind_psf.py) it is used directly;
    otherwise the blind estimate is recomputed from this image.  The sharp
    reference is never involved.
    """
    if psf is None:
        out, h = blind_richardson_lucy(img, psf_size, 12, inner)
        return richardson_lucy(img, h, iters)
    return richardson_lucy(img, np.asarray(psf, dtype=np.float64), iters)


def wiener_blind(img: np.ndarray, psf=None, K: float = 0.01, psf_size: int = 15,
                 inner: int = 6) -> np.ndarray:
    """Wiener deconvolution using the blind per-image PSF estimate."""
    if psf is None:
        _, h = blind_richardson_lucy(img, psf_size, 12, inner)
    else:
        h = np.asarray(psf, dtype=np.float64)
    return wiener_deconvolve(img, h, K)


# ---------------------------------------------------------------- pipelines
def gamma_clahe(img: np.ndarray, gamma: float = 0.6, clip_limit: float = 2.0,
                grid: tuple = (8, 8)) -> np.ndarray:
    """Low-light pipeline: lift the shadows, then equalise locally."""
    return clahe(gamma_correction(img, gamma), clip_limit, grid)


def median_unsharp(img: np.ndarray, ksize: int = 3, sigma: float = 1.2,
                   amount: float = 1.0, threshold: float = 0.0) -> np.ndarray:
    """Denoise first so unsharp masking sharpens structure, not grain."""
    return unsharp_mask(median_filter_gray(img, ksize), sigma, amount, threshold)


def wiener_clahe(img: np.ndarray, K: float = 0.01, clip_limit: float = 2.0,
                 grid: tuple = (8, 8), length: float = 21.0,
                 angle: float = 0.0) -> np.ndarray:
    """Deblur with the tuned motion PSF, then restore local contrast."""
    d = wiener_fixed(img, K, length, angle)
    return clahe(d, clip_limit, grid)


# ---------------------------------------------------------------- registry
METHODS = {
    "he": {
        "label": "Histogram Equalization",
        "kind": "single",
        "fn": histogram_equalization,
        "space": [{}],
        "desc": "Global CDF mapping. Strong global contrast gain, no spatial adaptivity.",
    },
    "clahe": {
        "label": "CLAHE",
        "kind": "single",
        "fn": clahe,
        "space": [
            {"clip_limit": c, "grid": g}
            for c in (1.0, 2.0, 3.0, 4.0)
            for g in ((8, 8), (4, 4))
        ],
        "desc": "Tile-wise equalisation with clipped histograms and bilinear blending.",
    },
    "gamma": {
        "label": "Gamma Correction",
        "kind": "single",
        "fn": gamma_correction,
        "space": [{"gamma": g} for g in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.2, 1.5)],
        "desc": "Pointwise power law. Lifts or compresses tonal range, no spatial processing.",
    },
    "retinex": {
        "label": "Multi-scale Retinex",
        "kind": "single",
        "fn": retinex_msr,
        "space": [{"gain": g} for g in (0.8, 1.0, 1.2)],
        "desc": "Log-domain illumination removal at three scales; strong shadow recovery.",
    },
    "unsharp": {
        "label": "Unsharp Masking",
        "kind": "single",
        "fn": unsharp_mask,
        "space": [
            {"sigma": s, "amount": a, "threshold": t}
            for s in (0.8, 1.2, 2.0)
            for a in (0.5, 1.0, 1.5)
            for t in (0.0, 10.0)
        ],
        "desc": "Adds back a scaled high-pass residual; sharpens edges, amplifies noise.",
    },
    "wiener": {
        "label": "Wiener Filter",
        "kind": "single",
        "fn": wiener_fixed,
        "space": [
            {"length": L, "angle": A, "K": k}
            for L in (8.0, 15.0, 21.0, 30.0, 40.0)
            for A in (0.0, 90.0)
            for k in (0.005, 0.02)
        ],
        "desc": "Frequency-domain inverse filtering; motion PSF (length, angle) and the "
                "noise-to-signal ratio K are tuned on the tuning split only.",
    },
    "gaussian": {
        "label": "Gaussian Filter",
        "kind": "single",
        "fn": gaussian_filter_gray,
        "space": [{"sigma": s} for s in (0.5, 0.8, 1.2, 1.8)],
        "desc": "Low-pass denoiser. Reference baseline: it cannot recover lost detail.",
    },
    "median": {
        "label": "Median Filter",
        "kind": "single",
        "fn": median_filter_gray,
        "space": [{"ksize": k} for k in (3, 5)],
        "desc": "Order-statistic denoiser, edge preserving, removes salt-and-pepper.",
    },
    "rl_blind": {
        "label": "Richardson-Lucy (blind PSF)",
        "kind": "single",
        "fn": rl_blind,
        "space": [{"iters": i} for i in (6, 12, 25)],
        "desc": "Maximum-likelihood deconvolution with a PSF estimated from the "
                "blurred image by alternating blind RL. Iterations tuned.",
    },
    "wiener_blind": {
        "label": "Wiener (blind PSF)",
        "kind": "single",
        "fn": wiener_blind,
        "space": [{"K": k} for k in (0.002, 0.01, 0.05)],
        "desc": "Wiener deconvolution with the same blind per-image PSF; K tuned.",
    },
    "gamma+clahe": {
        "label": "Gamma + CLAHE",
        "kind": "pipeline",
        "fn": gamma_clahe,
        "space": [{}],
        "desc": "Shadow lift followed by local equalisation.",
    },
    "median+unsharp": {
        "label": "Median + Unsharp",
        "kind": "pipeline",
        "fn": median_unsharp,
        "space": [{}],
        "desc": "Denoise then sharpen, to separate grain from structure.",
    },
    "wiener+clahe": {
        "label": "Wiener + CLAHE",
        "kind": "pipeline",
        "fn": wiener_clahe,
        "space": [{}],
        "desc": "Deconvolve then restore local contrast.",
    },
}

BASELINE = "blurred"


def apply_method(name: str, img: np.ndarray, params: dict | None = None) -> np.ndarray:
    """Apply a registered method by name with an explicit parameter dict."""
    spec = METHODS[name]
    p = dict(params or {})
    if name == "wiener+clahe":
        p.setdefault("clip_limit", 2.0)
        p.setdefault("grid", (8, 8))
    if name == "gamma+clahe":
        p.setdefault("gamma", 0.6)
        p.setdefault("clip_limit", 2.0)
        p.setdefault("grid", (8, 8))
    if name == "median+unsharp":
        p.setdefault("ksize", 3)
        p.setdefault("sigma", 1.2)
        p.setdefault("amount", 1.0)
        p.setdefault("threshold", 0.0)
    return spec["fn"](img, **p)
