"""Sanity checks that the hand-written operators agree with reference libraries.

Run with:  python3 tests/test_units.py
These are correctness checks, not experiments; they are what justifies trusting
the numbers in the report.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage import metrics as skm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpenhance import metrics as lm                      # noqa: E402
from lpenhance.io_utils import load_gray                  # noqa: E402
from lpenhance.kernels import estimate_motion, motion_psf, wiener_deconvolve  # noqa: E402
from lpenhance.methods import clahe, histogram_equalization  # noqa: E402

import cv2  # noqa: E402

DATA = Path("/downloads/lpblur_raw/LPBlur")
rng = np.random.default_rng(0)


def _pair(i=0):
    names = sorted(p.name for p in (DATA / "blur").glob("*.jpg"))[:50]
    n = names[i]
    return load_gray(DATA / "blur" / n), load_gray(DATA / "sharp" / n)


def test_ssim_matches_skimage():
    worst = 0.0
    for i in range(5):
        b, s = _pair(i * 7)
        a = lm.ssim(s, b)
        c = skm.structural_similarity(s, b, data_range=255)
        worst = max(worst, abs(a - c))
        x = (rng.random((64, 64)) * 255).astype(np.uint8)
        y = np.clip(x.astype(int) + rng.integers(-20, 20, x.shape), 0, 255).astype(np.uint8)
        worst = max(worst, abs(lm.ssim(x, y) - skm.structural_similarity(x, y, data_range=255)))
    print(f"  SSIM vs scikit-image: max abs difference = {worst:.3e}")
    assert worst < 1e-6


def test_psnr_mse_definitions():
    x = (rng.random((32, 32)) * 255).astype(np.uint8)
    y = (rng.random((32, 32)) * 255).astype(np.uint8)
    e = np.mean((x.astype(float) - y.astype(float)) ** 2)
    assert abs(lm.mse(x, y) - e) < 1e-9
    assert abs(lm.psnr(x, y) - 10 * np.log10(255 ** 2 / e)) < 1e-9
    assert lm.psnr(x, x) == float("inf")
    print("  PSNR/MSE match the textbook definitions")


def test_clahe_against_opencv():
    b, _ = _pair(3)
    mine = clahe(b, clip_limit=2.0, grid=(8, 8))
    ref = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(b)
    diff = np.abs(mine.astype(float) - ref.astype(float))
    corr = np.corrcoef(mine.ravel(), ref.ravel())[0, 1]
    print(f"  CLAHE vs OpenCV: mean abs diff = {diff.mean():.2f} grey levels, "
          f"max = {diff.max():.0f}, correlation = {corr:.4f}")
    assert corr > 0.97


def test_hist_eq_is_monotone_and_spans_range():
    b, _ = _pair(1)
    out = histogram_equalization(b)
    assert out.min() == 0 and out.max() >= 250
    order = np.argsort(b.ravel(), kind="stable")
    assert np.all(np.diff(out.ravel()[order].astype(int)) >= 0)
    print("  Histogram equalisation is monotone and spans the full range")


def test_cepstrum_recovers_synthetic_blur():
    _, s = _pair(5)
    print("  synthetic motion-blur recovery (true length / estimated length, angle):")
    ok = 0
    for true_len, true_ang in ((15, 0), (25, 30), (35, 90), (25, 135)):
        k = motion_psf(true_len, true_ang)
        blurred = ndi.convolve(s.astype(float), k, mode="reflect")
        blurred = np.clip(blurred, 0, 255).astype(np.uint8)
        L, A, conf = estimate_motion(blurred)
        da = min(abs(A - true_ang), 180 - abs(A - true_ang))
        good = abs(L - true_len) <= max(3, 0.25 * true_len) and da <= 12
        ok += good
        print(f"    len {true_len:2d} ang {true_ang:3d} -> len {L:5.1f} ang {A:7.1f} "
              f"conf {conf:5.2f}  {'ok' if good else 'off'}")
    assert ok >= 2


def test_wiener_reduces_error_on_synthetic_blur():
    _, s = _pair(2)
    k = motion_psf(15, 0)
    blurred = np.clip(ndi.convolve(s.astype(float), k, mode="reflect"), 0, 255).astype(np.uint8)
    restored = wiener_deconvolve(blurred, k, K=1e-3)
    before, after = lm.psnr(s, blurred), lm.psnr(s, restored)
    print(f"  Wiener on known PSF: PSNR {before:.2f} -> {after:.2f} dB")
    assert after > before


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(f"[{t.__name__}]")
        t()
    print(f"\n{len(tests)} checks passed")
