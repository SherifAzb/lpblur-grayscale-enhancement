#!/usr/bin/env python3
"""Supplementary metric: PSNR after the best global tone match.

PSNR and SSIM are not invariant to a change of brightness or contrast, and most
enhancement methods change exactly those.  To separate "this method changed the
tone" from "this method destroyed structure", each enhanced image is mapped onto
the reference with the least-squares affine intensity fit

    ref ~ alpha * est + beta

and the PSNR of that remapped image is reported.  alpha and beta are fitted per
image per method; no parameter of any enhancement method is touched here.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpenhance import config as C  # noqa: E402
from lpenhance.io_utils import load_gray  # noqa: E402
from lpenhance.methods import METHODS, apply_method  # noqa: E402
from lpenhance.metrics import psnr  # noqa: E402

FIELDS = ["name", "method", "psnr_affine", "alpha", "beta"]


def affine_psnr(ref: np.ndarray, est: np.ndarray) -> tuple:
    x = est.astype(np.float64).ravel()
    y = ref.astype(np.float64).ravel()
    vx = x.var()
    if vx < 1e-9:
        return psnr(ref, est), 1.0, float(y.mean() - x.mean())
    alpha = float(np.cov(x, y, bias=True)[0, 1] / vx)
    beta = float(y.mean() - alpha * x.mean())
    mapped = np.clip(alpha * est.astype(np.float64) + beta, 0, 255)
    return psnr(ref, mapped.astype(np.uint8)), alpha, beta


def main() -> None:
    params = json.loads((C.CONFIGS / "params.json").read_text())["params"]
    psfs = {}
    if (C.METRICS / "psf_estimates.npz").exists():
        with np.load(C.METRICS / "psf_estimates.npz", allow_pickle=True) as z:
            psfs = {k[4:]: z[k] for k in z.files if k.startswith("psf:")}
    rows = [r for r in csv.DictReader((C.METRICS / "dataset_subset.csv").open(newline=""))
            if r["split"] == "test"]
    out = C.METRICS / "tone_robust.csv"
    done = set()
    if out.exists():
        with out.open(newline="") as fh:
            done = {(r["name"], r["method"]) for r in csv.DictReader(fh)}
        print(f"resuming: {len(done)} rows", flush=True)
    methods = [("blurred", None)] + [(m, params[m]) for m in METHODS]
    new = not out.exists()
    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, r in enumerate(rows, 1):
            if all((r["name"], m) in done for m, _ in methods):
                continue
            stem = Path(r["name"]).stem + C.IMAGE_EXT
            b = load_gray(C.GRAY_BLUR / stem)
            s = load_gray(C.GRAY_SHARP / stem)
            for m, p in methods:
                if (r["name"], m) in done:
                    continue
                if m == "blurred":
                    o = b
                else:
                    pp = dict(p)
                    if m in ("rl_blind", "wiener_blind"):
                        pp["psf"] = psfs.get(r["name"])
                    o = apply_method(m, b, pp)
                pa, a, be = affine_psnr(s, o)
                w.writerow({"name": r["name"], "method": m, "psnr_affine": pa,
                            "alpha": a, "beta": be})
            if i % 50 == 0:
                fh.flush()
                print(f"  {i}/{len(rows)}", flush=True)
    print("->", out)


if __name__ == "__main__":
    main()
