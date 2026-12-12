#!/usr/bin/env python3
"""Apply every frozen method to the test split and score it against the sharp reference.

Writes one row per (image, method) to results/metrics/test_metrics.csv, plus the
blurred baseline and the sharp reference itself.  Resumable.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpenhance import config as C  # noqa: E402
from lpenhance.io_utils import load_gray, save_gray  # noqa: E402
from lpenhance.methods import METHODS, apply_method  # noqa: E402
from lpenhance.metrics import gradient_energy, mae, mse, psnr, ssim  # noqa: E402

FIELDS = ["name", "method", "psnr", "ssim", "mse", "mae", "grad_energy", "runtime_ms"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    C.ensure_dirs()
    params = json.loads((C.CONFIGS / "params.json").read_text())["params"]
    rows = [r for r in csv.DictReader((C.METRICS / "dataset_subset.csv").open(newline=""))
            if r["split"] == "test"]
    if args.limit:
        rows = rows[: args.limit]

    out = C.METRICS / "test_metrics.csv"
    done = set()
    if out.exists():
        with out.open(newline="") as fh:
            for r in csv.DictReader(fh):
                done.add((r["name"], r["method"]))
        print(f"resuming: {len(done)} rows already computed")

    psfs = {}
    psf_path = C.METRICS / "psf_estimates.npz"
    if psf_path.exists():
        with np.load(psf_path, allow_pickle=True) as z:
            psfs = {k[4:]: z[k] for k in z.files if k.startswith("psf:")}
    PSF_NEEDED = ("rl_blind", "wiener_blind")
    methods = [("blurred", None)] + [(m, params[m]) for m in METHODS]
    new_file = not out.exists()
    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, r in enumerate(rows, 1):
            stem = Path(r["name"]).stem + C.IMAGE_EXT
            b = load_gray(C.GRAY_BLUR / stem)
            s = load_gray(C.GRAY_SHARP / stem)
            for method, p in methods:
                if (r["name"], method) in done:
                    continue
                t0 = time.perf_counter()
                if method == "blurred":
                    o = b
                else:
                    pp = dict(p)
                    if method in PSF_NEEDED:
                        pp["psf"] = psfs.get(r["name"])
                    o = apply_method(method, b, pp)
                dt = (time.perf_counter() - t0) * 1000.0
                w.writerow({
                    "name": r["name"], "method": method,
                    "psnr": psnr(s, o), "ssim": ssim(s, o), "mse": mse(s, o),
                    "mae": mae(s, o), "grad_energy": gradient_energy(o),
                    "runtime_ms": round(dt, 3),
                })
            if i % 50 == 0:
                fh.flush()
                print(f"  {i}/{len(rows)}", flush=True)
    print(f"metrics -> {out}")


if __name__ == "__main__":
    main()
