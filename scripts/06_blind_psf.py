#!/usr/bin/env python3
"""Estimate one motion PSF per plate by blind Richardson-Lucy, and cache it.

The PSF for every image is estimated from that blurred image alone - the sharp
reference is never read here.  Caching matters because two methods (blind RL and
Wiener with the estimated PSF) share the same estimate, and the estimate is the
expensive part.

Writes results/metrics/psf_estimates.npz  (name -> 15x15 PSF, plus diagnostics)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpenhance import config as C  # noqa: E402
from lpenhance.io_utils import load_gray  # noqa: E402
from lpenhance.kernels import blind_richardson_lucy  # noqa: E402

PSF_SIZE = 15
ITERS = 12
INNER = 6


def main() -> None:
    C.ensure_dirs()
    out = C.METRICS / "psf_estimates.npz"
    store = {}
    if out.exists():
        with np.load(out, allow_pickle=True) as z:
            store = {k: z[k] for k in z.files}
        print(f"resuming: {len([k for k in store if k.startswith('psf:')])} PSFs cached")

    rows = [r for r in csv.DictReader((C.METRICS / "dataset_subset.csv").open(newline=""))]
    for i, r in enumerate(rows, 1):
        key = "psf:" + r["name"]
        if key in store:
            continue
        stem = Path(r["name"]).stem + C.IMAGE_EXT
        b = load_gray(C.GRAY_BLUR / stem)
        _, h = blind_richardson_lucy(b, PSF_SIZE, ITERS, INNER)
        store[key] = h.astype(np.float32)
        if i % 50 == 0:
            np.savez_compressed(out, **store)
            print(f"  {i}/{len(rows)}", flush=True)
    np.savez_compressed(out, **store)
    print(f"PSFs cached -> {out}")


if __name__ == "__main__":
    main()
