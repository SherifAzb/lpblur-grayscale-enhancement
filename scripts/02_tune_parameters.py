#!/usr/bin/env python3
"""Choose every method's parameters on the TUNING split only, then freeze them.

The assignment forbids tuning on the test images.  This script therefore only
ever reads the 100 pairs marked ``split == tuning``.  For each method it walks
the parameter grid declared in ``lpenhance.methods.METHODS``, scores every
combination by mean SSIM against the sharp reference (the metric that best
reflects structural fidelity), and writes the winner to configs/params.json.

The full grid - including the losers - is written to
results/metrics/tuning_grid.csv so the choice is auditable.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpenhance import config as C  # noqa: E402
from lpenhance.io_utils import load_gray  # noqa: E402
from lpenhance.methods import METHODS, apply_method  # noqa: E402
from lpenhance.metrics import psnr, ssim  # noqa: E402


def load_split(split: str):
    rows = [r for r in csv.DictReader((C.METRICS / "dataset_subset.csv").open(newline=""))
            if r["split"] == split]
    out = []
    for r in rows:
        stem = Path(r["name"]).stem + C.IMAGE_EXT
        out.append((stem, load_gray(C.GRAY_BLUR / stem), load_gray(C.GRAY_SHARP / stem)))
    return out


PSF_NEEDED = ("rl_blind", "wiener_blind")


def load_psfs() -> dict:
    import numpy as np
    path = C.METRICS / "psf_estimates.npz"
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=True) as z:
        return {k[4:]: z[k] for k in z.files if k.startswith("psf:")}


def score(method: str, params: dict, data, psfs=None) -> tuple:
    ssims, psnrs = [], []
    for key, b, s in data:
        p = dict(params)
        if method in PSF_NEEDED:
            p["psf"] = (psfs or {}).get(key)
        o = apply_method(method, b, p)
        ssims.append(ssim(s, o))
        psnrs.append(psnr(s, o))
    return float(np.mean(ssims)), float(np.mean(psnrs))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma separated method names")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None

    C.ensure_dirs()
    data = load_split("tuning")
    psfs = load_psfs()
    print(f"tuning split: {len(data)} pairs, {len(psfs)} cached PSFs", flush=True)
    grid_rows = []
    best = {}
    partial_path = C.CONFIGS / "params_partial.json"
    if partial_path.exists():
        best = json.loads(partial_path.read_text())
        grid_rows = [dict(r) for r in csv.DictReader((C.METRICS / "tuning_grid.csv").open(newline=""))] \
            if (C.METRICS / "tuning_grid.csv").exists() else []
    for name, spec in METHODS.items():
        if name in ("gamma+clahe", "median+unsharp", "wiener+clahe"):
            continue  # built from the tuned components below
        if only is not None and name not in only:
            continue
        if name in best:
            print(f"  {name:14s} already tuned: {best[name]}", flush=True)
            continue
        t0 = time.time()
        results = []
        if name in PSF_NEEDED and not psfs:
            print(f"  {name:14s} skipped: no cached PSFs (run scripts/06_blind_psf.py)", flush=True)
            continue
        for params in spec["space"]:
            sm, pm = score(name, params, data, psfs)
            results.append((sm, pm, params))
            grid_rows.append({"method": name, "params": json.dumps(params),
                              "mean_ssim": sm, "mean_psnr": pm})
        results.sort(key=lambda r: r[0], reverse=True)
        best[name] = results[0][2]
        print(f"  {name:14s} best SSIM {results[0][0]:.4f} with {results[0][2]} "
              f"({time.time()-t0:.1f}s, {len(results)} combos)", flush=True)
        with (C.METRICS / "tuning_grid.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["method", "params", "mean_ssim", "mean_psnr"])
            w.writeheader(); w.writerows(grid_rows)
        partial_path.write_text(json.dumps(best, indent=2))

    need = [m for m in METHODS if m not in ("gamma+clahe", "median+unsharp", "wiener+clahe")]
    if any(m not in best for m in need):
        print("components still missing:", [m for m in need if m not in best], flush=True)
        return

    # Pipelines reuse the components chosen above.
    best["gamma+clahe"] = {"gamma": best["gamma"]["gamma"],
                           "clip_limit": best["clahe"]["clip_limit"],
                           "grid": best["clahe"]["grid"]}
    best["median+unsharp"] = {"ksize": best["median"]["ksize"],
                              "sigma": best["unsharp"]["sigma"],
                              "amount": best["unsharp"]["amount"],
                              "threshold": best["unsharp"]["threshold"]}
    best["wiener+clahe"] = {"K": best["wiener"]["K"],
                            "length": best["wiener"]["length"],
                            "angle": best["wiener"]["angle"],
                            "clip_limit": best["clahe"]["clip_limit"],
                            "grid": best["clahe"]["grid"]}

    # Score the three pipelines on the same tuning split for the record.
    for name in ("gamma+clahe", "median+unsharp", "wiener+clahe"):
        sm, pm = score(name, best[name], data, psfs)
        grid_rows.append({"method": name, "params": json.dumps(best[name]),
                          "mean_ssim": sm, "mean_psnr": pm})
        print(f"  {name:14s} pipeline SSIM {sm:.4f}")

    with (C.METRICS / "tuning_grid.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "params", "mean_ssim", "mean_psnr"])
        w.writeheader()
        w.writerows(grid_rows)

    payload = {"_meta": {
        "tuned_on": "the 100-pair tuning split only (results/metrics/dataset_subset.csv, split=tuning)",
        "objective": "mean SSIM against the sharp reference",
        "grid_file": "results/metrics/tuning_grid.csv",
        "split_seed": C.SPLIT_SEED,
    }, "params": best}
    (C.CONFIGS / "params.json").write_text(json.dumps(payload, indent=2))
    print(f"frozen parameters -> {C.CONFIGS / 'params.json'}")


if __name__ == "__main__":
    main()
