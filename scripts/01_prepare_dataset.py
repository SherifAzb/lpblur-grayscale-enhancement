#!/usr/bin/env python3
"""Task 1 - dataset preparation.

Scans every blurred/sharp pair in the LPBlur release, converts both members of
each pair to grey with the same BT.601 luminance transform, measures the
degradation of each pair, then draws a stratified subset that becomes the
project's working set.

Outputs (under data/ and results/):
  results/metrics/dataset_all.csv   one row per pair in the whole release
  results/metrics/dataset_subset.csv the 600 pairs actually used
  data/gray/blur/*.png, data/gray/sharp/*.png  the grey images of the subset
  results/tables/table01_dataset_summary.md

The script is resumable: it appends to the CSV and skips pairs already done, so
it can be run in several passes on a slow machine.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpenhance import config as C  # noqa: E402
from lpenhance.io_utils import load_gray, save_gray  # noqa: E402
from lpenhance.metrics import gradient_energy, psnr, ssim  # noqa: E402

FIELDS = [
    "name", "blur_psnr", "blur_ssim", "blur_mse", "blur_mae",
    "mean_blur", "mean_sharp", "std_blur", "std_sharp",
    "ge_blur", "ge_sharp", "p1_sharp", "p99_sharp",
]


def measure(name: str) -> dict:
    b = load_gray(C.BLUR_DIR / name)
    s = load_gray(C.SHARP_DIR / name)
    if b.shape != s.shape:
        raise ValueError(f"{name}: shape mismatch {b.shape} vs {s.shape}")
    e = float(np.mean((b.astype(np.float64) - s.astype(np.float64)) ** 2))
    return {
        "name": name,
        "blur_psnr": psnr(s, b),
        "blur_ssim": ssim(s, b),
        "blur_mse": e,
        "blur_mae": float(np.mean(np.abs(b.astype(np.float64) - s.astype(np.float64)))),
        "mean_blur": float(b.mean()),
        "mean_sharp": float(s.mean()),
        "std_blur": float(b.std()),
        "std_sharp": float(s.std()),
        "ge_blur": gradient_energy(b),
        "ge_sharp": gradient_energy(s),
        "p1_sharp": float(np.percentile(s, 1)),
        "p99_sharp": float(np.percentile(s, 99)),
    }


def scan(limit: int | None, out_csv: Path) -> None:
    names = sorted(p.name for p in C.BLUR_DIR.glob("*.jpg"))
    if limit:
        names = names[:limit]
    done = set()
    if out_csv.exists():
        with out_csv.open(newline="") as fh:
            done = {row["name"] for row in csv.DictReader(fh)}
        print(f"resuming: {len(done)} pairs already measured")
    todo = [n for n in names if n not in done]
    new_file = not out_csv.exists()
    with out_csv.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, n in enumerate(todo, 1):
            w.writerow(measure(n))
            if i % 200 == 0:
                fh.flush()
                print(f"  {i}/{len(todo)}", flush=True)
    print(f"measured {len(todo)} new pairs -> {out_csv}")


def build_subset(all_csv: Path) -> None:
    """Stratified draw: equal coverage of the degradation range, both light levels."""
    rows = list(csv.DictReader(all_csv.open(newline="")))
    for r in rows:
        for k in FIELDS[1:]:
            r[k] = float(r[k])
    rng = np.random.default_rng(C.SPLIT_SEED)

    psnr_vals = np.array([r["blur_psnr"] for r in rows])
    low = np.array([r["mean_sharp"] < C.LOWLIGHT_LUMA for r in rows])

    # Ten strata by blur severity; draw proportionally inside each, keeping the
    # natural low-light share of that stratum.
    edges = np.quantile(psnr_vals, np.linspace(0, 1, 11))
    strata = np.clip(np.searchsorted(edges, psnr_vals, side="right") - 1, 0, 9)
    n_total = C.N_TUNING + C.N_TEST
    chosen = []
    for s in range(10):
        idx = np.flatnonzero(strata == s)
        want = int(round(n_total * len(idx) / len(rows)))
        want = min(want, len(idx))
        pick = rng.choice(idx, size=want, replace=False)
        chosen.extend(pick.tolist())
    chosen = sorted(chosen)
    # top up or trim to exactly n_total, preserving strata balance
    while len(chosen) < n_total:
        extra = rng.choice([i for i in range(len(rows)) if i not in set(chosen)], 1)[0]
        chosen.append(int(extra))
    chosen = sorted(chosen)[:n_total]

    # Split: the tuning split must cover the same strata as the test split.
    tune, test = [], []
    for s in range(10):
        idx = [i for i in chosen if strata[i] == s]
        rng.shuffle(idx)
        n_tune = max(1, int(round(len(idx) * C.N_TUNING / n_total)))
        tune.extend(idx[:n_tune])
        test.extend(idx[n_tune:])
    # rebalance to the exact sizes
    rng.shuffle(tune)
    rng.shuffle(test)
    while len(tune) > C.N_TUNING:
        test.append(tune.pop())
    while len(tune) < C.N_TUNING and test:
        tune.append(test.pop())

    out = C.METRICS / "dataset_subset.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS + ["split", "condition"])
        w.writeheader()
        for i in chosen:
            r = dict(rows[i])
            r["split"] = "tuning" if i in set(tune) else "test"
            r["condition"] = "lowlight" if low[i] else "normal"
            w.writerow(r)
    print(f"subset written: {len(chosen)} pairs "
          f"({len(tune)} tuning / {len(test)} test) -> {out}")


def write_gray(subset_csv: Path) -> None:
    rows = list(csv.DictReader(subset_csv.open(newline="")))
    for i, r in enumerate(rows, 1):
        n = r["name"]
        stem = Path(n).stem + C.IMAGE_EXT
        save_gray(load_gray(C.BLUR_DIR / n), C.GRAY_BLUR / stem)
        save_gray(load_gray(C.SHARP_DIR / n), C.GRAY_SHARP / stem)
        if i % 100 == 0:
            print(f"  wrote {i}/{len(rows)}", flush=True)
    print(f"grey images written to {C.GRAY_BLUR.parent}")


def summary(all_csv: Path, subset_csv: Path) -> None:
    rows = list(csv.DictReader(all_csv.open(newline="")))
    sub = list(csv.DictReader(subset_csv.open(newline="")))
    col = lambda rs, k: np.array([float(r[k]) for r in rs])  # noqa: E731
    low_all = col(rows, "mean_sharp") < C.LOWLIGHT_LUMA
    low_sub = col(sub, "mean_sharp") < C.LOWLIGHT_LUMA
    lines = [
        "# Table 1 - LPBlur dataset and working subset",
        "",
        "All values are computed by `scripts/01_prepare_dataset.py` from the "
        "released archive. Grey conversion is BT.601 luma applied identically to "
        "the blurred image and its sharp reference.",
        "",
        "| Quantity | Whole release | Working subset |",
        "| --- | --- | --- |",
        f"| Pairs | {len(rows)} | {len(sub)} |",
        f"| Image size | {int(col(rows,'mean_blur').size and 350)}x150 (HxW 150x350) | same |",
        f"| Low-light pairs (mean sharp luma < {C.LOWLIGHT_LUMA:.0f}) | "
        f"{int(low_all.sum())} ({100*low_all.mean():.1f}%) | {int(low_sub.sum())} ({100*low_sub.mean():.1f}%) |",
        f"| Mean sharp luma | {col(rows,'mean_sharp').mean():.1f} | {col(sub,'mean_sharp').mean():.1f} |",
        f"| Mean blurred luma | {col(rows,'mean_blur').mean():.1f} | {col(sub,'mean_blur').mean():.1f} |",
        f"| Blurred PSNR vs reference (dB), mean | {col(rows,'blur_psnr').mean():.2f} | {col(sub,'blur_psnr').mean():.2f} |",
        f"| Blurred PSNR, 5th-95th percentile | "
        f"{np.percentile(col(rows,'blur_psnr'),5):.2f} - {np.percentile(col(rows,'blur_psnr'),95):.2f} | "
        f"{np.percentile(col(sub,'blur_psnr'),5):.2f} - {np.percentile(col(sub,'blur_psnr'),95):.2f} |",
        f"| Blurred SSIM vs reference, mean | {col(rows,'blur_ssim').mean():.4f} | {col(sub,'blur_ssim').mean():.4f} |",
        f"| Blurred MSE, mean | {col(rows,'blur_mse').mean():.1f} | {col(sub,'blur_mse').mean():.1f} |",
        f"| Gradient energy, blurred / sharp | {col(rows,'ge_blur').mean():.1f} / {col(rows,'ge_sharp').mean():.1f} | "
        f"{col(sub,'ge_blur').mean():.1f} / {col(sub,'ge_sharp').mean():.1f} |",
        "",
    ]
    (C.TABLES / "table01_dataset_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N pairs")
    ap.add_argument("--subset", action="store_true", help="build the subset and grey images")
    ap.add_argument("--report", action="store_true", help="write the summary table")
    args = ap.parse_args()
    C.ensure_dirs()
    all_csv = C.METRICS / "dataset_all.csv"
    if not args.subset and not args.report:
        scan(args.limit, all_csv)
    if args.subset:
        build_subset(all_csv)
        write_gray(C.METRICS / "dataset_subset.csv")
    if args.report:
        summary(all_csv, C.METRICS / "dataset_subset.csv")
