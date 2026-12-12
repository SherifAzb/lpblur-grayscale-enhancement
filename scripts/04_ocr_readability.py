#!/usr/bin/env python3
"""Task 4 (additional) - does enhancement actually make the plate readable?

Runs tesseract on the blurred image, on every enhanced version and on the sharp
reference, then scores each version against the reference's OCR string:
character error rate (Levenshtein / reference length) and exact match.

Resumable; the OCR string for every (image, method) is cached in
results/metrics/ocr_text.csv so the scoring step can be re-run for free.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpenhance import config as C  # noqa: E402
from lpenhance.io_utils import load_gray  # noqa: E402
from lpenhance.methods import METHODS, apply_method  # noqa: E402
from lpenhance.metrics import levenshtein  # noqa: E402
from lpenhance.ocr import ocr_plate  # noqa: E402

MIN_REF_CHARS = 4


def pick_images(n: int) -> list:
    rows = [r for r in csv.DictReader((C.METRICS / "dataset_subset.csv").open(newline=""))
            if r["split"] == "test"]
    rows.sort(key=lambda r: float(r["blur_psnr"]))
    rng = np.random.default_rng(C.SPLIT_SEED + 1)
    # stratified by degradation decile, same construction as the main subset
    out = []
    per = max(1, n // 10)
    for s in range(10):
        lo, hi = s * len(rows) // 10, (s + 1) * len(rows) // 10
        block = rows[lo:hi]
        take = min(per, len(block))
        idx = rng.choice(len(block), size=take, replace=False)
        out.extend(block[i] for i in idx)
    return out[:n]


def collect(n: int) -> None:
    rows = pick_images(n)
    with (C.METRICS / "ocr_subset.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["name", "split", "condition", "blur_psnr"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    params = json.loads((C.CONFIGS / "params.json").read_text())["params"]
    OCR_METHODS = ["gamma", "clahe", "he", "median", "wiener", "rl_blind", "wiener_blind"]
    methods = [("sharp", None), ("blurred", None)] + [(m, params[m]) for m in OCR_METHODS]

    out = C.METRICS / "ocr_text.csv"
    done = set()
    if out.exists():
        with out.open(newline="") as fh:
            done = {(r["name"], r["method"]) for r in csv.DictReader(fh)}
        print(f"resuming: {len(done)} rows", flush=True)
    new = not out.exists()
    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["name", "method", "text", "n_chars", "conf"])
        if new:
            w.writeheader()
        for i, r in enumerate(rows, 1):
            stem = Path(r["name"]).stem + C.IMAGE_EXT
            b = load_gray(C.GRAY_BLUR / stem)
            for method, p in methods:
                if (r["name"], method) in done:
                    continue
                if method == "sharp":
                    img = load_gray(C.GRAY_SHARP / stem)
                elif method == "blurred":
                    img = b
                else:
                    img = apply_method(method, b, p)
                text, conf = ocr_plate(img)
                w.writerow({"name": r["name"], "method": method, "text": text,
                            "n_chars": len(text), "conf": round(conf, 2)})
            if i % 25 == 0:
                fh.flush()
                print(f"  {i}/{len(rows)}", flush=True)
    print("ocr text ->", out)


def score() -> None:
    txt = {}
    for r in csv.DictReader((C.METRICS / "ocr_text.csv").open(newline="")):
        txt[(r["name"], r["method"])] = r
    sub = list(csv.DictReader((C.METRICS / "ocr_subset.csv").open(newline="")))
    names = [r["name"] for r in sub]
    cond = {r["name"]: r["condition"] for r in sub}
    methods = ["blurred", "gamma", "clahe", "he", "median", "wiener", "rl_blind", "wiener_blind"]
    rows = []
    for m in methods:
        cers, exact, nch, confs, used = [], 0, [], [], 0
        for n in names:
            ref = txt.get((n, "sharp"), {}).get("text", "")
            got = txt.get((n, m), {}).get("text", "")
            if len(ref) < MIN_REF_CHARS:
                continue
            used += 1
            cers.append(levenshtein(ref, got) / max(1, len(ref)))
            exact += int(ref == got)
            nch.append(len(got))
            confs.append(float(txt.get((n, m), {}).get("conf", 0) or 0))
        rows.append({"method": m, "n": used, "cer": float(np.mean(cers)) if cers else float("nan"),
                     "exact": exact / used if used else float("nan"),
                     "chars": float(np.mean(nch)) if nch else float("nan"),
                     "conf": float(np.mean(confs)) if confs else float("nan")})
        print(f"  {m:14s} n={used:3d} CER={rows[-1]['cer']:.3f} "
              f"exact={rows[-1]['exact']:.3f} chars={rows[-1]['chars']:.2f} conf={rows[-1]['conf']:.1f}")
    with (C.METRICS / "ocr_metrics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "n", "cer", "exact", "chars", "conf"])
        w.writeheader()
        w.writerows(rows)
    # per-condition breakdown
    rows2 = []
    for m in methods:
        for c in ("normal", "lowlight"):
            cers = []
            for n in names:
                if cond[n] != c:
                    continue
                ref = txt.get((n, "sharp"), {}).get("text", "")
                got = txt.get((n, m), {}).get("text", "")
                if len(ref) < MIN_REF_CHARS:
                    continue
                cers.append(levenshtein(ref, got) / max(1, len(ref)))
            rows2.append({"method": m, "condition": c, "n": len(cers),
                          "cer": float(np.mean(cers)) if cers else float("nan")})
    with (C.METRICS / "ocr_by_condition.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "condition", "n", "cer"])
        w.writeheader()
        w.writerows(rows2)
    print("ocr metrics written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    if a.collect:
        collect(a.n)
    if a.score:
        score()
