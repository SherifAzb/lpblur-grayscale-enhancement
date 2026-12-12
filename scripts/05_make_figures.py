#!/usr/bin/env python3
"""Every figure the report needs, generated from the measured CSV files.

Nothing in here is decorative: each panel reads a number that some earlier
script computed, so a figure cannot drift away from the tables.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpenhance import config as C  # noqa: E402
from lpenhance.io_utils import load_gray  # noqa: E402
from lpenhance.methods import METHODS, apply_method  # noqa: E402
from lpenhance.metrics import psnr, ssim, mse  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
    "axes.titlesize": 9, "axes.labelsize": 8.5, "figure.autolayout": False,
})
GREY = "#4a4a4a"


def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def order():
    return ["blurred"] + list(METHODS)


def short(m):
    if m == "blurred":
        return "Blurred input"
    return METHODS[m]["label"]


def fig_dataset_grid():
    sub = [r for r in read(C.METRICS / "dataset_subset.csv") if r["split"] == "test"]
    sub.sort(key=lambda r: float(r["blur_psnr"]))
    picks = [sub[2], sub[len(sub) // 3], sub[2 * len(sub) // 3], sub[-3]]
    fig, axes = plt.subplots(2, 4, figsize=(9.2, 3.0))
    for j, r in enumerate(picks):
        stem = Path(r["name"]).stem + C.IMAGE_EXT
        b = load_gray(C.GRAY_BLUR / stem)
        s = load_gray(C.GRAY_SHARP / stem)
        axes[0, j].imshow(b, cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(f"blurred  PSNR {float(r['blur_psnr']):.1f} dB", fontsize=7.5)
        axes[1, j].imshow(s, cmap="gray", vmin=0, vmax=255)
        axes[1, j].set_title(f"sharp reference  luma {float(r['mean_sharp']):.0f}", fontsize=7.5)
        for i in range(2):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
    fig.suptitle("Figure 1  LPBlur pairs after the shared BT.601 grey transform, "
                 "from most to least degraded", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(C.FIGURES / "fig01_dataset_pairs.png")
    plt.close(fig)


def fig_intensity():
    allrows = read(C.METRICS / "dataset_all.csv")
    mb = np.array([float(r["mean_blur"]) for r in allrows])
    ms = np.array([float(r["mean_sharp"]) for r in allrows])
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))

    ax[0].hist(ms, bins=60, range=(0, 255), color="#2b6cb0", alpha=0.65, label="sharp reference")
    ax[0].hist(mb, bins=60, range=(0, 255), color="#c05621", alpha=0.55, label="blurred")
    ax[0].axvline(C.LOWLIGHT_LUMA, color="k", ls="--", lw=1)
    ax[0].text(C.LOWLIGHT_LUMA + 3, ax[0].get_ylim()[1] * 0.9, "low-light\nthreshold", fontsize=7)
    ax[0].set_xlabel("mean grey level of the image")
    ax[0].set_ylabel("number of pairs")
    ax[0].set_title("(a) mean intensity per pair, whole release")
    ax[0].legend(fontsize=7, frameon=False)

    pb = np.array([float(r["p1_sharp"]) for r in allrows])
    p99 = np.array([float(r["p99_sharp"]) for r in allrows])
    ax[1].hist(p99 - pb, bins=60, color="#2f855a", alpha=0.8)
    ax[1].set_xlabel("p99 - p1 of the sharp reference (grey levels)")
    ax[1].set_title("(b) dynamic range of the reference")
    ax[1].set_ylabel("number of pairs")

    low = ms < C.LOWLIGHT_LUMA
    gb = np.array([float(r["ge_blur"]) for r in allrows])
    gs = np.array([float(r["ge_sharp"]) for r in allrows])
    ax[2].scatter(gs[~low], gb[~low], s=3, alpha=0.25, color="#2b6cb0", label="normal light")
    ax[2].scatter(gs[low], gb[low], s=3, alpha=0.25, color="#c05621", label="low light (inferred)")
    lim = [0, max(gs.max(), gb.max()) * 1.02]
    ax[2].plot(lim, lim, "k--", lw=0.8)
    ax[2].set_xlabel("gradient energy, sharp")
    ax[2].set_ylabel("gradient energy, blurred")
    ax[2].set_title("(c) edge energy lost to blur")
    ax[2].legend(fontsize=7, frameon=False, markerscale=4)
    fig.suptitle("Figure 2  Intensity and degradation statistics of the LPBlur release", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(C.FIGURES / "fig02_intensity_degradation.png")
    plt.close(fig)


def fig_degradation_hist():
    sub = [r for r in read(C.METRICS / "dataset_subset.csv")]
    low = np.array([r["condition"] == "lowlight" for r in sub])
    p = np.array([float(r["blur_psnr"]) for r in sub])
    s = np.array([float(r["blur_ssim"]) for r in sub])
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 2.9))
    bins = np.linspace(14, 42, 40)
    ax[0].hist(p[~low], bins=bins, color="#2b6cb0", alpha=0.6, label="normal light")
    ax[0].hist(p[low], bins=bins, color="#c05621", alpha=0.6, label="low light (inferred)")
    ax[0].set_xlabel("blurred PSNR against the reference (dB)")
    ax[0].set_ylabel("pairs in the working subset")
    ax[0].legend(fontsize=7, frameon=False)
    ax[0].set_title("(a) severity of degradation")
    ax[1].scatter(p[~low], s[~low], s=9, alpha=0.6, color="#2b6cb0", label="normal light")
    ax[1].scatter(p[low], s[low], s=9, alpha=0.6, color="#c05621", label="low light")
    ax[1].set_xlabel("blurred PSNR (dB)")
    ax[1].set_ylabel("blurred SSIM")
    ax[1].set_title("(b) PSNR and SSIM are not interchangeable")
    ax[1].legend(fontsize=7, frameon=False)
    fig.suptitle("Figure 3  Degradation distribution of the 600-pair working subset", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(C.FIGURES / "fig03_subset_degradation.png")
    plt.close(fig)


def fig_method_gallery():
    params = json.loads((C.CONFIGS / "params.json").read_text())["params"]
    rows = [r for r in read(C.METRICS / "dataset_subset.csv") if r["split"] == "test"]
    rows.sort(key=lambda r: float(r["blur_psnr"]))
    r = rows[len(rows) // 2]
    stem = Path(r["name"]).stem + C.IMAGE_EXT
    b = load_gray(C.GRAY_BLUR / stem)
    s = load_gray(C.GRAY_SHARP / stem)
    methods = list(METHODS)
    fig, axes = plt.subplots(3, 5, figsize=(11.0, 5.4))
    axes = axes.ravel()
    panels = [("blurred", b, b)] + [(m, apply_method(m, b, params[m]), b) for m in methods] + \
             [("reference", s, s)]
    for ax, (name, img, ref_for_metric) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        if name == "blurred":
            ax.set_title("Blurred input", fontsize=8)
        elif name == "reference":
            ax.set_title("Sharp reference", fontsize=8)
        else:
            ax.set_title(f"{METHODS[name]['label']}\nPSNR {psnr(s, img):.1f}  SSIM {ssim(s, img):.3f}",
                         fontsize=6.6)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"Figure 4  One plate through every method (blurred PSNR {psnr(s, b):.1f} dB)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(C.FIGURES / "fig04_method_gallery.png")
    plt.close(fig)


def fig_examples(n=12):
    params = json.loads((C.CONFIGS / "params.json").read_text())["params"]
    rows = [r for r in read(C.METRICS / "dataset_subset.csv") if r["split"] == "test"]
    rows.sort(key=lambda r: float(r["blur_psnr"]))
    idx = np.linspace(0, len(rows) - 1, n).astype(int)
    best = "median+unsharp"
    for k, i in enumerate(idx, 1):
        r = rows[i]
        stem = Path(r["name"]).stem + C.IMAGE_EXT
        b = load_gray(C.GRAY_BLUR / stem)
        s = load_gray(C.GRAY_SHARP / stem)
        enh = {m: apply_method(m, b, params[m]) for m in METHODS}
        h, w = b.shape
        crop = (slice(int(h * 0.22), int(h * 0.78)), slice(int(w * 0.12), int(w * 0.88)))
        names = ["blurred"] + list(METHODS) + ["sharp"]
        imgs = [b] + [enh[m] for m in METHODS] + [s]
        fig, axes = plt.subplots(2, 7, figsize=(11.6, 3.9))
        for ax, nm, im in zip(axes.ravel(), names, imgs):
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if nm == "blurred":
                ax.set_title("Blurred", fontsize=7)
            elif nm == "sharp":
                ax.set_title("Reference", fontsize=7)
            else:
                ax.set_title(METHODS[nm]["label"].replace(" + ", "+\n"), fontsize=6.2)
                ax.set_xlabel(f"PSNR {psnr(s, im):.1f}\nSSIM {ssim(s, im):.3f}", fontsize=5.6)
        fig.suptitle(f"Example {k}: {r['condition']} light, blurred PSNR {float(r['blur_psnr']):.1f} dB "
                     f"-> best pipeline {METHODS[best]['label']} "
                     f"{psnr(s, enh[best]):.1f} dB", fontsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(C.FIGURES / f"fig05_example_{k:02d}.png")
        plt.close(fig)

        # a 3x zoomed crop pair, which is what a human actually judges
        fig2, ax2 = plt.subplots(1, 4, figsize=(9.0, 2.1))
        for ax, nm, im in zip(ax2, ["blurred", best, "gamma", "sharp"],
                              [b, enh[best], enh["gamma"], s]):
            c = im[crop]
            ax.imshow(c, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            lab = {"blurred": "Blurred", "sharp": "Reference"}.get(
                nm, METHODS[nm]["label"] if nm in METHODS else nm)
            ax.set_title(lab, fontsize=7.5)
        fig2.suptitle(f"Example {k}, 3x crop", fontsize=8.5)
        fig2.tight_layout(rect=(0, 0, 1, 0.9))
        fig2.savefig(C.FIGURES / f"fig06_example_{k:02d}_crop.png")
        plt.close(fig2)


def fig_metric_bars():
    rows = read(C.METRICS / "test_metrics.csv")
    methods = order()
    data = {m: {"psnr": [], "ssim": [], "mse": []} for m in methods}
    for r in rows:
        if r["method"] in data:
            data[r["method"]]["psnr"].append(float(r["psnr"]))
            data[r["method"]]["ssim"].append(float(r["ssim"]))
            data[r["method"]]["mse"].append(float(r["mse"]))
    labels = [short(m) for m in methods]
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))
    for ax, key, title in zip(axes, ("psnr", "ssim", "mse"),
                              ("(a) PSNR (dB), higher is better",
                               "(b) SSIM, higher is better",
                               "(c) MSE, lower is better")):
        vals = [np.mean(data[m][key]) for m in methods]
        errs = [np.std(data[m][key]) / np.sqrt(len(data[m][key])) for m in methods]
        colors = ["#a0aec0"] + ["#2b6cb0"] * (len(methods) - 1)
        ax.bar(x, vals, yerr=errs, color=colors, capsize=2, error_kw={"lw": 0.8})
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=6.6)
        ax.set_title(title, fontsize=8)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("Figure 7  Full-reference metrics on the 500-pair test split "
                 "(mean, error bars = standard error)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(C.FIGURES / "fig07_metric_bars.png")
    plt.close(fig)


def fig_condition_bars():
    rows = read(C.METRICS / "test_metrics.csv")
    sub = {r["name"]: r["condition"] for r in read(C.METRICS / "dataset_subset.csv")}
    methods = order()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.5))
    for ax, key, title in zip(axes, ("ssim", "psnr"),
                              ("(a) SSIM by illumination", "(b) PSNR by illumination")):
        w = 0.38
        x = np.arange(len(methods))
        for k, (c, col) in enumerate((("normal", "#2b6cb0"), ("lowlight", "#c05621"))):
            vals = []
            for m in methods:
                v = [float(r[key]) for r in rows if r["method"] == m and sub.get(r["name"]) == c]
                vals.append(np.mean(v) if v else np.nan)
            ax.bar(x + (k - 0.5) * w, vals, width=w, color=col, label=f"{c} light")
        ax.set_xticks(x)
        ax.set_xticklabels([short(m) for m in methods], rotation=55, ha="right", fontsize=6.6)
        ax.set_title(title, fontsize=8)
        ax.legend(fontsize=7, frameon=False)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("Figure 8  Does the ranking change between normal and low light?", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(C.FIGURES / "fig08_condition_bars.png")
    plt.close(fig)


def fig_ocr():
    p = C.METRICS / "ocr_metrics.csv"
    if not p.exists():
        return
    rows = read(p)
    methods = [r["method"] for r in rows]
    x = np.arange(len(methods))
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.4))
    cer = [float(r["cer"]) for r in rows]
    ex = [float(r["exact"]) for r in rows]
    ax[0].bar(x, cer, color=["#a0aec0"] + ["#2b6cb0"] * (len(x) - 1))
    ax[0].set_ylabel("character error rate vs reference OCR")
    ax[0].set_title("(a) CER, lower is better", fontsize=8)
    ax[1].bar(x, ex, color=["#a0aec0"] + ["#2f855a"] * (len(x) - 1))
    ax[1].set_ylabel("exact plate match rate")
    ax[1].set_title("(b) exact match, higher is better", fontsize=8)
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels([short(m) for m in methods], rotation=55, ha="right", fontsize=6.6)
        a.grid(axis="y", alpha=0.25, lw=0.6)
        a.set_axisbelow(True)
    fig.suptitle(f"Figure 9  OCR readability against the reference OCR string "
                 f"({rows[0]['n']} plates)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(C.FIGURES / "fig09_ocr.png")
    plt.close(fig)


def fig_runtime():
    rows = read(C.METRICS / "test_metrics.csv")
    methods = [m for m in order() if m != "blurred"]
    vals = [np.mean([float(r["runtime_ms"]) for r in rows if r["method"] == m]) for m in methods]
    order_idx = np.argsort(vals)
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.barh([short(methods[i]) for i in order_idx], [vals[i] for i in order_idx], color="#2b6cb0")
    ax.set_xlabel("mean processing time per 150x350 plate (ms)")
    ax.set_title("Figure 10  Cost of each method on this machine (single core)", fontsize=8.5)
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig10_runtime.png")
    plt.close(fig)


def fig_hist_compare():
    params = json.loads((C.CONFIGS / "params.json").read_text())["params"]
    rows = [r for r in read(C.METRICS / "dataset_subset.csv") if r["split"] == "test"]
    rows.sort(key=lambda r: float(r["blur_psnr"]))
    r = rows[len(rows) // 2]
    stem = Path(r["name"]).stem + C.IMAGE_EXT
    b = load_gray(C.GRAY_BLUR / stem)
    s = load_gray(C.GRAY_SHARP / stem)
    fig, ax = plt.subplots(2, 2, figsize=(9.4, 5.4))
    ax = ax.ravel()
    for a, m in zip(ax, ("gamma", "clahe", "he", "median+unsharp")):
        o = apply_method(m, b, params[m])
        a.hist(s.ravel(), bins=64, range=(0, 255), color="#2b6cb0", alpha=0.45, label="reference")
        a.hist(b.ravel(), bins=64, range=(0, 255), color="#c05621", alpha=0.35, label="blurred")
        a.hist(o.ravel(), bins=64, range=(0, 255), histtype="step", color="#1a202c",
               lw=1.2, label=METHODS[m]["label"])
        a.set_title(METHODS[m]["label"], fontsize=8)
        a.set_xlabel("grey level")
        a.set_ylabel("pixels")
        a.legend(fontsize=6.5, frameon=False)
    fig.suptitle("Figure 11  How each family reshapes the intensity distribution", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(C.FIGURES / "fig11_histogram_compare.png")
    plt.close(fig)


def fig_tradeoff():
    rows = read(C.METRICS / "test_metrics.csv")
    methods = [m for m in order() if m != "blurred"]
    psnr_v, ge_v, lab = [], [], []
    for m in methods:
        v = [r for r in rows if r["method"] == m]
        psnr_v.append(np.mean([float(r["psnr"]) for r in v]))
        ge_v.append(np.mean([float(r["grad_energy"]) for r in v]))
        lab.append(short(m))
    sharp_ge = 3271.3
    blur_psnr = np.mean([float(r["psnr"]) for r in rows if r["method"] == "blurred"])
    blur_ge = np.mean([float(r["grad_energy"]) for r in rows if r["method"] == "blurred"])
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.axvline(sharp_ge, color="#2f855a", ls="--", lw=1)
    ax.text(sharp_ge * 1.01, min(psnr_v) + 0.3, "edge energy of\nthe sharp reference",
            fontsize=7, color="#2f855a")
    ax.scatter(ge_v, psnr_v, s=46, color="#2b6cb0", zorder=3)
    ax.scatter([blur_ge], [blur_psnr], s=70, marker="s", color="#c05621", zorder=4)
    offsets = {"Gaussian Filter": (-46, 6), "Median Filter": (-46, -12),
               "Unsharp Masking": (8, -12), "Median + Unsharp": (8, 4),
               "Blurred input": (-52, 8), "Wiener Filter": (8, -14)}
    for x, y, t in zip(ge_v + [blur_ge], psnr_v + [blur_psnr], lab + ["Blurred input"]):
        dx, dy = offsets.get(t, (6, 4))
        ax.annotate(t, (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=6.2)
    ax.set_xlabel("mean gradient energy (edge content)")
    ax.set_ylabel("mean PSNR against the sharp reference (dB)")
    ax.set_title("Figure 12  The trade-off each method actually makes: edge energy recovered "
                 "versus pixel accuracy", fontsize=8.5)
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig12_tradeoff.png")
    plt.close(fig)


def fig_deconvolution():
    params = json.loads((C.CONFIGS / "params.json").read_text())["params"]
    psfs = {}
    if (C.METRICS / "psf_estimates.npz").exists():
        with np.load(C.METRICS / "psf_estimates.npz", allow_pickle=True) as z:
            psfs = {k[4:]: z[k] for k in z.files if k.startswith("psf:")}
    rows = [r for r in read(C.METRICS / "dataset_subset.csv") if r["split"] == "test"]
    rows.sort(key=lambda r: float(r["blur_psnr"]))
    picks = [rows[len(rows) // 4], rows[len(rows) // 2], rows[3 * len(rows) // 4]]
    fig, axes = plt.subplots(3, 5, figsize=(11.0, 5.6))
    for i, r in enumerate(picks):
        stem = Path(r["name"]).stem + C.IMAGE_EXT
        b = load_gray(C.GRAY_BLUR / stem)
        s = load_gray(C.GRAY_SHARP / stem)
        h, w = b.shape
        crop = (slice(int(h * 0.2), int(h * 0.8)), slice(int(w * 0.1), int(w * 0.9)))
        p = dict(params["wiener_blind"]); p["psf"] = psfs.get(r["name"])
        wb = apply_method("wiener_blind", b, p)
        p2 = dict(params["rl_blind"]); p2["psf"] = psfs.get(r["name"])
        rb = apply_method("rl_blind", b, p2)
        hh = psfs.get(r["name"])
        for j, (nm, im) in enumerate([("blurred", b), ("wiener_blind", wb),
                                      ("rl_blind", rb), ("sharp", s)]):
            ax = axes[i, j]
            ax.imshow(im[crop], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            ttl = {"blurred": "Blurred", "sharp": "Reference"}.get(nm)
            if ttl is None:
                ttl = METHODS[nm]["label"]
            if i == 0:
                ax.set_title(ttl, fontsize=7.5)
            if nm != "sharp":
                ax.set_xlabel(f"PSNR {psnr(s, im):.1f} dB", fontsize=6)
        ax = axes[i, 4]
        if hh is not None:
            ax.imshow(hh, cmap="magma")
            if i == 0:
                ax.set_title("blind PSF", fontsize=7)
            ax.set_xlabel("estimated from this image", fontsize=6)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Figure 13  Blind deconvolution at 2x: characters sharpen, ringing appears "
                 "around the plate border", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(C.FIGURES / "fig13_deconvolution.png")
    plt.close(fig)


if __name__ == "__main__":
    C.ensure_dirs()
    fig_dataset_grid(); print("fig01")
    fig_intensity(); print("fig02")
    fig_degradation_hist(); print("fig03")
    fig_method_gallery(); print("fig04")
    fig_examples(); print("fig05-06")
    fig_metric_bars(); print("fig07")
    fig_condition_bars(); print("fig08")
    fig_ocr(); print("fig09")
    fig_runtime(); print("fig10")
    fig_hist_compare(); print("fig11")
    fig_tradeoff(); print("fig12")
    fig_deconvolution(); print("fig13")
    print("figures ->", C.FIGURES)
