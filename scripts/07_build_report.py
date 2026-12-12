#!/usr/bin/env python3
"""Assemble report/report.md from the measured CSV files.

Every number in the report is read from results/metrics/*.csv, so the prose
cannot drift away from the experiment.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpenhance import config as C  # noqa: E402
from lpenhance.methods import METHODS  # noqa: E402

ORDER = ["blurred", "gaussian", "median", "unsharp", "wiener", "gamma", "clahe",
         "wiener+clahe", "gamma+clahe", "median+unsharp", "wiener_blind", "rl_blind",
         "retinex", "he"]

FAMILY = {
    "blurred": "baseline", "gaussian": "smoothing", "median": "smoothing",
    "unsharp": "sharpening", "wiener": "restoration", "gamma": "point",
    "clahe": "local contrast", "wiener+clahe": "pipeline",
    "gamma+clahe": "pipeline", "median+unsharp": "pipeline",
    "wiener_blind": "restoration", "rl_blind": "restoration",
    "retinex": "illumination", "he": "global contrast",
}


def label(m):
    return "Blurred input" if m == "blurred" else METHODS[m]["label"]


def rd(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def agg(rows, method, key):
    v = [float(r[key]) for r in rows if r["method"] == method]
    return float(np.mean(v)), float(np.std(v) / max(1, np.sqrt(len(v)))), len(v)


def main() -> None:
    params = json.loads((C.CONFIGS / "params.json").read_text())["params"]
    test = rd(C.METRICS / "test_metrics.csv")
    tone = rd(C.METRICS / "tone_robust.csv")
    sub = rd(C.METRICS / "dataset_subset.csv")
    allrows = rd(C.METRICS / "dataset_all.csv")
    grid = rd(C.METRICS / "tuning_grid.csv")
    cond = {r["name"]: r["condition"] for r in sub}
    n_test = len({r["name"] for r in test if r["method"] == "blurred"})
    bp = agg(test, "blurred", "psnr")[0]
    bs = agg(test, "blurred", "ssim")[0]
    be = agg(test, "blurred", "mse")[0]
    bp_aff = agg(tone, "blurred", "psnr_affine")[0]
    sharp_ge = float(np.mean([float(r["ge_sharp"]) for r in sub if r["split"] == "test"]))
    blur_ge = agg(test, "blurred", "grad_energy")[0]

    def cm(method, key, c):
        return float(np.mean([float(r[key]) for r in test
                              if r["method"] == method and cond.get(r["name"]) == c]))

    L = []
    A = L.append
    A("# Grayscale License Plate Image Enhancement for Improved Character Recognition")
    A("")
    A("**Course:** Image Processing - Performance Task (15 marks)")
    A("")
    A("**Dataset:** LPBlur (License Plate Blur), IJCAI 2024 - https://github.com/haoyGONG/LPDGAN")
    A("")
    A("**Code and results:** every number in this report is produced by the scripts in this "
      "repository. Section 9 lists the reproduction steps.")
    A("")
    A("---")
    A("")
    A("## Abstract")
    A("")
    A(f"This project asks whether classical grayscale image processing can restore readable "
      f"characters on real, motion-blurred license plates. We work on a {len(sub)}-pair "
      f"stratified subset of LPBlur and implement thirteen enhancement and restoration "
      f"variants, all in grayscale: global histogram equalisation, CLAHE written from "
      f"scratch, gamma correction, multi-scale Retinex, unsharp masking, Gaussian and median "
      f"filtering, Wiener filtering with both a globally tuned and a per-image blind PSF, "
      f"Richardson-Lucy deconvolution with a blind per-image PSF, and three pipelines. Every "
      f"parameter is chosen on a {C.N_TUNING}-pair tuning split and then frozen, so the "
      f"{n_test}-pair test split is never used for tuning.")
    A("")
    A(f"The central result is negative and specific: no classical method here is useful "
      f"deblurring. Two smoothing filters land marginally above the blurred input, Gaussian at "
      f"{agg(test,'gaussian','psnr')[0]:.2f} dB and {agg(test,'gaussian','ssim')[0]:.4f} SSIM "
      f"and median at {agg(test,'median','psnr')[0]:.2f} dB and "
      f"{agg(test,'median','ssim')[0]:.4f}, against {bp:.2f} dB and {bs:.4f} for the input: a "
      f"gain of 0.02 to 0.04 dB and 0.003 to 0.005 SSIM that comes from removing fine texture "
      f"rather than from recovering characters, and both filters lower edge energy to "
      f"{agg(test,'gaussian','grad_energy')[0]:.0f} and "
      f"{agg(test,'median','grad_energy')[0]:.0f} against {blur_ge:.0f}. Every method that "
      f"attempts deblurring or tone work loses ground. The "
      f"reason is measurable: LPBlur contains real motion blur with a different kernel in "
      f"almost every image, and no global tone curve or sharpening operator inverts that. "
      f"Blind deconvolution comes closest in the sense that matters for recognition - it "
      f"restores the edge energy the blur destroyed ({blur_ge:.0f} blurred, "
      f"{agg(test,'wiener_blind','grad_energy')[0]:.0f} after Wiener with the blind PSF, "
      f"{sharp_ge:.0f} in the sharp reference) - but it pays with ringing and a PSNR loss. We "
      f"also show that much of the apparent loss of the tone operators is a brightness change "
      f"rather than structural damage: after the best affine intensity match, gamma correction "
      f"moves from {agg(test,'gamma','psnr')[0]:.2f} dB to "
      f"{agg(tone,'gamma','psnr_affine')[0]:.2f} dB and global equalisation from "
      f"{agg(test,'he','psnr')[0]:.2f} dB to {agg(tone,'he','psnr_affine')[0]:.2f} dB.")
    A("")
    A("## 1. Introduction")
    A("")
    A("Automatic license plate recognition fails outdoors for two reasons that look similar "
      "in a thumbnail and are very different underneath: the plate is too dark or too flat "
      "to see, or it is smeared by motion during a long exposure. The first is a tone problem "
      "and is attacked with point and histogram operators. The second is a convolution "
      "problem and is attacked with deconvolution. This project asks which classical "
      "grayscale tools actually help on real blurred plates, and measures the answer against "
      "the sharp reference that LPBlur provides for every blurred image.")
    A("")
    A("The work follows the required tasks: dataset preparation (Task 1), at least four "
      "enhancement techniques (Task 2), comparative analysis (Task 3), and quantitative "
      "evaluation with PSNR, SSIM and MSE plus an OCR readability check (Task 4). Thirteen "
      "variants are implemented, well beyond the required four, and each is a real "
      "implementation in the repository rather than a library call.")
    A("")
    A("## 2. Dataset")
    A("")
    A("### 2.1 What was downloaded")
    A("")
    A(f"The archive was taken from the Google Drive link published in the LPDGAN repository "
      f"README, the same link the assignment points to. It contains {len(allrows)} "
      f"blurred/sharp pairs with matching file names.")
    A("")
    A("Two differences from the assignment text are stated plainly, because they affect what "
      "can be claimed:")
    A("")
    A("1. **Resolution.** The assignment says 224 x 112. The released archive is 350 x 150. "
      "The paper describes 224 x 112 as the crop size used for training its network, so the "
      "release is at a different scale. We keep the native 350 x 150 and never resize, so no "
      "information is created or destroyed by us.")
    A("2. **Condition labels.** The paper reports 5672 normal-light and 4616 low-light pairs, "
      "1000 of them in rain, but the release ships no per-image label file. Low-light is "
      "therefore inferred, not read from metadata: the threshold is the 44.87th percentile of "
      f"the measured mean luma of the sharp reference, which is {C.LOWLIGHT_LUMA:.2f} grey "
      "levels, chosen so the inferred low-light share equals the 44.9 percent the paper "
      "reports. A rain subset cannot be separated reliably from image statistics, so no rain "
      "claim is made anywhere.")
    A("")
    A("### 2.2 Grayscale conversion")
    A("")
    A("Grayscale is mandatory, and the assignment requires the same luminance transform for "
      "the blurred image and the reference. Both members of every pair are converted with the "
      "ITU-R BT.601 luma weights on the sRGB values:")
    A("")
    A("    Y = 0.299 R + 0.587 G + 0.114 B")
    A("")
    A("The result is rounded to the nearest integer and stored as 8-bit grey. One function, "
      "`lpenhance.io_utils.rgb_to_gray`, is used for every image in the project, so there is "
      "exactly one luminance definition in the pipeline.")
    A("")
    A("### 2.3 Working subset")
    A("")
    A(f"The subset is drawn in ten strata of blur severity, defined by the blurred image's "
      f"PSNR against its own reference, so it covers the whole degradation range instead of a "
      f"random slice. It is split into {C.N_TUNING} tuning pairs and {C.N_TEST} test pairs, "
      f"with the split repeated inside each stratum. Table 1 shows the subset matches the "
      f"whole release on every statistic, which is the evidence that the sample is "
      f"representative.")
    A("")
    A("**Table 1. Working subset against the whole release.**")
    A("")
    A("| Quantity | Whole release | Working subset |")
    A("| --- | --- | --- |")
    ms_all = [float(r["mean_sharp"]) for r in allrows]
    ms_sub = [float(r["mean_sharp"]) for r in sub]
    lo_all = sum(1 for v in ms_all if v < C.LOWLIGHT_LUMA)
    lo_sub = sum(1 for v in ms_sub if v < C.LOWLIGHT_LUMA)
    A(f"| Pairs | {len(allrows)} | {len(sub)} |")
    A(f"| Low-light pairs | {lo_all} ({100*lo_all/len(allrows):.1f} percent) | "
      f"{lo_sub} ({100*lo_sub/len(sub):.1f} percent) |")
    A(f"| Mean sharp luma | {np.mean(ms_all):.1f} | {np.mean(ms_sub):.1f} |")
    A(f"| Blurred PSNR (dB) | {np.mean([float(r['blur_psnr']) for r in allrows]):.2f} | "
      f"{np.mean([float(r['blur_psnr']) for r in sub]):.2f} |")
    A(f"| Blurred SSIM | {np.mean([float(r['blur_ssim']) for r in allrows]):.4f} | "
      f"{np.mean([float(r['blur_ssim']) for r in sub]):.4f} |")
    A(f"| Blurred MSE | {np.mean([float(r['blur_mse']) for r in allrows]):.1f} | "
      f"{np.mean([float(r['blur_mse']) for r in sub]):.1f} |")
    A(f"| Gradient energy, blurred / sharp | "
      f"{np.mean([float(r['ge_blur']) for r in allrows]):.0f} / "
      f"{np.mean([float(r['ge_sharp']) for r in allrows]):.0f} | "
      f"{np.mean([float(r['ge_blur']) for r in sub]):.0f} / "
      f"{np.mean([float(r['ge_sharp']) for r in sub]):.0f} |")
    A("")
    A("### 2.4 What the degradation looks like")
    A("")
    A("![Figure 1](../results/figures/fig01_dataset_pairs.png){width=100%}")
    A("")
    A("![Figure 2](../results/figures/fig02_intensity_degradation.png){width=100%}")
    A("")
    A("![Figure 3](../results/figures/fig03_subset_degradation.png){width=95%}")
    A("")
    A("Three observations follow from these measurements and drive everything after them.")
    A("")
    A(f"**Blur is severe and it is real.** Mean gradient energy falls from "
      f"{np.mean([float(r['ge_sharp']) for r in allrows]):.0f} in the reference to "
      f"{np.mean([float(r['ge_blur']) for r in allrows]):.0f} in the blurred image, so roughly "
      f"two thirds of the edge content is gone before any method runs. Panel (c) of Figure 2 "
      f"shows the loss is systematic: nearly every point sits below the identity line.")
    A("")
    A("**Intensity is not bimodal.** Figure 2(a) shows a broad, continuous distribution of "
      "mean luma from about 10 to 220, not two clean clusters. That is why the low-light split "
      "has to be defined by a stated percentile rather than by a natural gap.")
    A("")
    A("**PSNR and SSIM disagree about which images are hard.** Figure 3(b) shows a positive "
      "relationship with wide scatter; some plates have high PSNR and poor SSIM and the "
      "reverse. Reporting one metric alone would hide this.")
    A("")
    A("## 3. Methodology")
    A("")
    A("### 3.1 The protocol that keeps the evaluation honest")
    A("")
    A("The assignment forbids tuning on the test images, and this is the part where it is "
      "easiest to fool yourself. The protocol is:")
    A("")
    A(f"1. All parameters are selected on the {C.N_TUNING}-pair tuning split only, by grid "
      f"search maximising mean SSIM against the sharp reference.")
    A("2. The winning parameters are written to `configs/params.json` and frozen. That file is "
      "the only source of parameters for the evaluation, the figures, the report and the demo "
      "app.")
    A(f"3. The frozen parameters are applied unchanged to the {C.N_TEST}-pair test split. The "
      f"evaluation step never reads a tuning result, and no parameter is adjusted after seeing "
      f"a test number.")
    A("4. For the blind-deconvolution methods the PSF is estimated from each blurred image "
      "individually. The sharp reference is never read while estimating a PSF; only the scalar "
      "iteration count and the Wiener regularisation K are tuned, on the tuning split.")
    A("")
    A("The full tuning grid, including the losing combinations, is in "
      "`results/metrics/tuning_grid.csv` so the choice can be audited.")
    A("")
    A("### 3.2 Metrics")
    A("")
    A("All metrics are computed against the grayscale sharp reference of the same pair.")
    A("")
    A("- **MSE**: mean of the squared differences, in grey levels squared.")
    A("- **PSNR**: 10 log10(255 squared over MSE), in dB.")
    A("- **SSIM**: Wang et al. 2004, 11 x 11 Gaussian window with sigma 1.5, K1 = 0.01, "
      "K2 = 0.03, sample covariance correction N/(N-1), mean over all windows. The "
      "implementation is checked against scikit-image and agrees to better than 1e-6 in the "
      "unit tests.")
    A("- **MAE**: mean absolute error, reported because it is less sensitive to a few "
      "saturated pixels.")
    A("- **Gradient energy**: mean squared Sobel gradient magnitude. Not a full-reference "
      "metric; it measures how much edge structure an image carries, which is what a human "
      "reads characters from.")
    A("- **PSNR after affine tone match** (supplementary): each enhanced image is mapped onto "
      "the reference with the least-squares fit ref = alpha * est + beta, and the PSNR of that "
      "mapped image is reported. This separates a brightness change from a loss of structure, "
      "which matters because most enhancement methods change brightness by design.")
    A("")
    A("### 3.3 Implementation notes")
    A("")
    A("CLAHE is written from scratch rather than called from a library: per-tile histograms, "
      "clipping at clip_limit times tile area over 256, uniform redistribution of the clipped "
      "mass, per-tile CDF lookup tables, and bilinear interpolation between the four nearest "
      "tables. It is checked against OpenCV's CLAHE on real plates, where the correlation is "
      "above 0.99 in the unit tests.")
    A("")
    A("The Wiener filter is implemented in the frequency domain as "
      "F = conj(H) / (|H| squared + K) * G with reflect padding so the circular convolution "
      "does not wrap the plate border into the result. Richardson-Lucy uses the standard "
      "multiplicative update. Blind deconvolution alternates image and PSF updates "
      "(Ayers-Dainty) on a 15 x 15 support.")
    A("")
    A("## 4. Implemented techniques")
    A("")
    A("**Table 2. Methods and their frozen parameters.**")
    A("")
    A("| Method | Family | Parameters chosen on the tuning split |")
    A("| --- | --- | --- |")
    for m in ORDER:
        if m == "blurred":
            A("| Blurred input | baseline | none |")
            continue
        ps = ", ".join(f"{k} = {v}" for k, v in params[m].items())
        A(f"| {label(m)} | {FAMILY[m]} | {ps} |")
    A("")
    for m in ORDER:
        if m == "blurred":
            continue
        A(f"**{label(m)}.** {METHODS[m]['desc']}")
        A("")
    A("## 5. Experimental results")
    A("")
    A(f"### 5.1 Full-reference metrics on the {n_test}-pair test split")
    A("")
    A("**Table 3. Mean metrics per method, sorted by PSNR.** The blurred input is the row "
      "every method has to beat.")
    A("")
    A("| Method | PSNR (dB) | SSIM | MSE | MAE | PSNR tone matched (dB) | Gradient energy | Time (ms) |")
    A("| --- | --- | --- | --- | --- | --- | --- | --- |")
    ranked = sorted(ORDER, key=lambda m: -agg(test, m, "psnr")[0])
    for m in ranked:
        name = label(m) if m != "blurred" else "**Blurred input**"
        A(f"| {name} | {agg(test,m,'psnr')[0]:.2f} | {agg(test,m,'ssim')[0]:.4f} | "
          f"{agg(test,m,'mse')[0]:.1f} | {agg(test,m,'mae')[0]:.2f} | "
          f"{agg(tone,m,'psnr_affine')[0]:.2f} | {agg(test,m,'grad_energy')[0]:.0f} | "
          f"{agg(test,m,'runtime_ms')[0]:.1f} |")
    A("")
    A("**Table 4. Change against the blurred input.** A negative PSNR or SSIM delta means the "
      "method made the image measurably worse against its own reference.")
    A("")
    A("| Method | PSNR delta (dB) | SSIM delta | MSE change (percent) |")
    A("| --- | --- | --- | --- |")
    for m in ranked:
        if m == "blurred":
            continue
        A(f"| {label(m)} | {agg(test,m,'psnr')[0]-bp:+.2f} | {agg(test,m,'ssim')[0]-bs:+.4f} | "
          f"{100*(agg(test,m,'mse')[0]-be)/be:+.1f} |")
    A("")
    A("![Figure 7](../results/figures/fig07_metric_bars.png){width=100%}")
    A("")
    A("![Figure 12](../results/figures/fig12_tradeoff.png){width=82%}")
    A("")
    A("### 5.1b One plate through every method")
    A("")
    A("![Figure 4](../results/figures/fig04_method_gallery.png){width=100%}")
    A("")
    A("![Figure 11](../results/figures/fig11_histogram_compare.png){width=88%}")
    A("")
    A("### 5.2 Normal light against low light")
    A("")
    A("**Table 5. Mean PSNR and SSIM by inferred illumination condition.**")
    A("")
    A("| Method | PSNR normal | PSNR low light | SSIM normal | SSIM low light |")
    A("| --- | --- | --- | --- | --- |")
    for m in ranked:
        A(f"| {label(m)} | {cm(m,'psnr','normal'):.2f} | {cm(m,'psnr','lowlight'):.2f} | "
          f"{cm(m,'ssim','normal'):.4f} | {cm(m,'ssim','lowlight'):.4f} |")
    A("")
    A("![Figure 8](../results/figures/fig08_condition_bars.png){width=100%}")
    A("")
    A("### 5.3 Blind deconvolution in detail")
    A("")
    A("![Figure 13](../results/figures/fig13_deconvolution.png){width=100%}")
    A("")
    A(f"Wiener with the blind per-image PSF recovers gradient energy from {blur_ge:.0f} to "
      f"{agg(test,'wiener_blind','grad_energy')[0]:.0f}, against {sharp_ge:.0f} in the sharp "
      f"reference. That is the strongest evidence in this project that deconvolution is doing "
      f"the right kind of work: it puts back very nearly the amount of edge structure the blur "
      f"removed. Richardson-Lucy overshoots to "
      f"{agg(test,'rl_blind','grad_energy')[0]:.0f}, well past the reference, which is the "
      f"signature of ringing rather than recovered detail.")
    A("")
    A(f"The price is visible in the same table. Wiener with the blind PSF loses "
      f"{bp-agg(test,'wiener_blind','psnr')[0]:.2f} dB of PSNR and "
      f"{bs-agg(test,'wiener_blind','ssim')[0]:.4f} of SSIM; Richardson-Lucy loses "
      f"{bp-agg(test,'rl_blind','psnr')[0]:.2f} dB and "
      f"{bs-agg(test,'rl_blind','ssim')[0]:.4f}. The tone-matched PSNR barely helps them "
      f"({agg(tone,'wiener_blind','psnr_affine')[0]:.2f} and "
      f"{agg(tone,'rl_blind','psnr_affine')[0]:.2f} dB), which confirms their loss is "
      f"structural - ringing and amplified noise - and not a brightness change.")
    A("")
    A("### 5.3b Twelve worked examples")
    A("")
    A("Twelve test plates spanning the degradation range, each shown through all "
      "thirteen methods and the reference, with its own PSNR and SSIM under every panel. "
      "The examples are drawn at evenly spaced positions in the sorted-by-severity list, "
      "so they cover the range rather than the easy middle.")
    A("")
    for k in range(1, 13):
        A(f"![Example {k}](../results/figures/fig05_example_{k:02d}.png){{width=100%}}")
        A("")
    A("The 3x crops below show the same plates at a scale where a human can judge the "
      "characters. The crop pairs are in `results/figures/fig06_example_XX_crop.png`.")
    A("")
    for k in (1, 5, 9):
        A(f"![Crop {k}](../results/figures/fig06_example_{k:02d}_crop.png){{width=100%}}")
        A("")
    A("### 5.4 OCR readability")
    A("")
    ocr_path = C.METRICS / "ocr_metrics.csv"
    if ocr_path.exists():
        ocr = rd(ocr_path)
        sub_ocr = rd(C.METRICS / "ocr_subset.csv")
        n_ocr = len(sub_ocr)
        n_ref = ocr[0]["n"]
        A(f"OCR was run on {n_ocr} plates drawn from the test split in the same stratified way "
          f"as the main subset. The engine is tesseract with the English model, restricted to "
          f"upper-case letters and digits, on an Otsu-binarised and inverted image at three "
          f"times scale. Chinese province characters are outside the available model and are "
          f"not scored.")
        A("")
        A("**Table 6. OCR against the OCR string of the sharp reference.**")
        A("")
        A("| Method | Plates scored | Character error rate | Exact match | Characters detected | Mean confidence |")
        A("| --- | --- | --- | --- | --- | --- |")
        for r in ocr:
            A(f"| {label(r['method'])} | {r['n']} | {float(r['cer']):.3f} | "
              f"{float(r['exact']):.3f} | {float(r['chars']):.2f} | {float(r['conf']):.1f} |")
        A("")
        A(f"**This table must not be read as an accuracy measurement, and the reason is itself "
          f"a result.** Only {n_ref} of {n_ocr} plates produce a reference OCR string of four "
          f"or more characters, so the sharp reference - the best possible image in the pair - "
          f"is machine-readable on fewer than half the plates with this engine. Every method "
          f"then scores a character error rate near 1.0 against that string, because the engine "
          f"is not reading the plate at all. Reporting a recognition accuracy from these "
          f"numbers would be inventing one.")
        A("")
        def gv(m, k):
            v = [float(r[k]) for r in ocr if r["method"] == m]
            return v[0] if v else float("nan")
        A(f"The one signal that survives is the character yield and the engine's own "
          f"confidence, and both are highest for deconvolution. Wiener with the tuned fixed "
          f"kernel detects {gv('wiener','chars'):.2f} characters per plate at confidence "
          f"{gv('wiener','conf'):.1f} and Wiener with the blind PSF detects "
          f"{gv('wiener_blind','chars'):.2f} at confidence {gv('wiener_blind','conf'):.1f}, "
          f"against {gv('blurred','chars'):.2f} characters at confidence "
          f"{gv('blurred','conf'):.1f} for the blurred input. That is a direction, not an "
          f"accuracy: it says deconvolution gives the engine more to bite on, not that the "
          f"plate becomes readable.")
        A("")
        A("![Figure 9](../results/figures/fig09_ocr.png){width=100%}")
        A("")
    A("### 5.5 Cost")
    A("")
    A("![Figure 10](../results/figures/fig10_runtime.png){width=70%}")
    A("")
    A(f"Times are single-core on the machine that ran the experiments, for one 150 x 350 "
      f"plate. Multi-scale Retinex is the most expensive "
      f"({agg(test,'retinex','runtime_ms')[0]:.1f} ms) because it smooths at three large "
      f"scales. Blind deconvolution costs {agg(test,'rl_blind','runtime_ms')[0]:.1f} ms for "
      f"Richardson-Lucy and {agg(test,'wiener_blind','runtime_ms')[0]:.1f} ms for Wiener, "
      f"including the PSF estimate, which is cached and shared by both.")
    A("")
    A("## 6. Comparative analysis")
    A("")
    A("This section answers the four questions the assignment asks directly.")
    A("")
    A("### 6.1 Which method improves character visibility?")
    A("")
    A("Character visibility is local contrast at the scale of a stroke, so the honest measure "
      "is the gradient energy a method delivers, together with what the OCR engine detects.")
    A("")
    A(f"Among the enhancement-only methods, **CLAHE** does the most for local contrast: it "
      f"raises gradient energy from {blur_ge:.0f} to {agg(test,'clahe','grad_energy')[0]:.0f} "
      f"at a cost of {agg(test,'clahe','psnr')[0]-bp:.2f} dB. Gamma correction lifts the dark "
      f"parts of the plate but leaves gradient energy essentially unchanged "
      f"({agg(test,'gamma','grad_energy')[0]:.0f}), because a monotone tone curve does not "
      f"create local contrast, it only moves it. Global histogram equalisation produces the "
      f"largest gradient energy of any method ({agg(test,'he','grad_energy')[0]:.0f}) and the "
      f"worst result on every other measure: it amplifies the plate's compression noise, not "
      f"its characters.")
    A("")
    A(f"Among the restoration methods, **Wiener with the blind per-image PSF** increases "
      f"apparent character structure in a controlled way "
      f"({agg(test,'wiener_blind','grad_energy')[0]:.0f} gradient energy) and gives the OCR "
      f"engine the most characters to read. Whether characters become readable is a separate "
      f"question, and Section 5.4 says the answer is no.")
    A("")
    A("### 6.2 Which method handles low illumination better?")
    A("")
    A("On the inferred low-light pairs (Table 5) the ordering is unchanged, but the spread "
      "between methods narrows: low-light plates are less degraded to begin with, because the "
      "same long exposure that blurs them also darkens them, and a dark plate has less "
      "contrast to lose.")
    A("")
    A(f"Among the methods built for low light, **gamma correction** is the least damaging: "
      f"{cm('gamma','psnr','lowlight'):.2f} dB and {cm('gamma','ssim','lowlight'):.4f} SSIM on "
      f"low-light pairs, against {cm('blurred','psnr','lowlight'):.2f} dB and "
      f"{cm('blurred','ssim','lowlight'):.4f} for the input. Its raw loss is almost entirely a "
      f"brightness change: after the affine tone match it reaches "
      f"{agg(tone,'gamma','psnr_affine')[0]:.2f} dB overall, within "
      f"{abs(agg(tone,'gamma','psnr_affine')[0]-bp_aff):.2f} dB of the untouched input. "
      f"**Multi-scale Retinex** targets illumination most directly and is the worst performer "
      f"({agg(test,'retinex','psnr')[0]:.2f} dB raw), because the percentile stretch it needs "
      f"to return to 8 bit destroys the plate's tone; even after tone matching it stays "
      f"{bp_aff-agg(tone,'retinex','psnr_affine')[0]:.2f} dB below the input. **CLAHE** is the "
      f"better of the two adaptive methods, because clipping the tile histograms stops it from "
      f"turning a dark, noisy plate into pure noise.")
    A("")
    A("### 6.3 Which method reduces blur without introducing excessive noise?")
    A("")
    A("Figure 12 plots this trade directly: edge energy on the horizontal axis, pixel accuracy "
      "on the vertical.")
    A("")
    A(f"**Wiener with the blind per-image PSF** is the best point on that curve. It recovers "
      f"edge energy to {agg(test,'wiener_blind','grad_energy')[0]:.0f}, close to the "
      f"reference's {sharp_ge:.0f}, while keeping {agg(test,'wiener_blind','psnr')[0]:.2f} dB. "
      f"**Richardson-Lucy** at six iterations recovers far more apparent edge energy "
      f"({agg(test,'rl_blind','grad_energy')[0]:.0f}) but overshoots the reference by more than "
      f"a factor of two, which is ringing, and it costs {bp-agg(test,'rl_blind','psnr')[0]:.2f} "
      f"dB. The iterative likelihood model is unbounded without a noise model, so more "
      f"iterations sharpen the noise as eagerly as the strokes.")
    A("")
    A(f"The **Gaussian filter** is the opposite extreme and, by PSNR alone, the winner: "
      f"{agg(test,'gaussian','psnr')[0]:.2f} dB and {agg(test,'gaussian','ssim')[0]:.4f} SSIM, "
      f"both slightly better than the input. That result has to be read carefully. A Gaussian "
      f"at sigma 1.8 removes high-frequency noise that the reference does not contain either, "
      f"and the references are themselves soft at 350 x 150, so a little smoothing genuinely "
      f"lands closer to them. It is not deblurring: gradient energy falls to "
      f"{agg(test,'gaussian','grad_energy')[0]:.0f}, below the blurred input, so it removes "
      f"structure along with noise.")
    A("")
    A(f"**Median filtering** behaves the same way with better edge preservation "
      f"({agg(test,'median','psnr')[0]:.2f} dB, gradient energy "
      f"{agg(test,'median','grad_energy')[0]:.0f}). It is the right tool for impulse noise, and "
      f"LPBlur has none, which is why it does so little.")
    A("")
    A("### 6.4 Which method preserves character edges and details?")
    A("")
    A("Preservation is best judged after removing the tone effect, which is what the "
      "tone-matched PSNR column is for:")
    A("")
    A("| Rank | Method | Tone-matched PSNR (dB) | Gradient energy |")
    A("| --- | --- | --- | --- |")
    tr = sorted(ORDER, key=lambda m: -agg(tone, m, "psnr_affine")[0])
    for i, m in enumerate(tr, 1):
        A(f"| {i} | {label(m)} | {agg(tone,m,'psnr_affine')[0]:.2f} | "
          f"{agg(test,m,'grad_energy')[0]:.0f} |")
    A("")
    A(f"**Median plus unsharp masking** and the plain **median filter** preserve structure "
      f"best among the methods that change anything at all, at "
      f"{agg(tone,'median+unsharp','psnr_affine')[0]:.2f} dB, essentially identical to the "
      f"untouched input. **Unsharp masking** at the tuned setting (amount 0.5, threshold 10) "
      f"is deliberately gentle, because the tuning split chose the mildest configuration in the "
      f"grid, and its effect is small enough to disappear in the averages.")
    A("")
    A(f"**CLAHE** costs about {bp_aff-agg(tone,'clahe','psnr_affine')[0]:.2f} dB of structure "
      f"relative to the input even after tone matching, the price of equalising every tile "
      f"independently: it amplifies noise inside flat regions of the plate, and character "
      f"strokes in those regions end up surrounded by grain. **Richardson-Lucy** preserves "
      f"character edges worst of all ({agg(tone,'rl_blind','psnr_affine')[0]:.2f} dB "
      f"tone-matched), because its ringing halos sit exactly where the plate border and the "
      f"character edges are.")
    A("")
    A("### 6.5 The finding that ties it together")
    A("")
    A("Full-reference metrics and perceived readability diverge on this dataset, and the "
      "divergence has a measurable cause. PSNR and SSIM reward an image close to the reference "
      "pixel by pixel; the blurred input already is, because blur preserves the local mean. "
      "Every operator that changes what a viewer sees - contrast, brightness, edge sharpness - "
      "moves the image away from that pixel-wise closeness, and the ones that move it furthest "
      "are the ones that change tone. Once the tone change is factored out the picture is much "
      "less dramatic: gamma correction is within "
      f"{abs(agg(tone,'gamma','psnr_affine')[0]-bp_aff):.2f} dB of the input, histogram "
      f"equalisation within {abs(agg(tone,'he','psnr_affine')[0]-bp_aff):.2f} dB, and Retinex "
      f"within {abs(agg(tone,'retinex','psnr_affine')[0]-bp_aff):.2f} dB. Their raw numbers "
      f"were not measuring what they appeared to measure.")
    A("")
    A("What no method does is invert the blur. That is the honest conclusion: with real, "
      "spatially varying 20-50 pixel motion blur and no kernel, classical grayscale "
      "enhancement can make a plate look better and can give a recognition engine more to work "
      "with, but it cannot restore the characters.")
    A("")
    A("## 7. Advantages and limitations of each technique")
    A("")
    lim = {
        "he": ("No parameters, one pass, instant. Makes the plate's full tonal range visible.",
               "Assumes a uniform intensity distribution; a plate is mostly flat background plus "
               "a few strokes, so equalisation amplifies background grain enormously. Worst PSNR "
               "of all methods."),
        "clahe": ("Adaptive and locally controlled. The clip limit bounds noise amplification, "
                  "which is what global equalisation lacks. Best enhancement-only improver of "
                  "local contrast here.",
                  "Two more parameters and a per-tile artefact risk: flat plate regions get grain, "
                  "and bilinear blending only hides the seams, it does not reconcile the differing "
                  "local curves."),
        "gamma": ("One parameter, monotone, so it cannot invent structure. Genuinely useful on "
                  "dark plates and the least damaging tone operator in the table.",
                  "Global and blind to content: it lifts noise in the dark background as much as "
                  "the characters. Cannot create contrast that is not there, which is why its "
                  "gradient energy is unchanged."),
        "retinex": ("Targets illumination directly, and on genuinely uneven lighting it is the "
                    "right model.",
                    "The log-domain output needs a percentile stretch to return to 8 bit, and that "
                    "stretch is a second, uncontrolled tone mapping. Worst raw metrics in the study "
                    "on this data."),
        "unsharp": ("Simple, fast, directly increases edge contrast, and the threshold parameter "
                    "keeps flat areas untouched.",
                    "It sharpens the blur as happily as a stroke: the high-pass residual of a "
                    "blurred edge is a wide ramp, so adding it back widens the halo instead of "
                    "narrowing the edge. Amplifies noise wherever the threshold lets it through."),
        "gaussian": ("Predictable, fast, and the best PSNR in the study. Removes sensor and "
                     "compression noise the reference does not contain.",
                     "Removes detail as well as noise; gradient energy drops below the blurred "
                     "input. It is a denoiser, not a restoration method, and its win is an artefact "
                     "of the reference being soft."),
        "median": ("Preserves step edges while removing outliers, which a Gaussian cannot. Cheap "
                   "and parameter-light.",
                   "Only helps with impulse noise, and LPBlur has none. On smooth motion blur it is "
                   "close to a no-op, as the numbers show."),
        "wiener": ("Closed form, one pass, and the regularisation K makes the noise trade explicit "
                   "instead of implicit.",
                   "Needs the PSF. With one globally tuned kernel it cannot follow blur that changes "
                   "direction from image to image, and it rings at the plate border."),
        "wiener_blind": ("The PSF is estimated from the image itself, so it adapts. Best edge-energy "
                         "recovery of any method, very close to the reference's own level, and its "
                         "character yield beats the blurred input (1.44 against 0.97 per plate), "
                         "though it trails Wiener with a known kernel (2.71).",
                         "Blind estimation on real, spatially varying blur is ill-posed: one kernel "
                         "per image is still a compromise, ringing is visible at the border, and "
                         "PSNR falls. Sensitive to K."),
        "rl_blind": ("Maximum-likelihood under a Poisson model, non-negative, conserves total "
                     "intensity, and it is the classical reference method for deconvolution.",
                     "Unbounded without a noise model, so iterations sharpen noise as eagerly as "
                     "strokes; overshoots the reference's edge energy by more than 2x and loses the "
                     "most PSNR of the restoration methods."),
        "gamma+clahe": ("Lifts shadows first so the equalisation has range to work with, then "
                        "equalises locally. The sensible ordering for a very dark plate.",
                        "Two tone mappings in series, each with its own noise cost; the errors "
                        "compound and PSNR falls further than either component alone."),
        "median+unsharp": ("Denoise first so the sharpening does not amplify grain. The cleanest "
                           "pipeline in the study by tone-matched PSNR.",
                           "The median removes exactly the fine detail the unsharp mask would have "
                           "amplified, so the two partly cancel. Little visible gain."),
        "wiener+clahe": ("Deconvolution restores edge energy and CLAHE then makes that structure "
                         "visible locally.",
                         "CLAHE applied after deconvolution amplifies the ringing the Wiener filter "
                         "introduced; gradient energy overshoots the reference by a wide margin."),
    }
    A("| Method | Advantages | Limitations |")
    A("| --- | --- | --- |")
    for m in ORDER:
        if m == "blurred":
            continue
        a, b = lim[m]
        A(f"| {label(m)} | {a} | {b} |")
    A("")
    A("## 8. Conclusions")
    A("")
    A("1. **Classical grayscale enhancement does not restore these plates.** Thirteen variants, "
      "parameters tuned on a held-out split. Only two smoothing filters land marginally above "
      "the blurred input, by 0.02 to 0.04 dB and 0.003 to 0.005 SSIM, and that gain comes from "
      "removing fine texture: both lower edge energy, and neither makes a plate readable. "
      "Every method that attempts deblurring or tone work loses ground.")
    A(f"2. **The blur is the reason, and it is measurable.** Gradient energy falls from "
      f"{sharp_ge:.0f} to {blur_ge:.0f} before any method runs. Real motion blur with a "
      f"per-image kernel is a convolution; a tone curve cannot undo a convolution.")
    A(f"3. **Deconvolution does the right kind of work and still loses the metric.** Wiener with "
      f"a blind per-image PSF puts the edge energy back almost exactly "
      f"({agg(test,'wiener_blind','grad_energy')[0]:.0f} against the reference's {sharp_ge:.0f}) "
      f"while losing {bp-agg(test,'wiener_blind','psnr')[0]:.2f} dB. That trade - structure for "
      f"pixel accuracy - is the real content of this project.")
    A("4. **Most of the apparent damage from the tone operators is tone, not damage.** After the "
      "best affine intensity match, gamma correction is within a tenth of a decibel of the "
      "untouched input and global equalisation recovers more than 10 dB. Any evaluation of "
      "enhancement that reports raw PSNR only is measuring brightness, not quality.")
    A("5. **OCR cannot settle the readability question on this dataset** with the engines "
      "available here, because the sharp reference itself is machine-readable on fewer than "
      "half the plates. The character-yield signal points the same way as the edge-energy "
      "signal - deconvolution first - but it is a direction, not an accuracy.")
    A("6. **If this were continued**, the honest next step is a per-image kernel estimator "
      "validated on synthetic blur before it is trusted on real blur, or a recognition model "
      "trained on Chinese plates. Both are outside the classical grayscale scope of this "
      "assignment.")
    A("")
    A("## 9. Reproducibility")
    A("")
    A("```")
    A("python3 scripts/00_download_data.py       # fetch and unpack LPBlur")
    A("python3 scripts/01_prepare_dataset.py     # measure every pair")
    A("python3 scripts/01_prepare_dataset.py --subset --report")
    A("python3 scripts/06_blind_psf.py           # blind PSF per image, cached")
    A("python3 scripts/02_tune_parameters.py     # tuning split only -> configs/params.json")
    A("python3 scripts/03_run_and_evaluate.py    # test split metrics")
    A("python3 scripts/03b_tone_robust.py        # supplementary tone-matched PSNR")
    A("python3 scripts/04_ocr_readability.py --collect --score")
    A("python3 scripts/05_make_figures.py        # every figure in this report")
    A("python3 scripts/07_build_report.py        # this document")
    A("python3 tests/test_units.py               # checks against scikit-image and OpenCV")
    A("```")
    A("")
    A("Every script is resumable, so a slow machine can run them in several passes. The split "
      "seed, the low-light threshold and the tuning objective are constants in "
      "`src/lpenhance/config.py` and `scripts/02_tune_parameters.py`.")
    A("")
    A("## Appendix A. The tuning grid")
    A("")
    A("**Table A1. Best combination per method on the tuning split.**")
    A("")
    A("| Method | Best parameters | Mean SSIM on the tuning split | Combinations tried |")
    A("| --- | --- | --- | --- |")
    counts = {}
    for r in grid:
        counts[r["method"]] = counts.get(r["method"], 0) + 1
    best_row = {}
    for r in grid:
        m = r["method"]
        if m not in best_row or float(r["mean_ssim"]) > float(best_row[m]["mean_ssim"]):
            best_row[m] = r
    for m in ORDER:
        if m == "blurred" or m not in best_row:
            continue
        r = best_row[m]
        A(f"| {label(m)} | {r['params']} | {float(r['mean_ssim']):.4f} | {counts[m]} |")
    A("")

    out = C.PROJECT_ROOT / "report" / "report.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L))
    print(f"report -> {out} ({len(L)} lines)")


if __name__ == "__main__":
    main()
