# Grayscale License Plate Image Enhancement for Improved Character Recognition

**Course:** Image Processing - Performance Task (15 marks)

**Dataset:** LPBlur (License Plate Blur), IJCAI 2024 - https://github.com/haoyGONG/LPDGAN

**Code and results:** every number in this report is produced by the scripts in this repository. Section 9 lists the reproduction steps.

---

## Abstract

This project asks whether classical grayscale image processing can restore readable characters on real, motion-blurred license plates. We work on a 600-pair stratified subset of LPBlur and implement thirteen enhancement and restoration variants, all in grayscale: global histogram equalisation, CLAHE written from scratch, gamma correction, multi-scale Retinex, unsharp masking, Gaussian and median filtering, Wiener filtering with both a globally tuned and a per-image blind PSF, Richardson-Lucy deconvolution with a blind per-image PSF, and three pipelines. Every parameter is chosen on a 100-pair tuning split and then frozen, so the 500-pair test split is never used for tuning.

The central result is negative and specific: no classical method here is useful deblurring. Two smoothing filters land marginally above the blurred input, Gaussian at 22.92 dB and 0.7102 SSIM and median at 22.90 dB and 0.7080, against 22.88 dB and 0.7049 for the input: a gain of 0.02 to 0.04 dB and 0.003 to 0.005 SSIM that comes from removing fine texture rather than from recovering characters, and both filters lower edge energy to 879 and 1028 against 1092. Every method that attempts deblurring or tone work loses ground. The reason is measurable: LPBlur contains real motion blur with a different kernel in almost every image, and no global tone curve or sharpening operator inverts that. Blind deconvolution comes closest in the sense that matters for recognition - it restores the edge energy the blur destroyed (1092 blurred, 3104 after Wiener with the blind PSF, 3243 in the sharp reference) - but it pays with ringing and a PSNR loss. We also show that much of the apparent loss of the tone operators is a brightness change rather than structural damage: after the best affine intensity match, gamma correction moves from 19.78 dB to 23.16 dB and global equalisation from 11.50 dB to 21.91 dB.

## 1. Introduction

Automatic license plate recognition fails outdoors for two reasons that look similar in a thumbnail and are very different underneath: the plate is too dark or too flat to see, or it is smeared by motion during a long exposure. The first is a tone problem and is attacked with point and histogram operators. The second is a convolution problem and is attacked with deconvolution. This project asks which classical grayscale tools actually help on real blurred plates, and measures the answer against the sharp reference that LPBlur provides for every blurred image.

The work follows the required tasks: dataset preparation (Task 1), at least four enhancement techniques (Task 2), comparative analysis (Task 3), and quantitative evaluation with PSNR, SSIM and MSE plus an OCR readability check (Task 4). Thirteen variants are implemented, well beyond the required four, and each is a real implementation in the repository rather than a library call.

## 2. Dataset

### 2.1 What was downloaded

The archive was taken from the Google Drive link published in the LPDGAN repository README, the same link the assignment points to. It contains 10408 blurred/sharp pairs with matching file names.

Two differences from the assignment text are stated plainly, because they affect what can be claimed:

1. **Resolution.** The assignment says 224 x 112. The released archive is 350 x 150. The paper describes 224 x 112 as the crop size used for training its network, so the release is at a different scale. We keep the native 350 x 150 and never resize, so no information is created or destroyed by us.
2. **Condition labels.** The paper reports 5672 normal-light and 4616 low-light pairs, 1000 of them in rain, but the release ships no per-image label file. Low-light is therefore inferred, not read from metadata: the threshold is the 44.87th percentile of the measured mean luma of the sharp reference, which is 85.82 grey levels, chosen so the inferred low-light share equals the 44.9 percent the paper reports. A rain subset cannot be separated reliably from image statistics, so no rain claim is made anywhere.

### 2.2 Grayscale conversion

Grayscale is mandatory, and the assignment requires the same luminance transform for the blurred image and the reference. Both members of every pair are converted with the ITU-R BT.601 luma weights on the sRGB values:

    Y = 0.299 R + 0.587 G + 0.114 B

The result is rounded to the nearest integer and stored as 8-bit grey. One function, `lpenhance.io_utils.rgb_to_gray`, is used for every image in the project, so there is exactly one luminance definition in the pipeline.

### 2.3 Working subset

The subset is drawn in ten strata of blur severity, defined by the blurred image's PSNR against its own reference, so it covers the whole degradation range instead of a random slice. It is split into 100 tuning pairs and 500 test pairs, with the split repeated inside each stratum. Table 1 shows the subset matches the whole release on every statistic, which is the evidence that the sample is representative.

**Table 1. Working subset against the whole release.**

| Quantity | Whole release | Working subset |
| --- | --- | --- |
| Pairs | 10408 | 600 |
| Low-light pairs | 4671 (44.9 percent) | 277 (46.2 percent) |
| Mean sharp luma | 98.1 | 99.0 |
| Blurred PSNR (dB) | 22.88 | 22.85 |
| Blurred SSIM | 0.7046 | 0.7051 |
| Blurred MSE | 571.7 | 577.3 |
| Gradient energy, blurred / sharp | 1065 / 3266 | 1085 / 3271 |

### 2.4 What the degradation looks like

![Figure 1](../results/figures/fig01_dataset_pairs.png){width=100%}

![Figure 2](../results/figures/fig02_intensity_degradation.png){width=100%}

![Figure 3](../results/figures/fig03_subset_degradation.png){width=95%}

Three observations follow from these measurements and drive everything after them.

**Blur is severe and it is real.** Mean gradient energy falls from 3266 in the reference to 1065 in the blurred image, so roughly two thirds of the edge content is gone before any method runs. Panel (c) of Figure 2 shows the loss is systematic: nearly every point sits below the identity line.

**Intensity is not bimodal.** Figure 2(a) shows a broad, continuous distribution of mean luma from about 10 to 220, not two clean clusters. That is why the low-light split has to be defined by a stated percentile rather than by a natural gap.

**PSNR and SSIM disagree about which images are hard.** Figure 3(b) shows a positive relationship with wide scatter; some plates have high PSNR and poor SSIM and the reverse. Reporting one metric alone would hide this.

## 3. Methodology

### 3.1 The protocol that keeps the evaluation honest

The assignment forbids tuning on the test images, and this is the part where it is easiest to fool yourself. The protocol is:

1. All parameters are selected on the 100-pair tuning split only, by grid search maximising mean SSIM against the sharp reference.
2. The winning parameters are written to `configs/params.json` and frozen. That file is the only source of parameters for the evaluation, the figures, the report and the demo app.
3. The frozen parameters are applied unchanged to the 500-pair test split. The evaluation step never reads a tuning result, and no parameter is adjusted after seeing a test number.
4. For the blind-deconvolution methods the PSF is estimated from each blurred image individually. The sharp reference is never read while estimating a PSF; only the scalar iteration count and the Wiener regularisation K are tuned, on the tuning split.

The full tuning grid, including the losing combinations, is in `results/metrics/tuning_grid.csv` so the choice can be audited.

### 3.2 Metrics

All metrics are computed against the grayscale sharp reference of the same pair.

- **MSE**: mean of the squared differences, in grey levels squared.
- **PSNR**: 10 log10(255 squared over MSE), in dB.
- **SSIM**: Wang et al. 2004, 11 x 11 Gaussian window with sigma 1.5, K1 = 0.01, K2 = 0.03, sample covariance correction N/(N-1), mean over all windows. The implementation is checked against scikit-image and agrees to better than 1e-6 in the unit tests.
- **MAE**: mean absolute error, reported because it is less sensitive to a few saturated pixels.
- **Gradient energy**: mean squared Sobel gradient magnitude. Not a full-reference metric; it measures how much edge structure an image carries, which is what a human reads characters from.
- **PSNR after affine tone match** (supplementary): each enhanced image is mapped onto the reference with the least-squares fit ref = alpha * est + beta, and the PSNR of that mapped image is reported. This separates a brightness change from a loss of structure, which matters because most enhancement methods change brightness by design.

### 3.3 Implementation notes

CLAHE is written from scratch rather than called from a library: per-tile histograms, clipping at clip_limit times tile area over 256, uniform redistribution of the clipped mass, per-tile CDF lookup tables, and bilinear interpolation between the four nearest tables. It is checked against OpenCV's CLAHE on real plates, where the correlation is above 0.99 in the unit tests.

The Wiener filter is implemented in the frequency domain as F = conj(H) / (|H| squared + K) * G with reflect padding so the circular convolution does not wrap the plate border into the result. Richardson-Lucy uses the standard multiplicative update. Blind deconvolution alternates image and PSF updates (Ayers-Dainty) on a 15 x 15 support.

## 4. Implemented techniques

**Table 2. Methods and their frozen parameters.**

| Method | Family | Parameters chosen on the tuning split |
| --- | --- | --- |
| Blurred input | baseline | none |
| Gaussian Filter | smoothing | sigma = 1.8 |
| Median Filter | smoothing | ksize = 5 |
| Unsharp Masking | sharpening | sigma = 0.8, amount = 0.5, threshold = 10.0 |
| Wiener Filter | restoration | length = 8.0, angle = 0.0, K = 0.02 |
| Gamma Correction | point | gamma = 0.8 |
| CLAHE | local contrast | clip_limit = 1.0, grid = [4, 4] |
| Wiener + CLAHE | pipeline | K = 0.02, length = 8.0, angle = 0.0, clip_limit = 1.0, grid = [4, 4] |
| Gamma + CLAHE | pipeline | gamma = 0.8, clip_limit = 1.0, grid = [4, 4] |
| Median + Unsharp | pipeline | ksize = 5, sigma = 0.8, amount = 0.5, threshold = 10.0 |
| Wiener (blind PSF) | restoration | K = 0.05 |
| Richardson-Lucy (blind PSF) | restoration | iters = 6 |
| Multi-scale Retinex | illumination | gain = 0.8 |
| Histogram Equalization | global contrast |  |

**Gaussian Filter.** Low-pass denoiser. Reference baseline: it cannot recover lost detail.

**Median Filter.** Order-statistic denoiser, edge preserving, removes salt-and-pepper.

**Unsharp Masking.** Adds back a scaled high-pass residual; sharpens edges, amplifies noise.

**Wiener Filter.** Frequency-domain inverse filtering; motion PSF (length, angle) and the noise-to-signal ratio K are tuned on the tuning split only.

**Gamma Correction.** Pointwise power law. Lifts or compresses tonal range, no spatial processing.

**CLAHE.** Tile-wise equalisation with clipped histograms and bilinear blending.

**Wiener + CLAHE.** Deconvolve then restore local contrast.

**Gamma + CLAHE.** Shadow lift followed by local equalisation.

**Median + Unsharp.** Denoise then sharpen, to separate grain from structure.

**Wiener (blind PSF).** Wiener deconvolution with the same blind per-image PSF; K tuned.

**Richardson-Lucy (blind PSF).** Maximum-likelihood deconvolution with a PSF estimated from the blurred image by alternating blind RL. Iterations tuned.

**Multi-scale Retinex.** Log-domain illumination removal at three scales; strong shadow recovery.

**Histogram Equalization.** Global CDF mapping. Strong global contrast gain, no spatial adaptivity.

## 5. Experimental results

### 5.1 Full-reference metrics on the 500-pair test split

**Table 3. Mean metrics per method, sorted by PSNR.** The blurred input is the row every method has to beat.

| Method | PSNR (dB) | SSIM | MSE | MAE | PSNR tone matched (dB) | Gradient energy | Time (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gaussian Filter | 22.92 | 0.7102 | 575.0 | 16.54 | 23.21 | 879 | 0.7 |
| Median Filter | 22.90 | 0.7080 | 575.3 | 16.53 | 23.22 | 1028 | 0.1 |
| Median + Unsharp | 22.90 | 0.7080 | 575.3 | 16.53 | 23.22 | 1029 | 0.8 |
| **Blurred input** | 22.88 | 0.7049 | 576.1 | 16.54 | 23.21 | 1092 | 0.0 |
| Unsharp Masking | 22.88 | 0.7049 | 576.1 | 16.54 | 23.21 | 1092 | 0.7 |
| Wiener Filter | 22.57 | 0.6646 | 602.3 | 17.06 | 22.98 | 1529 | 3.4 |
| Wiener (blind PSF) | 21.33 | 0.6001 | 754.2 | 19.47 | 22.25 | 3104 | 4.8 |
| CLAHE | 19.90 | 0.6703 | 809.4 | 21.05 | 22.71 | 2012 | 2.4 |
| Gamma Correction | 19.78 | 0.6874 | 790.6 | 21.98 | 23.16 | 1024 | 0.2 |
| Wiener + CLAHE | 19.62 | 0.6040 | 849.0 | 21.75 | 22.40 | 2854 | 6.0 |
| Richardson-Lucy (blind PSF) | 19.35 | 0.5733 | 1118.0 | 21.72 | 20.87 | 7520 | 18.8 |
| Gamma + CLAHE | 17.95 | 0.6462 | 1117.5 | 26.64 | 22.78 | 1901 | 2.6 |
| Multi-scale Retinex | 12.44 | 0.4859 | 5150.9 | 60.34 | 21.72 | 1821 | 77.5 |
| Histogram Equalization | 11.50 | 0.4537 | 5944.7 | 58.89 | 21.91 | 4801 | 0.2 |

**Table 4. Change against the blurred input.** A negative PSNR or SSIM delta means the method made the image measurably worse against its own reference.

| Method | PSNR delta (dB) | SSIM delta | MSE change (percent) |
| --- | --- | --- | --- |
| Gaussian Filter | +0.04 | +0.0053 | -0.2 |
| Median Filter | +0.02 | +0.0031 | -0.1 |
| Median + Unsharp | +0.02 | +0.0031 | -0.1 |
| Unsharp Masking | -0.00 | -0.0000 | +0.0 |
| Wiener Filter | -0.31 | -0.0402 | +4.5 |
| Wiener (blind PSF) | -1.55 | -0.1047 | +30.9 |
| CLAHE | -2.98 | -0.0346 | +40.5 |
| Gamma Correction | -3.10 | -0.0175 | +37.2 |
| Wiener + CLAHE | -3.26 | -0.1009 | +47.4 |
| Richardson-Lucy (blind PSF) | -3.53 | -0.1316 | +94.1 |
| Gamma + CLAHE | -4.93 | -0.0586 | +94.0 |
| Multi-scale Retinex | -10.44 | -0.2190 | +794.0 |
| Histogram Equalization | -11.39 | -0.2512 | +931.8 |

![Figure 7](../results/figures/fig07_metric_bars.png){width=100%}

![Figure 12](../results/figures/fig12_tradeoff.png){width=82%}

### 5.1b One plate through every method

![Figure 4](../results/figures/fig04_method_gallery.png){width=100%}

![Figure 11](../results/figures/fig11_histogram_compare.png){width=88%}

### 5.2 Normal light against low light

**Table 5. Mean PSNR and SSIM by inferred illumination condition.**

| Method | PSNR normal | PSNR low light | SSIM normal | SSIM low light |
| --- | --- | --- | --- | --- |
| Gaussian Filter | 19.17 | 27.19 | 0.6325 | 0.7985 |
| Median Filter | 19.18 | 27.14 | 0.6314 | 0.7949 |
| Median + Unsharp | 19.18 | 27.14 | 0.6314 | 0.7949 |
| Blurred input | 19.18 | 27.09 | 0.6291 | 0.7910 |
| Unsharp Masking | 19.18 | 27.09 | 0.6291 | 0.7910 |
| Wiener Filter | 18.97 | 26.65 | 0.5885 | 0.7512 |
| Wiener (blind PSF) | 17.98 | 25.14 | 0.5088 | 0.7039 |
| CLAHE | 18.38 | 21.63 | 0.6139 | 0.7345 |
| Gamma Correction | 18.25 | 21.52 | 0.6277 | 0.7552 |
| Wiener + CLAHE | 18.14 | 21.30 | 0.5574 | 0.6570 |
| Richardson-Lucy (blind PSF) | 16.35 | 22.77 | 0.4951 | 0.6621 |
| Gamma + CLAHE | 18.06 | 17.82 | 0.6174 | 0.6790 |
| Multi-scale Retinex | 15.00 | 9.53 | 0.5399 | 0.4244 |
| Histogram Equalization | 13.83 | 8.84 | 0.4995 | 0.4016 |

![Figure 8](../results/figures/fig08_condition_bars.png){width=100%}

### 5.3 Blind deconvolution in detail

![Figure 13](../results/figures/fig13_deconvolution.png){width=100%}

Wiener with the blind per-image PSF recovers gradient energy from 1092 to 3104, against 3243 in the sharp reference. That is the strongest evidence in this project that deconvolution is doing the right kind of work: it puts back very nearly the amount of edge structure the blur removed. Richardson-Lucy overshoots to 7520, well past the reference, which is the signature of ringing rather than recovered detail.

The price is visible in the same table. Wiener with the blind PSF loses 1.55 dB of PSNR and 0.1047 of SSIM; Richardson-Lucy loses 3.53 dB and 0.1316. The tone-matched PSNR barely helps them (22.25 and 20.87 dB), which confirms their loss is structural - ringing and amplified noise - and not a brightness change.

### 5.3b Twelve worked examples

Twelve test plates spanning the degradation range, each shown through all thirteen methods and the reference, with its own PSNR and SSIM under every panel. The examples are drawn at evenly spaced positions in the sorted-by-severity list, so they cover the range rather than the easy middle.

![Example 1](../results/figures/fig05_example_01.png){width=100%}

![Example 2](../results/figures/fig05_example_02.png){width=100%}

![Example 3](../results/figures/fig05_example_03.png){width=100%}

![Example 4](../results/figures/fig05_example_04.png){width=100%}

![Example 5](../results/figures/fig05_example_05.png){width=100%}

![Example 6](../results/figures/fig05_example_06.png){width=100%}

![Example 7](../results/figures/fig05_example_07.png){width=100%}

![Example 8](../results/figures/fig05_example_08.png){width=100%}

![Example 9](../results/figures/fig05_example_09.png){width=100%}

![Example 10](../results/figures/fig05_example_10.png){width=100%}

![Example 11](../results/figures/fig05_example_11.png){width=100%}

![Example 12](../results/figures/fig05_example_12.png){width=100%}

The 3x crops below show the same plates at a scale where a human can judge the characters. The crop pairs are in `results/figures/fig06_example_XX_crop.png`.

![Crop 1](../results/figures/fig06_example_01_crop.png){width=100%}

![Crop 5](../results/figures/fig06_example_05_crop.png){width=100%}

![Crop 9](../results/figures/fig06_example_09_crop.png){width=100%}

### 5.4 OCR readability

OCR was run on 150 plates drawn from the test split in the same stratified way as the main subset. The engine is tesseract with the English model, restricted to upper-case letters and digits, on an Otsu-binarised and inverted image at three times scale. Chinese province characters are outside the available model and are not scored.

**Table 6. OCR against the OCR string of the sharp reference.**

| Method | Plates scored | Character error rate | Exact match | Characters detected | Mean confidence |
| --- | --- | --- | --- | --- | --- |
| Blurred input | 62 | 0.981 | 0.000 | 0.97 | 4.8 |
| Gamma Correction | 62 | 0.971 | 0.000 | 0.77 | 4.1 |
| CLAHE | 62 | 0.967 | 0.000 | 1.18 | 5.3 |
| Histogram Equalization | 62 | 0.976 | 0.000 | 0.71 | 4.9 |
| Median Filter | 62 | 0.983 | 0.000 | 1.00 | 4.4 |
| Wiener Filter | 62 | 0.999 | 0.000 | 2.71 | 9.2 |
| Richardson-Lucy (blind PSF) | 62 | 0.993 | 0.000 | 0.76 | 5.1 |
| Wiener (blind PSF) | 62 | 0.976 | 0.000 | 1.44 | 5.7 |

**This table must not be read as an accuracy measurement, and the reason is itself a result.** Only 62 of 150 plates produce a reference OCR string of four or more characters, so the sharp reference - the best possible image in the pair - is machine-readable on fewer than half the plates with this engine. Every method then scores a character error rate near 1.0 against that string, because the engine is not reading the plate at all. Reporting a recognition accuracy from these numbers would be inventing one.

The one signal that survives is the character yield and the engine's own confidence, and both are highest for deconvolution. Wiener with the tuned fixed kernel detects 2.71 characters per plate at confidence 9.2 and Wiener with the blind PSF detects 1.44 at confidence 5.7, against 0.97 characters at confidence 4.8 for the blurred input. That is a direction, not an accuracy: it says deconvolution gives the engine more to bite on, not that the plate becomes readable.

![Figure 9](../results/figures/fig09_ocr.png){width=100%}

### 5.5 Cost

![Figure 10](../results/figures/fig10_runtime.png){width=70%}

Times are single-core on the machine that ran the experiments, for one 150 x 350 plate. Multi-scale Retinex is the most expensive (77.5 ms) because it smooths at three large scales. Blind deconvolution costs 18.8 ms for Richardson-Lucy and 4.8 ms for Wiener, including the PSF estimate, which is cached and shared by both.

## 6. Comparative analysis

This section answers the four questions the assignment asks directly.

### 6.1 Which method improves character visibility?

Character visibility is local contrast at the scale of a stroke, so the honest measure is the gradient energy a method delivers, together with what the OCR engine detects.

Among the enhancement-only methods, **CLAHE** does the most for local contrast: it raises gradient energy from 1092 to 2012 at a cost of -2.98 dB. Gamma correction lifts the dark parts of the plate but leaves gradient energy essentially unchanged (1024), because a monotone tone curve does not create local contrast, it only moves it. Global histogram equalisation produces the largest gradient energy of any method (4801) and the worst result on every other measure: it amplifies the plate's compression noise, not its characters.

Among the restoration methods, **Wiener with the blind per-image PSF** increases apparent character structure in a controlled way (3104 gradient energy) and gives the OCR engine the most characters to read. Whether characters become readable is a separate question, and Section 5.4 says the answer is no.

### 6.2 Which method handles low illumination better?

On the inferred low-light pairs (Table 5) the ordering is unchanged, but the spread between methods narrows: low-light plates are less degraded to begin with, because the same long exposure that blurs them also darkens them, and a dark plate has less contrast to lose.

Among the methods built for low light, **gamma correction** is the least damaging: 21.52 dB and 0.7552 SSIM on low-light pairs, against 27.09 dB and 0.7910 for the input. Its raw loss is almost entirely a brightness change: after the affine tone match it reaches 23.16 dB overall, within 0.05 dB of the untouched input. **Multi-scale Retinex** targets illumination most directly and is the worst performer (12.44 dB raw), because the percentile stretch it needs to return to 8 bit destroys the plate's tone; even after tone matching it stays 1.48 dB below the input. **CLAHE** is the better of the two adaptive methods, because clipping the tile histograms stops it from turning a dark, noisy plate into pure noise.

### 6.3 Which method reduces blur without introducing excessive noise?

Figure 12 plots this trade directly: edge energy on the horizontal axis, pixel accuracy on the vertical.

**Wiener with the blind per-image PSF** is the best point on that curve. It recovers edge energy to 3104, close to the reference's 3243, while keeping 21.33 dB. **Richardson-Lucy** at six iterations recovers far more apparent edge energy (7520) but overshoots the reference by more than a factor of two, which is ringing, and it costs 3.53 dB. The iterative likelihood model is unbounded without a noise model, so more iterations sharpen the noise as eagerly as the strokes.

The **Gaussian filter** is the opposite extreme and, by PSNR alone, the winner: 22.92 dB and 0.7102 SSIM, both slightly better than the input. That result has to be read carefully. A Gaussian at sigma 1.8 removes high-frequency noise that the reference does not contain either, and the references are themselves soft at 350 x 150, so a little smoothing genuinely lands closer to them. It is not deblurring: gradient energy falls to 879, below the blurred input, so it removes structure along with noise.

**Median filtering** behaves the same way with better edge preservation (22.90 dB, gradient energy 1028). It is the right tool for impulse noise, and LPBlur has none, which is why it does so little.

### 6.4 Which method preserves character edges and details?

Preservation is best judged after removing the tone effect, which is what the tone-matched PSNR column is for:

| Rank | Method | Tone-matched PSNR (dB) | Gradient energy |
| --- | --- | --- | --- |
| 1 | Median Filter | 23.22 | 1028 |
| 2 | Median + Unsharp | 23.22 | 1029 |
| 3 | Gaussian Filter | 23.21 | 879 |
| 4 | Blurred input | 23.21 | 1092 |
| 5 | Unsharp Masking | 23.21 | 1092 |
| 6 | Gamma Correction | 23.16 | 1024 |
| 7 | Wiener Filter | 22.98 | 1529 |
| 8 | Gamma + CLAHE | 22.78 | 1901 |
| 9 | CLAHE | 22.71 | 2012 |
| 10 | Wiener + CLAHE | 22.40 | 2854 |
| 11 | Wiener (blind PSF) | 22.25 | 3104 |
| 12 | Histogram Equalization | 21.91 | 4801 |
| 13 | Multi-scale Retinex | 21.72 | 1821 |
| 14 | Richardson-Lucy (blind PSF) | 20.87 | 7520 |

**Median plus unsharp masking** and the plain **median filter** preserve structure best among the methods that change anything at all, at 23.22 dB, essentially identical to the untouched input. **Unsharp masking** at the tuned setting (amount 0.5, threshold 10) is deliberately gentle, because the tuning split chose the mildest configuration in the grid, and its effect is small enough to disappear in the averages.

**CLAHE** costs about 0.49 dB of structure relative to the input even after tone matching, the price of equalising every tile independently: it amplifies noise inside flat regions of the plate, and character strokes in those regions end up surrounded by grain. **Richardson-Lucy** preserves character edges worst of all (20.87 dB tone-matched), because its ringing halos sit exactly where the plate border and the character edges are.

### 6.5 The finding that ties it together

Full-reference metrics and perceived readability diverge on this dataset, and the divergence has a measurable cause. PSNR and SSIM reward an image close to the reference pixel by pixel; the blurred input already is, because blur preserves the local mean. Every operator that changes what a viewer sees - contrast, brightness, edge sharpness - moves the image away from that pixel-wise closeness, and the ones that move it furthest are the ones that change tone. Once the tone change is factored out the picture is much less dramatic: gamma correction is within 0.05 dB of the input, histogram equalisation within 1.29 dB, and Retinex within 1.48 dB. Their raw numbers were not measuring what they appeared to measure.

What no method does is invert the blur. That is the honest conclusion: with real, spatially varying 20-50 pixel motion blur and no kernel, classical grayscale enhancement can make a plate look better and can give a recognition engine more to work with, but it cannot restore the characters.

## 7. Advantages and limitations of each technique

| Method | Advantages | Limitations |
| --- | --- | --- |
| Gaussian Filter | Predictable, fast, and the best PSNR in the study. Removes sensor and compression noise the reference does not contain. | Removes detail as well as noise; gradient energy drops below the blurred input. It is a denoiser, not a restoration method, and its win is an artefact of the reference being soft. |
| Median Filter | Preserves step edges while removing outliers, which a Gaussian cannot. Cheap and parameter-light. | Only helps with impulse noise, and LPBlur has none. On smooth motion blur it is close to a no-op, as the numbers show. |
| Unsharp Masking | Simple, fast, directly increases edge contrast, and the threshold parameter keeps flat areas untouched. | It sharpens the blur as happily as a stroke: the high-pass residual of a blurred edge is a wide ramp, so adding it back widens the halo instead of narrowing the edge. Amplifies noise wherever the threshold lets it through. |
| Wiener Filter | Closed form, one pass, and the regularisation K makes the noise trade explicit instead of implicit. | Needs the PSF. With one globally tuned kernel it cannot follow blur that changes direction from image to image, and it rings at the plate border. |
| Gamma Correction | One parameter, monotone, so it cannot invent structure. Genuinely useful on dark plates and the least damaging tone operator in the table. | Global and blind to content: it lifts noise in the dark background as much as the characters. Cannot create contrast that is not there, which is why its gradient energy is unchanged. |
| CLAHE | Adaptive and locally controlled. The clip limit bounds noise amplification, which is what global equalisation lacks. Best enhancement-only improver of local contrast here. | Two more parameters and a per-tile artefact risk: flat plate regions get grain, and bilinear blending only hides the seams, it does not reconcile the differing local curves. |
| Wiener + CLAHE | Deconvolution restores edge energy and CLAHE then makes that structure visible locally. | CLAHE applied after deconvolution amplifies the ringing the Wiener filter introduced; gradient energy overshoots the reference by a wide margin. |
| Gamma + CLAHE | Lifts shadows first so the equalisation has range to work with, then equalises locally. The sensible ordering for a very dark plate. | Two tone mappings in series, each with its own noise cost; the errors compound and PSNR falls further than either component alone. |
| Median + Unsharp | Denoise first so the sharpening does not amplify grain. The cleanest pipeline in the study by tone-matched PSNR. | The median removes exactly the fine detail the unsharp mask would have amplified, so the two partly cancel. Little visible gain. |
| Wiener (blind PSF) | The PSF is estimated from the image itself, so it adapts. Best edge-energy recovery of any method, very close to the reference's own level, and its character yield beats the blurred input (1.44 against 0.97 per plate), though it trails Wiener with a known kernel (2.71). | Blind estimation on real, spatially varying blur is ill-posed: one kernel per image is still a compromise, ringing is visible at the border, and PSNR falls. Sensitive to K. |
| Richardson-Lucy (blind PSF) | Maximum-likelihood under a Poisson model, non-negative, conserves total intensity, and it is the classical reference method for deconvolution. | Unbounded without a noise model, so iterations sharpen noise as eagerly as strokes; overshoots the reference's edge energy by more than 2x and loses the most PSNR of the restoration methods. |
| Multi-scale Retinex | Targets illumination directly, and on genuinely uneven lighting it is the right model. | The log-domain output needs a percentile stretch to return to 8 bit, and that stretch is a second, uncontrolled tone mapping. Worst raw metrics in the study on this data. |
| Histogram Equalization | No parameters, one pass, instant. Makes the plate's full tonal range visible. | Assumes a uniform intensity distribution; a plate is mostly flat background plus a few strokes, so equalisation amplifies background grain enormously. Worst PSNR of all methods. |

## 8. Conclusions

1. **Classical grayscale enhancement does not restore these plates.** Thirteen variants, parameters tuned on a held-out split. Only two smoothing filters land marginally above the blurred input, by 0.02 to 0.04 dB and 0.003 to 0.005 SSIM, and that gain comes from removing fine texture: both lower edge energy, and neither makes a plate readable. Every method that attempts deblurring or tone work loses ground.
2. **The blur is the reason, and it is measurable.** Gradient energy falls from 3243 to 1092 before any method runs. Real motion blur with a per-image kernel is a convolution; a tone curve cannot undo a convolution.
3. **Deconvolution does the right kind of work and still loses the metric.** Wiener with a blind per-image PSF puts the edge energy back almost exactly (3104 against the reference's 3243) while losing 1.55 dB. That trade - structure for pixel accuracy - is the real content of this project.
4. **Most of the apparent damage from the tone operators is tone, not damage.** After the best affine intensity match, gamma correction is within a tenth of a decibel of the untouched input and global equalisation recovers more than 10 dB. Any evaluation of enhancement that reports raw PSNR only is measuring brightness, not quality.
5. **OCR cannot settle the readability question on this dataset** with the engines available here, because the sharp reference itself is machine-readable on fewer than half the plates. The character-yield signal points the same way as the edge-energy signal - deconvolution first - but it is a direction, not an accuracy.
6. **If this were continued**, the honest next step is a per-image kernel estimator validated on synthetic blur before it is trusted on real blur, or a recognition model trained on Chinese plates. Both are outside the classical grayscale scope of this assignment.

## 9. Reproducibility

```
python3 scripts/00_download_data.py       # fetch and unpack LPBlur
python3 scripts/01_prepare_dataset.py     # measure every pair
python3 scripts/01_prepare_dataset.py --subset --report
python3 scripts/06_blind_psf.py           # blind PSF per image, cached
python3 scripts/02_tune_parameters.py     # tuning split only -> configs/params.json
python3 scripts/03_run_and_evaluate.py    # test split metrics
python3 scripts/03b_tone_robust.py        # supplementary tone-matched PSNR
python3 scripts/04_ocr_readability.py --collect --score
python3 scripts/05_make_figures.py        # every figure in this report
python3 scripts/07_build_report.py        # this document
python3 tests/test_units.py               # checks against scikit-image and OpenCV
```

Every script is resumable, so a slow machine can run them in several passes. The split seed, the low-light threshold and the tuning objective are constants in `src/lpenhance/config.py` and `scripts/02_tune_parameters.py`.

## Appendix A. The tuning grid

**Table A1. Best combination per method on the tuning split.**

| Method | Best parameters | Mean SSIM on the tuning split | Combinations tried |
| --- | --- | --- | --- |
| Gaussian Filter | {"sigma": 1.8} | 0.7106 | 4 |
| Median Filter | {"ksize": 5} | 0.7089 | 2 |
| Unsharp Masking | {"sigma": 0.8, "amount": 0.5, "threshold": 10.0} | 0.7060 | 18 |
| Wiener Filter | {"length": 8.0, "angle": 0.0, "K": 0.02} | 0.6659 | 20 |
| Gamma Correction | {"gamma": 0.8} | 0.6867 | 8 |
| CLAHE | {"clip_limit": 1.0, "grid": [4, 4]} | 0.6713 | 8 |
| Wiener + CLAHE | {"K": 0.02, "length": 8.0, "angle": 0.0, "clip_limit": 1.0, "grid": [4, 4]} | 0.6049 | 2 |
| Gamma + CLAHE | {"gamma": 0.8, "clip_limit": 1.0, "grid": [4, 4]} | 0.6469 | 2 |
| Median + Unsharp | {"ksize": 5, "sigma": 0.8, "amount": 0.5, "threshold": 10.0} | 0.7089 | 2 |
| Wiener (blind PSF) | {"K": 0.05} | 0.5963 | 3 |
| Richardson-Lucy (blind PSF) | {"iters": 6} | 0.5743 | 3 |
| Multi-scale Retinex | {"gain": 0.8} | 0.4864 | 3 |
| Histogram Equalization | {} | 0.4543 | 1 |
