# How this project works, stage by stage

This is the walkthrough for presenting the project. It follows the data from the
raw archive to the numbers in the report, and says what each script does, why the
method is there, and how to read the results.

Everything below is reproducible: `./run_all.sh` runs the whole chain, and every
script is resumable so a slow machine can stop and continue.

---

## 0. The one-paragraph version

We take pairs of licence plate images, one blurred and one sharp, from the LPBlur
dataset. We convert both to greyscale with the same luminance formula, apply
thirteen classical enhancement and restoration methods to the blurred one, and
measure how close each result gets to the sharp reference using PSNR, SSIM and
MSE. We also measure how much edge structure each method carries, and whether an
OCR engine can read the result. The headline result is that no classical method here
is useful deblurring: only two smoothing filters land marginally above the blurred input
(0.02-0.04 dB, by removing fine texture), and every method that attempts deblurring or tone
work loses ground. The project explains
why with measurements rather than opinion.

---

## 1. The data: what LPBlur is and how we use it

**The dataset.** LPBlur (IJCAI 2024) is 10,408 pairs of cropped licence plates
taken with a dual-camera rig: one camera exposes long enough to blur, the other
short enough to stay sharp. Both are cropped with the same coordinates, so every
blurred image has a pixel-aligned sharp partner. That alignment is what makes the
project measurable at all: without a reference there is nothing to compute PSNR
against.

**What we keep.** The release ships `LPBlur/blur` and `LPBlur/sharp` with matching
file names. We never resize; the archive is 350x150 per plate even though the
paper describes 224x112 training crops, and the report says so.

**The subset.** Scanning 10,408 pairs is cheap but evaluating thirteen methods on
all of them is not, so `scripts/01_prepare_dataset.py` measures every pair and
draws a stratified subset of 600: ten strata by blur severity, so the sample
covers the whole degradation range instead of clustering in the middle. It then
splits those 600 into 100 tuning pairs and 500 test pairs, repeating the split
inside each stratum.

**Why stratified.** A random draw would over-represent the middle of the severity
distribution, and the methods that matter for hard plates would look better than
they are.

---

## 2. Greyscale: one transform, applied twice

The assignment requires the same luminance transform for the blurred image and the
reference. `lpenhance/io_utils.py` has exactly one:

```
Y = 0.299 R + 0.587 G + 0.114 B      (ITU-R BT.601 luma, on sRGB)
```

`rgb_to_gray` rounds to the nearest integer and stores 8-bit grey. Every other
module calls it, so there is no second definition anywhere in the project. If the
two members of a pair were converted differently, every metric would be measuring
the difference in conversion rather than the difference in degradation.

---

## 3. The degradation, measured rather than assumed

`scripts/01_prepare_dataset.py` records, for every pair: blurred PSNR, SSIM, MSE
and MAE against the reference, mean and standard deviation of both images, and
gradient energy (mean squared Sobel magnitude) of both.

Three numbers from that scan drive the whole report:

- Gradient energy falls from about 3271 in the reference to about 1086 in the
  blurred image. Roughly two thirds of the edge structure is gone before any
  method runs.
- Mean intensity is a continuum from about 10 to 220, not two clusters. That is
  why the low-light split is defined by a stated percentile rather than by a
  natural gap in the data.
- PSNR and SSIM disagree about which plates are hard, so both are reported.

**The low-light split.** The release has no per-image condition labels. We infer
one: a plate is low-light when the mean luma of its sharp reference is below
85.82, which is the 44.87th percentile of that measurement, chosen so the inferred
share matches the 44.9 percent the dataset paper reports. It is labelled as
inferred everywhere it appears.

---

## 4. The methods, and why each one is in the study

Each method answers a different hypothesis about what is wrong with the image.
`lpenhance/methods.py` implements all of them; none is a library call.

| Method | The hypothesis it tests | How it works |
| --- | --- | --- |
| Histogram equalisation | the plate is badly exposed | map every pixel through the cumulative histogram |
| CLAHE | the plate is badly exposed *locally* | equalise per tile with clipped histograms, blend bilinearly |
| Gamma correction | the plate is too dark | pointwise power law |
| Multi-scale Retinex | the *illumination* is uneven | subtract log illumination estimated at three scales |
| Unsharp masking | the plate is soft | add back a scaled high-pass residual |
| Gaussian filter | the problem is noise | isotropic low-pass |
| Median filter | the problem is impulse noise | order statistic |
| Wiener filter | the blur is a known convolution | frequency-domain inverse filter with regularisation |
| Wiener, blind PSF | the blur is a convolution we must estimate | same filter, PSF estimated per image |
| Richardson-Lucy, blind PSF | same, with a Poisson noise model | iterative maximum-likelihood deconvolution |
| Gamma + CLAHE | dark *and* flat | shadow lift, then local equalisation |
| Median + unsharp | noisy *and* soft | denoise, then sharpen |
| Wiener + CLAHE | blurred *and* flat | deconvolve, then local equalisation |

**CLAHE** is written out in full because it is the method the assignment names and
because the internals matter: per-tile histograms, clipping at
`clip_limit * tile_area / 256`, redistribution of the clipped mass, a per-tile CDF
lookup table, and bilinear interpolation between the four nearest tables. It is
checked against OpenCV's implementation in the tests.

**The Wiener filter** is `F = conj(H) / (|H|^2 + K) * G`, with reflect padding so
the FFT's circular convolution does not wrap the plate border into the result.
`K` is the noise-to-signal ratio and is the parameter that decides how much
deconvolution to apply.

**Blind deconvolution** estimates the PSF from the blurred image alone, by
alternating Richardson-Lucy updates of the image and of the PSF (Ayers-Dainty) on
a 15x15 support. The sharp reference is never read while estimating it. This is
the part that has to be true for the comparison to be valid, and it is why the
PSF cache is a separate script.

---

## 5. The protocol that keeps the numbers honest

This is the part of the project that is easiest to get wrong.

1. `scripts/02_tune_parameters.py` reads **only** the 100 tuning pairs. For each
   method it walks the parameter grid, scores every combination by mean SSIM
   against the sharp reference, and keeps the winner.
2. The winners are written to `configs/params.json` and frozen.
3. `scripts/03_run_and_evaluate.py` applies those frozen parameters to the 500
   test pairs. It never reads the tuning results, and no parameter is adjusted
   after a test number is seen.
4. The whole tuning grid, losers included, is written to
   `results/metrics/tuning_grid.csv` so the choice can be audited.

The blind-deconvolution PSFs are estimated per image, which is not tuning: no
ground truth is involved, only the blurred image itself. The scalar parameters
that surround them (RL iterations, Wiener `K`) are tuned on the tuning split.

---

## 6. The metrics, and what each one can and cannot tell you

- **MSE** - mean squared pixel difference. Simple, and dominated by a few bad
  pixels.
- **PSNR** - `10 log10(255^2 / MSE)`. Same information as MSE on a log scale, and
  it rewards staying close to the reference pixel by pixel.
- **SSIM** - structural similarity, 11x11 Gaussian window, sigma 1.5, K1 0.01,
  K2 0.03, mean over all windows. Compares local mean, variance and covariance, so
  it is less sensitive to a global brightness shift than PSNR, but not immune.
- **MAE** - mean absolute error, reported because it is less sensitive to a few
  saturated pixels than MSE.
- **Gradient energy** - mean squared Sobel magnitude. Not a full-reference metric:
  it measures how much edge structure an image carries, which is what a human
  reads characters from. It is how we show that deconvolution puts edge energy
  back even when PSNR falls.
- **PSNR after affine tone match** - supplementary. Each result is mapped onto the
  reference with the least-squares fit `ref = alpha * est + beta`, and PSNR is
  computed on that. This separates "changed the brightness" from "destroyed the
  structure", which matters because most enhancement methods change brightness by
  design.

The SSIM implementation is checked against scikit-image to better than 1e-6 in
`tests/test_units.py`. That check is what justifies trusting the SSIM column.

---

## 7. The OCR study, and why it is reported as a negative result

`scripts/04_ocr_readability.py` runs tesseract on the blurred image, on every
enhanced version and on the sharp reference, then scores each against the OCR
string of the reference. The engine is English-only, restricted to upper-case
letters and digits, on an Otsu-binarised and inverted image at three times scale;
the Chinese province character is outside the model and is not scored.

The result is that the reference itself yields a four-or-more-character string on
only 62 of 150 sampled plates, so a character error rate near 1.0 measures the
engine failing, not the enhancement failing. The project reports that plainly and
does not claim a recognition accuracy. The one surviving signal is character
yield: deconvolution gives the engine more to bite on.

---

## 8. The results, and how to read them

**Table 3 of the report** is the main table: mean PSNR, SSIM, MSE, MAE,
tone-matched PSNR and gradient energy per method, sorted by PSNR. Read it like
this:

- The blurred input row is the bar every method has to clear on PSNR and SSIM.
- The tone-matched column is the fairer comparison for the methods that change
  brightness.
- The gradient energy column tells you whether a method added structure or
  removed it. Compare it against the reference's 3271.

**Figure 12** plots the trade directly: edge energy on the x axis, PSNR on the y.
The ideal corner is bottom-right - lots of structure, no pixel damage - and no
method reaches it. Wiener with the blind PSF is the closest on structure;
Richardson-Lucy overshoots past the reference's own edge energy, which is ringing.

**Figure 13** shows why, at 2x: the characters sharpen and the plate border rings.

**Figures 5 and 6** are the twelve worked examples, each plate through all
thirteen methods with its own PSNR and SSIM, plus 3x crops where a human can
actually judge the characters.

---

## 9. How to run it

```bash
pip install -r requirements.txt
./run_all.sh
```

Individually, in order:

```bash
python3 scripts/00_download_data.py        # fetch and unpack LPBlur
python3 scripts/01_prepare_dataset.py      # measure every pair
python3 scripts/01_prepare_dataset.py --subset --report
python3 scripts/06_blind_psf.py            # blind PSF per image, cached
python3 scripts/02_tune_parameters.py      # tuning split only
python3 scripts/03_run_and_evaluate.py     # test split
python3 scripts/03b_tone_robust.py         # supplementary tone-matched PSNR
python3 scripts/04_ocr_readability.py --collect --score
python3 scripts/05_make_figures.py
python3 scripts/07_build_report.py
bash   scripts/08_build_pdf.sh
python3 scripts/09_build_deck.py
python3 tests/test_units.py
```

The Streamlit demo:

```bash
streamlit run app/streamlit_app.py
```

---

## 10. File-by-file map

| Path | What it is |
| --- | --- |
| `src/lpenhance/config.py` | every path and constant, so no script hard-codes one |
| `src/lpenhance/io_utils.py` | image loading and the single BT.601 grey transform |
| `src/lpenhance/methods.py` | the thirteen methods and the registry the scripts iterate over |
| `src/lpenhance/kernels.py` | motion PSFs, cepstral estimate, Wiener, Richardson-Lucy, blind RL |
| `src/lpenhance/metrics.py` | MSE, MAE, PSNR, SSIM, gradient energy, Levenshtein |
| `src/lpenhance/ocr.py` | the tesseract wrapper and its preprocessing |
| `scripts/00_download_data.py` | fetches and unpacks the dataset |
| `scripts/01_prepare_dataset.py` | measures all pairs, builds the subset, writes the grey PNGs |
| `scripts/02_tune_parameters.py` | tuning split only, writes `configs/params.json` |
| `scripts/03_run_and_evaluate.py` | test-split metrics, one row per image and method |
| `scripts/03b_tone_robust.py` | supplementary tone-matched PSNR |
| `scripts/04_ocr_readability.py` | OCR collection and scoring |
| `scripts/05_make_figures.py` | every figure in the report |
| `scripts/06_blind_psf.py` | per-image blind PSF, cached for both deconvolution methods |
| `scripts/07_build_report.py` | assembles `report/report.md` from the CSVs |
| `scripts/08_build_pdf.sh` | renders the report PDF |
| `scripts/09_build_deck.py` | builds the presentation |
| `configs/params.json` | the frozen parameters, the only source for evaluation and the app |
| `results/metrics/*.csv` | every raw measurement |
| `results/figures/*.png` | every figure, regenerated by script |
| `report/report.md`, `report/report.pdf` | the report, source and rendered |
| `presentation/slides.pptx`, `slides.pdf` | the deck, source and rendered |
| `app/streamlit_app.py` | the interactive demo |
| `tests/test_units.py` | correctness checks against scikit-image and OpenCV |

---

## 11. What the project does not claim

- It does not claim that any method improves the plates. None does, on the
  full-reference metrics.
- It does not claim a recognition accuracy. The OCR engine cannot read the
  reference reliably enough for that.
- It does not claim a rain subset. The release has no labels and rain cannot be
  separated reliably from image statistics.
- It does not use deep learning. The assignment allows it as an extension only,
  and the classical comparison is the point.
