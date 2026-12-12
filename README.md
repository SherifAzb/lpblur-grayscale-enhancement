# Grayscale License Plate Image Enhancement on LPBlur

Classical grayscale image processing applied to real, motion-blurred license plates,
evaluated against the sharp reference image that ships with every blurred plate in the
[LPBlur dataset](https://github.com/haoyGONG/LPDGAN) (IJCAI 2024).

Course project for Image Processing. Thirteen methods, all in grayscale, parameters tuned
on a held-out split and frozen before the test split was touched.

---

## The result, up front

**No classical method here is useful deblurring.** Two smoothing filters land marginally above
the blurred input, Gaussian at 22.92 dB and 0.7102 SSIM and median at 22.90 dB and 0.7080,
against 22.88 dB and 0.7049 for the input: a gain of 0.02 to 0.04 dB and 0.003 to 0.005 SSIM.
It is real and repeatable, but it comes from removing fine texture, not from recovering
characters, and both filters lower edge energy (879 and 1028 against 1092). Every method that
attempts deblurring or tone work loses ground. That is the finding, and the project measures
why.

Mean over the 500-pair test split:

| Method | PSNR (dB) | SSIM | MSE | PSNR after tone match (dB) | Edge energy |
| --- | --- | --- | --- | --- | --- |
| Gaussian filter | 22.92 | 0.7102 | 575 | 23.21 | 879 |
| Median filter | 22.90 | 0.7080 | 575 | 23.22 | 1028 |
| Median + unsharp | 22.90 | 0.7080 | 575 | 23.22 | 1029 |
| **Blurred input** | **22.88** | **0.7049** | **576** | **23.21** | **1092** |
| Unsharp masking | 22.88 | 0.7049 | 576 | 23.21 | 1092 |
| Wiener (tuned global PSF) | 22.57 | 0.6646 | 602 | 22.98 | 1529 |
| Wiener (blind per-image PSF) | 21.33 | 0.6001 | 754 | 22.25 | 3104 |
| CLAHE | 19.90 | 0.6703 | 809 | 22.71 | 2012 |
| Gamma correction | 19.78 | 0.6874 | 791 | 23.16 | 1024 |
| Wiener + CLAHE | 19.62 | 0.6040 | 849 | 22.40 | 2854 |
| Richardson-Lucy (blind PSF) | 19.35 | 0.5733 | 1118 | 20.87 | 7520 |
| Gamma + CLAHE | 17.95 | 0.6462 | 1118 | 22.78 | 1901 |
| Multi-scale Retinex | 12.44 | 0.4859 | 5151 | 21.72 | 1821 |
| Histogram equalisation | 11.50 | 0.4537 | 5945 | 21.91 | 4801 |
| *Sharp reference, for scale* | - | - | - | - | *3271* |

Three things in that table matter more than the ranking:

1. **The blur is the reason.** Edge energy falls from 3271 in the reference to 1092 in the
   blurred image before any method runs. Real motion blur with a per-image kernel is a
   convolution, and no tone curve or sharpening operator undoes a convolution.
2. **Deconvolution does the right kind of work and still loses the metric.** Wiener with a
   blind per-image PSF puts edge energy back to 3104, almost exactly the reference's 3271,
   and pays 1.55 dB and 0.10 SSIM for it. Richardson-Lucy overshoots to 7520, which is
   ringing, not recovered detail.
3. **Most of the apparent damage from the tone operators is tone.** After the best affine
   intensity match, gamma correction moves from 19.78 dB to 23.16 dB and histogram
   equalisation from 11.50 dB to 21.91 dB. Raw PSNR of an enhancement method is largely
   measuring brightness.

The full report, with methodology, per-condition tables, OCR study, advantages and
limitations of every technique, is in [`report/report.pdf`](report/report.pdf)
(source: [`report/report.md`](report/report.md)). The deck is
[`presentation/slides.pdf`](presentation/slides.pdf).

**[docs/PIPELINE.md](docs/PIPELINE.md) walks through the whole project stage by stage** -
the data, the degradation, every technique and why it is there, how the metrics are
computed, how to rerun the experiments, and how to read the tables and figures. Start
there if you are reading this repo for the first time.

---

## Dataset

The archive is downloaded from the Google Drive link published in the LPDGAN README:
**10,408** blurred/sharp pairs. Two things differ from the assignment text and are stated
rather than papered over:

- **Resolution.** The assignment says 224 x 112; the released archive is 350 x 150. The
  paper describes 224 x 112 as its training crop size. Images are kept at native size and
  never resized.
- **Condition labels.** The paper reports 5672 normal-light and 4616 low-light pairs
  (1000 in rain), but the release ships no per-image label file. Low-light is *inferred*
  from measured luma: the threshold is the 44.87th percentile of mean sharp luma
  (85.82 grey levels), chosen so the inferred share equals the paper's 44.9 percent. Rain
  cannot be separated reliably, so no rain claim is made.

Working subset: **600 pairs** drawn in ten blur-severity strata, split into **100 tuning**
and **500 test**. The subset matches the whole release on every statistic (blurred PSNR
22.85 vs 22.88 dB, SSIM 0.7051 vs 0.7046), which is the evidence that it is representative.

Grayscale conversion is ITU-R BT.601 luma, `Y = 0.299 R + 0.587 G + 0.114 B`, applied by one
function to both members of every pair.

---

## Methods

Eight single operators, three pipelines, two blind-deconvolution methods.

| Method | Family | Implementation |
| --- | --- | --- |
| Histogram equalisation | global contrast | CDF mapping, `cdf_min` subtraction |
| CLAHE | local contrast | written from scratch: tile histograms, clipping, redistribution, per-tile LUTs, bilinear blending |
| Gamma correction | point | power law |
| Multi-scale Retinex | illumination | log-domain, three Gaussian scales, percentile stretch |
| Unsharp masking | sharpening | `x + amount * (x - G_sigma * x)` with a grey-level threshold |
| Gaussian filter | smoothing | denoising baseline |
| Median filter | smoothing | order-statistic baseline |
| Wiener filter | restoration | frequency domain, motion PSF and `K` tuned on the tuning split |
| Wiener (blind PSF) | restoration | same filter, PSF estimated per image by blind Richardson-Lucy |
| Richardson-Lucy (blind PSF) | restoration | multiplicative ML update with the blind per-image PSF |
| Gamma + CLAHE | pipeline | shadow lift then local equalisation |
| Median + unsharp | pipeline | denoise then sharpen |
| Wiener + CLAHE | pipeline | deconvolve then local equalisation |

CLAHE is checked against OpenCV (correlation above 0.99 on real plates) and SSIM is checked
against scikit-image (agreement better than 1e-6) in `tests/test_units.py`.

### The protocol

The assignment forbids tuning on the test images, so:

1. Every parameter is chosen on the **100-pair tuning split** by grid search maximising mean
   SSIM. The full grid, losers included, is in `results/metrics/tuning_grid.csv`.
2. Winners are frozen in `configs/params.json`, which is the only parameter source for the
   evaluation, the figures, the report and the demo app.
3. Frozen parameters are applied unchanged to the **500-pair test split**.
4. Blind PSFs are estimated from each blurred image alone. The sharp reference is never read
   while estimating a PSF.

---

## Repository layout

```
src/lpenhance/        library: io_utils, methods, kernels, metrics, ocr, config
scripts/              numbered pipeline steps, each resumable
 00_download_data.py      fetch and unpack LPBlur
 01_prepare_dataset.py    measure every pair, build the subset, write grey PNGs
 02_tune_parameters.py    tuning split only -> configs/params.json
 03_run_and_evaluate.py   test-split PSNR / SSIM / MSE / MAE / edge energy / timing
 03b_tone_robust.py       supplementary PSNR after affine tone match
 04_ocr_readability.py    tesseract readability study
 05_make_figures.py       every figure in the report
 06_blind_psf.py          blind PSF per image, cached and shared
 07_build_report.py       report/report.md from the measured CSVs
 08_build_pdf.sh          report PDF
 09_build_deck.py         presentation
configs/params.json   the frozen parameters
results/
 metrics/            every raw measurement as CSV
 tables/             summary tables
 figures/            35 figures, including 12 before/after examples
report/               report.md, report.pdf, style.css
presentation/         slides.pptx, slides.pdf
tests/test_units.py   correctness checks against scikit-image and OpenCV
app/                  Streamlit demo (see below)
```

---

## Running it

```bash
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` runs the whole pipeline end to end. Every step is resumable, so a slow machine
can interrupt and re-run it; `scripts/01_prepare_dataset.py` measures 10,408 pairs and takes
a few minutes on one core.

To skip the dataset scan and go straight to the results, the metrics, figures and report in
this repository are already committed.

---

## Streamlit demo

An interactive page where you pick a plate from the test split (or upload your own) and see
the blurred input, the sharp reference and every enhancement method side by side, with its
PSNR, SSIM and MSE under each panel. It loads `configs/params.json`, so it uses exactly the
same frozen parameters as the evaluation - there is no tuning in the app.

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

---

## Limitations, stated plainly

- OCR cannot settle the readability question on this dataset with the engines available
  here: the sharp reference itself yields a four-or-more-character OCR string on only 62 of
  150 sampled plates. The character-yield signal points the same way as the edge-energy
  signal, but it is a direction, not an accuracy, and no recognition accuracy is claimed.
- Blind PSF estimation on real, spatially varying motion blur is ill-posed. One kernel per
  image is a compromise, and the cepstral estimator implemented in `lpenhance.kernels` was
  measured on synthetic blur and was not reliable enough to ship as the method, which is why
  the shipped Wiener filter uses a tuned global kernel and the blind variants use alternating
  Richardson-Lucy instead.
- Full-reference metrics penalise any change of tone. Every conclusion here that depends on
  PSNR is reported next to the tone-matched PSNR for exactly that reason.

## Dataset citation

```
@inproceedings{gong2024lpblur,
  title={A Dataset and Model for Realistic License Plate Deblurring},
  author={Gong, Haoyan and Feng, Yuzheng and Zhang, Zhenrong and Hou, Xianxu and
          Liu, Jingxin and Huang, Siqi and Liu, Hongbin},
  booktitle={IJCAI},
  year={2024}
}
```
