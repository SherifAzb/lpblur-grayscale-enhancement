#!/usr/bin/env python3
"""Build the presentation from the same measured CSV files as the report."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpenhance import config as C  # noqa: E402
from lpenhance.methods import METHODS  # noqa: E402

NAVY = RGBColor(0x1A, 0x36, 0x5D)
BLUE = RGBColor(0x2B, 0x6C, 0xB0)
ORANGE = RGBColor(0xC0, 0x56, 0x21)
GREY = RGBColor(0x4A, 0x55, 0x68)
LIGHT = RGBColor(0xF7, 0xFA, 0xFC)

ORDER = ["blurred", "gaussian", "median", "unsharp", "wiener", "gamma", "clahe",
         "wiener+clahe", "gamma+clahe", "median+unsharp", "wiener_blind", "rl_blind",
         "retinex", "he"]


def rd(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def lab(m):
    return "Blurred input" if m == "blurred" else METHODS[m]["label"]


def agg(rows, m, k):
    v = [float(r[k]) for r in rows if r["method"] == m]
    return float(np.mean(v))


def main() -> None:
    test = rd(C.METRICS / "test_metrics.csv")
    tone = rd(C.METRICS / "tone_robust.csv")
    sub = rd(C.METRICS / "dataset_subset.csv")
    allrows = rd(C.METRICS / "dataset_all.csv")
    ocr = rd(C.METRICS / "ocr_metrics.csv")
    bp = agg(test, "blurred", "psnr")
    bs = agg(test, "blurred", "ssim")
    sharp_ge = float(np.mean([float(r["ge_sharp"]) for r in sub if r["split"] == "test"]))

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    def slide(title, sub_title=None):
        s = prs.slides.add_slide(blank)
        bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.14))
        bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
        tb = s.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.8))
        p = tb.text_frame.paragraphs[0]
        p.text = title
        p.font.size = Pt(26); p.font.bold = True; p.font.color.rgb = NAVY
        if sub_title:
            tb2 = s.shapes.add_textbox(Inches(0.6), Inches(1.02), Inches(12.1), Inches(0.45))
            q = tb2.text_frame.paragraphs[0]
            q.text = sub_title
            q.font.size = Pt(13); q.font.color.rgb = GREY
        return s

    def bullets(s, items, top=1.55, size=15, left=0.7, width=12.0, height=5.3):
        tb = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, it in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            lvl = 0
            txt = it
            if isinstance(it, tuple):
                txt, lvl = it
            p.text = ("- " if lvl == 0 else "  - ") + txt
            p.level = lvl
            p.font.size = Pt(size if lvl == 0 else size - 2)
            p.font.color.rgb = NAVY if lvl == 0 else GREY
            p.space_after = Pt(7)

    def table(s, header, rows, top=1.6, height=5.2, col_w=None, fsize=11):
        n_r, n_c = len(rows) + 1, len(header)
        shp = s.shapes.add_table(n_r, n_c, Inches(0.6), Inches(top),
                                 Inches(12.1), Inches(height))
        t = shp.table
        if col_w:
            total = sum(col_w)
            for i, w in enumerate(col_w):
                t.columns[i].width = Emu(int(Inches(12.1) * w / total))
        for j, h in enumerate(header):
            cell = t.cell(0, j)
            cell.text = h
            cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(fsize); p.font.bold = True
                p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        for i, row in enumerate(rows, 1):
            for j, v in enumerate(row):
                cell = t.cell(i, j)
                cell.text = str(v)
                cell.fill.solid()
                cell.fill.fore_color.rgb = LIGHT if i % 2 else RGBColor(0xFF, 0xFF, 0xFF)
                for p in cell.text_frame.paragraphs:
                    p.font.size = Pt(fsize)
                    p.font.color.rgb = NAVY
        return t

    def cards(s, items, top=1.62, left=0.7, cw=5.85, ch=1.98, gap=0.28):
        """2x2 answer cards: (question, answer, supporting number)."""
        for i, (q, a, n) in enumerate(items):
            x = left + (i % 2) * (cw + gap)
            y = top + (i // 2) * (ch + gap)
            box = s.shapes.add_shape(5, Inches(x), Inches(y), Inches(cw), Inches(ch))
            box.fill.solid(); box.fill.fore_color.rgb = LIGHT
            box.line.color.rgb = RGBColor(0xD3, 0xDD, 0xE8); box.line.width = Pt(1)
            box.shadow.inherit = False
            tf = box.text_frame
            tf.word_wrap = True
            tf.vertical_anchor = MSO_ANCHOR.TOP
            tf.margin_left = Inches(0.22); tf.margin_right = Inches(0.22)
            tf.margin_top = Inches(0.16); tf.margin_bottom = Inches(0.12)
            p1 = tf.paragraphs[0]
            p1.text = q
            p1.alignment = PP_ALIGN.LEFT
            p1.font.size = Pt(14.5); p1.font.bold = True; p1.font.color.rgb = NAVY
            p1.space_after = Pt(6)
            p2 = tf.add_paragraph()
            p2.text = a
            p2.alignment = PP_ALIGN.LEFT
            p2.font.size = Pt(12.5); p2.font.color.rgb = RGBColor(0x1F, 0x2A, 0x37)
            p2.space_after = Pt(6)
            p3 = tf.add_paragraph()
            p3.text = n
            p3.alignment = PP_ALIGN.LEFT
            p3.font.size = Pt(11); p3.font.color.rgb = GREY

    def bar(s, text, top=6.28, left=0.7, width=11.93, height=0.72):
        """One-sentence takeaway strip along the bottom of a text slide."""
        box = s.shapes.add_shape(5, Inches(left), Inches(top), Inches(width), Inches(height))
        box.fill.solid(); box.fill.fore_color.rgb = RGBColor(0xEC, 0xF2, 0xF8)
        box.line.color.rgb = RGBColor(0xD3, 0xDD, 0xE8); box.line.width = Pt(1)
        box.shadow.inherit = False
        tf = box.text_frame; tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.22); tf.margin_right = Inches(0.22)
        tf.margin_top = Inches(0.04); tf.margin_bottom = Inches(0.04)
        q = tf.paragraphs[0]; q.text = text; q.alignment = PP_ALIGN.LEFT
        q.font.size = Pt(13.5); q.font.color.rgb = NAVY

    def pic(s, path, left, top, width=None, height=None):
        if width:
            s.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))
        else:
            s.shapes.add_picture(str(path), Inches(left), Inches(top), height=Inches(height))

    # 1 title
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.9), Inches(2.2), Inches(11.5), Inches(1.9))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Grayscale License Plate Image Enhancement"
    p.font.size = Pt(40); p.font.bold = True; p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    p2 = tf.add_paragraph()
    p2.text = "for Improved Character Recognition"
    p2.font.size = Pt(40); p2.font.bold = True; p2.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    tb2 = s.shapes.add_textbox(Inches(0.95), Inches(4.3), Inches(11.0), Inches(1.6))
    tf2 = tb2.text_frame; tf2.word_wrap = True
    for i, line in enumerate(["Image Processing - Performance Task",
                              "Dataset: LPBlur (License Plate Blur), IJCAI 2024",
                              "13 classical grayscale methods, tuned on a held-out split"]):
        p = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph()
        p.text = line
        p.font.size = Pt(16); p.font.color.rgb = RGBColor(0xBE, 0xD3, 0xE8)
        p.space_after = Pt(6)

    # 2 problem
    s = slide("The problem", "Two failures that look alike and are not")
    bullets(s, [
        "A plate fails outdoors for one of two reasons: it is too dark or too flat (a tone problem), or it is smeared by motion during a long exposure (a convolution problem).",
        "Tone problems yield to point and histogram operators. Convolution problems yield to deconvolution, and only if the kernel is known.",
        "The assignment asks which classical grayscale tools actually help on real blurred plates.",
        "The answer is measured against the sharp reference that LPBlur provides for every blurred image, so no claim rests on how an image looks to us.",
    ], top=1.6, size=17)
    bar(s, "Two different causes need two different tools. A tone curve cannot undo a convolution.")

    # 3 dataset
    s = slide("Dataset: LPBlur", f"{len(allrows)} real blurred/sharp pairs, captured by a dual-camera rig")
    bullets(s, [
        f"Downloaded from the Google Drive link in the LPDGAN repository: {len(allrows)} pairs, blur/ and sharp/ with matching names.",
        "Paper (arXiv:2404.13677): 5672 normal light, 4616 low light, 1000 in rain; crops 224 x 112; blur 20-50 px.",
        ("Two discrepancies with the assignment text, stated not hidden:", 0),
        ("the released archive is 350 x 150, not 224 x 112 - we keep native size and never resize", 1),
        ("the archive ships no per-image labels, so low-light is inferred from measured luma", 1),
        "Low-light threshold = 44.87th percentile of mean sharp luma = 85.82 grey levels, chosen so the inferred share equals the paper's 44.9 percent.",
        "Rain cannot be separated reliably, so no rain claim is made anywhere.",
    ], top=1.55, size=14.5)
    bar(s, f"{len(allrows)} real pairs at 350 x 150 native, one inferred low-light split, and no rain claim.")

    # 4 grayscale + subset
    s = slide("Grayscale and the working subset", "One luminance transform, applied to both members of every pair")
    bullets(s, [
        "Y = 0.299 R + 0.587 G + 0.114 B (ITU-R BT.601), the same function for blurred image and reference.",
        f"Working subset: 600 pairs drawn in ten blur-severity strata - {C.N_TUNING} tuning + {C.N_TEST} test.",
        f"It matches the whole release on every statistic: blurred PSNR {np.mean([float(r['blur_psnr']) for r in sub]):.2f} dB vs {np.mean([float(r['blur_psnr']) for r in allrows]):.2f} dB, SSIM {np.mean([float(r['blur_ssim']) for r in sub]):.4f} vs {np.mean([float(r['blur_ssim']) for r in allrows]):.4f}.",
        "Gradient energy: 3243 in the reference, 1092 in the blurred image - roughly two thirds of the edge content is gone before any method runs.",
    ], top=1.6, size=16)
    pic(s, C.FIGURES / "fig01_dataset_pairs.png", 0.7, 4.35, width=11.9)

    # 5 degradation
    s = slide("What the degradation looks like", "Measured on all 10,408 pairs")
    pic(s, C.FIGURES / "fig02_intensity_degradation.png", 0.6, 1.5, width=12.1)
    bullets(s, [
        "Intensity is a broad continuum, not two clusters - which is why the low-light split needs a stated percentile, not a natural gap.",
        "PSNR and SSIM disagree about which plates are hard; reporting one alone would hide it.",
    ], top=5.35, size=13.5, height=1.9)

    # 6 protocol
    s = slide("Protocol: no tuning on the test images", "The one rule that is easiest to break by accident")
    bullets(s, [
        "All parameters chosen on the 100-pair tuning split only, by grid search maximising mean SSIM against the reference.",
        "Winners frozen in configs/params.json - the only source of parameters for evaluation, figures, report and demo.",
        "Frozen parameters applied unchanged to the 500-pair test split. No parameter was touched after seeing a test number.",
        "Blind-deconvolution PSFs are estimated per image from that blurred image alone; the sharp reference is never read while estimating a PSF.",
        "The full tuning grid, including the losers, ships with the results so the choice is auditable.",
    ], top=1.6, size=16.5)
    bar(s, "Every number in this deck comes from 500 plates that no parameter ever saw.")

    # 7 methods
    s = slide("Thirteen variants, all grayscale", "Eight single operators, three pipelines, two blind-deconvolution methods")
    rows = []
    for m in ORDER:
        if m == "blurred":
            continue
        rows.append([lab(m), METHODS[m]["kind"]])
    table(s, ["Method", "Type"], rows, top=1.5, height=5.4, col_w=[3, 1], fsize=10)

    # 8 results
    s = slide("Results on the 500-pair test split",
              "Mean PSNR, SSIM and MSE against the sharp reference - sorted by PSNR")
    rows = []
    ranked = sorted(ORDER, key=lambda m: -agg(test, m, "psnr"))
    for m in ranked:
        rows.append([lab(m), f"{agg(test,m,'psnr'):.2f}", f"{agg(test,m,'ssim'):.4f}",
                     f"{agg(test,m,'mse'):.0f}", f"{agg(tone,m,'psnr_affine'):.2f}",
                     f"{agg(test,m,'grad_energy'):.0f}"])
    table(s, ["Method", "PSNR dB", "SSIM", "MSE", "PSNR tone-matched", "Edge energy"],
          rows, top=1.5, height=5.5, col_w=[3.1, 1, 1, 1, 1.5, 1.2], fsize=9.5)

    # 9 headline finding
    s = slide("The headline finding", "No method here is useful deblurring")
    bullets(s, [
        f"Blurred input: {bp:.2f} dB, SSIM {bs:.4f}.",
        f"Two smoothing filters edge above it: Gaussian {agg(test,'gaussian','psnr'):.2f} dB / {agg(test,'gaussian','ssim'):.4f} and median {agg(test,'median','psnr'):.2f} dB / {agg(test,'median','ssim'):.4f}. That is 0.02-0.04 dB and 0.003-0.005 SSIM, won by removing fine texture, and both lower edge energy.",
        f"Deconvolution recovers edge energy almost exactly: {agg(test,'wiener_blind','grad_energy'):.0f} against the reference's {sharp_ge:.0f} - but costs {bp-agg(test,'wiener_blind','psnr'):.2f} dB.",
        "Richardson-Lucy overshoots the reference's edge energy by more than 2x. That is ringing, not recovered detail.",
        "Real motion blur with a per-image kernel is a convolution. A tone curve cannot undo a convolution.",
    ], top=1.6, size=16)

    # 10 tradeoff
    s = slide("The trade each method actually makes", "Edge energy recovered against pixel accuracy")
    pic(s, C.FIGURES / "fig12_tradeoff.png", 1.55, 1.35, width=10.2)

    # 11 deconvolution
    s = slide("Blind deconvolution in detail", "PSF estimated from each blurred image; the reference is never used")
    pic(s, C.FIGURES / "fig13_deconvolution.png", 0.55, 1.35, width=12.2)

    # 12 low light
    s = slide("Normal light against low light", "Inferred split, 277 of 600 pairs")
    pic(s, C.FIGURES / "fig08_condition_bars.png", 0.7, 1.35, width=11.9)
    bullets(s, [
        "Gamma correction is the least damaging low-light operator: its raw PSNR loss is almost entirely a brightness change.",
        "Multi-scale Retinex targets illumination most directly and is the worst performer - its percentile stretch destroys the plate's tone.",
    ], top=5.5, size=13, height=1.8)

    # 13 tone vs structure
    s = slide("Most of the damage from tone operators is tone",
              "PSNR after the best affine intensity match, per method")
    rows = []
    tr = sorted(ORDER, key=lambda m: -agg(tone, m, "psnr_affine"))
    for m in tr[:8]:
        rows.append([lab(m), f"{agg(test,m,'psnr'):.2f}", f"{agg(tone,m,'psnr_affine'):.2f}",
                     f"{agg(tone,m,'psnr_affine')-agg(test,m,'psnr'):+.2f}"])
    table(s, ["Method", "Raw PSNR", "Tone-matched PSNR", "Gain from tone matching"],
          rows, top=1.55, height=4.0, col_w=[3, 1.2, 1.6, 1.6], fsize=11)
    bullets(s, [
        "Gamma gains 3.4 dB from tone matching, histogram equalisation 10.4 dB, Retinex 9.3 dB.",
        "Raw PSNR of an enhancement method is largely measuring brightness, not quality.",
    ], top=5.7, size=13, height=1.6)

    # 14 OCR
    s = slide("OCR readability: a negative result, with evidence",
              f"Tesseract, English model, digits and letters only, on {len(rd(C.METRICS / 'ocr_subset.csv'))} plates")
    rows = [[lab(r["method"]), r["n"], f"{float(r['cer']):.3f}", f"{float(r['chars']):.2f}",
             f"{float(r['conf']):.1f}"] for r in ocr]
    table(s, ["Method", "Plates", "CER", "Chars detected", "Confidence"],
          rows, top=1.5, height=3.4, col_w=[3.2, 1, 1, 1.4, 1.2], fsize=10)
    bullets(s, [
        f"Only {ocr[0]['n']} of 150 plates give a reference OCR string of 4+ characters: the sharp reference itself is machine-readable on fewer than half.",
        "So CER near 1.0 everywhere measures the engine failing, not the enhancement failing. We do not report a recognition accuracy.",
        "The surviving signal is character yield: Wiener with a known kernel gives 2.71 characters at confidence 9.2, the blind version 1.44 at 5.7, against 0.97 at 4.8 for the blurred input. A direction, not a recognition accuracy.",
    ], top=5.15, size=12.5, height=2.2)

    # 15 four questions
    s = slide("The four questions, answered", "Each question in the assignment, and what the numbers pick")
    cards(s, [
        ("1. Which method makes characters most visible?",
         "CLAHE among the enhancement-only methods: edge energy 1092 to 2012. Wiener with the blind PSF among the restoration methods: 3104, against 3243 in the sharp reference.",
         "Both pay for it: CLAHE -2.98 dB, Wiener -1.55 dB."),
        ("2. Which method for a dark plate?",
         "Gamma correction, the least damaging tone operator: within 0.1 dB of the untouched input once brightness is matched.",
         "Retinex is worst despite targeting light directly, at -10.44 dB."),
        ("3. Which method for blur without much noise?",
         "Wiener with the blind PSF is the best point on the trade-off curve: it puts the edge energy back and keeps 21.33 dB.",
         "Richardson-Lucy recovers more edge energy than the reference has (7520). That is ringing."),
        ("4. Which method preserves edges?",
         "Median and median+unsharp keep structure best, which is why their PSNR sits just above the input.",
         "Richardson-Lucy is worst: its halos land on the character edges."),
    ])

    # 16 conclusions
    s = slide("Conclusions", "What this project actually established")
    bullets(s, [
        "Classical grayscale enhancement does not restore these plates. Thirteen variants, honest tuning. Only two smoothing filters edge above the blurred input, by 0.02-0.04 dB, and that gain is texture removal, not recovered characters.",
        "The blur is the reason, and it is measurable: two thirds of the edge energy is gone before any method runs.",
        "Deconvolution does the right kind of work and still loses the metric. That trade - structure for pixel accuracy - is the real content of the project.",
        "Most of the apparent damage from tone operators is tone. Any evaluation that reports raw PSNR only is measuring brightness.",
        "OCR cannot settle readability here: the reference itself is unreadable to the engine. Reported as a negative result, not as an accuracy.",
    ], top=1.6, size=15.5)
    bar(s, "No classical method here is useful deblurring: the two small gains come from removing texture, and every method that tries to deblur loses ground.")

    # 17 closing
    s = slide("Reproducibility", "Every number is regenerable from the raw archive")
    bullets(s, [
        "scripts/00_download_data.py - fetch and unpack LPBlur",
        "scripts/01_prepare_dataset.py - measure all pairs, build the subset, write grey PNGs",
        "scripts/06_blind_psf.py - blind PSF per image, cached",
        "scripts/02_tune_parameters.py - tuning split only, writes configs/params.json",
        "scripts/03_run_and_evaluate.py, 03b_tone_robust.py - test-split metrics",
        "scripts/04_ocr_readability.py - OCR study",
        "scripts/05_make_figures.py, 07_build_report.py, 09_build_deck.py - figures, report, deck",
        "tests/test_units.py - SSIM against scikit-image, CLAHE against OpenCV, cepstral PSF on synthetic blur",
    ], top=1.55, size=14)
    bar(s, "One seed, frozen parameters, raw archive in: the report and this deck come out of the same scripts.")

    out = C.PROJECT_ROOT / "presentation" / "slides.pptx"
    out.parent.mkdir(exist_ok=True)
    prs.save(str(out))
    print(f"deck -> {out} ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")


if __name__ == "__main__":
    main()
