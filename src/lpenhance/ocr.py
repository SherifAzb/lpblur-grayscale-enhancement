"""Plate OCR wrapper around tesseract.

The LPBlur plates are Chinese plates: a province character followed by a Latin
letter and five alphanumerics.  Tesseract's Chinese model is not part of this
environment, so OCR runs with the English model restricted to upper-case
letters and digits.  The province glyph is therefore out of reach and is not
scored; everything after it is exactly the part an ALPR system needs.

Scoring is done against the OCR string of the *sharp reference* of the same
pair, not against hand-typed ground truth (the release ships no label file).
That makes the reference itself an OCR result, so every number here is a
relative comparison against the best available rendering of the same plate,
and plates whose reference OCR is too short are excluded.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytesseract
from PIL import Image

WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
CONFIG = f"--psm 7 -c tessedit_char_whitelist={WHITELIST}"


def ocr_plate(img: np.ndarray, scale: int = 3, psm: int = 6,
              preprocess: str = "otsu_inv") -> tuple:
    """Return (text, mean_confidence) for one grey plate image.

    The plate is binarised with Otsu and inverted, because tesseract expects
    dark text on a light background and the plates are bright characters on a
    dark plate.  It is then upscaled, because tesseract wants characters around
    30 px tall and the plates are only 150 px high overall.  The preprocessing
    and page-segmentation mode were chosen on the tuning split's sharp
    references (scripts/09_ocr_config.py), never on the test images.
    """
    x = img
    if preprocess == "otsu":
        _, x = cv2.threshold(x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif preprocess == "otsu_inv":
        _, x = cv2.threshold(x, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    big = cv2.resize(x, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    cfg = f"--psm {psm} -c tessedit_char_whitelist={WHITELIST}"
    d = pytesseract.image_to_data(Image.fromarray(big), config=cfg,
                                  output_type=pytesseract.Output.DICT)
    parts, confs = [], []
    for txt, cf in zip(d["text"], d["conf"]):
        t = (txt or "").strip()
        if not t:
            continue
        try:
            c = float(cf)
        except (TypeError, ValueError):
            c = -1.0
        parts.append(t)
        if c >= 0:
            confs.append(c)
    text = "".join(parts).upper()
    text = "".join(ch for ch in text if ch in WHITELIST)
    return text, (float(np.mean(confs)) if confs else 0.0)
