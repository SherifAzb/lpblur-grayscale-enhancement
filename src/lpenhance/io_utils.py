"""Image input/output and the one luminance transform used by every experiment.

Both the blurred image and its sharp reference go through exactly the same
transform, as the assignment requires.  We use the ITU-R BT.601 luma weights
on the sRGB values, which is the standard definition of luminance for
8-bit display-referred images:

    Y = 0.299 R + 0.587 G + 0.114 B

The result is rounded to the nearest integer and stored as 8-bit grey.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

# ITU-R BT.601 luma weights.
LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float64)


def load_rgb(path) -> np.ndarray:
    """Load an image as an (H, W, 3) uint8 sRGB array."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Apply the BT.601 luminance transform, returning uint8 grey."""
    y = rgb.astype(np.float64) @ LUMA_WEIGHTS
    return np.clip(np.rint(y), 0, 255).astype(np.uint8)


def load_gray(path) -> np.ndarray:
    """Load any image and return it as BT.601 grey."""
    return rgb_to_gray(load_rgb(path))


def save_gray(arr: np.ndarray, path) -> None:
    """Save an 8-bit grey array as a lossless PNG."""
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)


def save_rgb(arr: np.ndarray, path) -> None:
    """Save an (H, W, 3) uint8 array as a PNG."""
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)
