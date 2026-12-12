"""Grayscale license-plate enhancement toolkit for the LPBlur dataset.

Modules
-------
io_utils : image loading plus the single luminance transform used everywhere
methods  : the classical enhancement operators and the method registry
kernels  : motion point-spread-function construction and blind estimation
metrics  : MSE / MAE / PSNR / SSIM (own implementations)
ocr      : tesseract wrapper for the readability study
"""

__version__ = "1.0.0"
