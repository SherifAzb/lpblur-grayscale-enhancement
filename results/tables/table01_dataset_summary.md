# Table 1 - LPBlur dataset and working subset

All values are computed by `scripts/01_prepare_dataset.py` from the released archive. Grey conversion is BT.601 luma applied identically to the blurred image and its sharp reference.

| Quantity | Whole release | Working subset |
| --- | --- | --- |
| Pairs | 10408 | 600 |
| Image size | 350x150 (HxW 150x350) | same |
| Low-light pairs (mean sharp luma < 86) | 4671 (44.9%) | 277 (46.2%) |
| Mean sharp luma | 98.1 | 99.0 |
| Mean blurred luma | 96.1 | 97.1 |
| Blurred PSNR vs reference (dB), mean | 22.88 | 22.85 |
| Blurred PSNR, 5th-95th percentile | 16.87 - 34.41 | 16.68 - 34.25 |
| Blurred SSIM vs reference, mean | 0.7046 | 0.7051 |
| Blurred MSE, mean | 571.7 | 577.3 |
| Gradient energy, blurred / sharp | 1064.8 / 3265.8 | 1085.5 / 3271.3 |
