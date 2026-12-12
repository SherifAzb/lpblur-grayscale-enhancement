"""Central paths and constants so every script agrees on where things live."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Raw LPBlur archive (not committed; scripts/00_download_data.py fetches it).
DATA_ROOT = Path(os.environ.get("LPBLUR_DATA", "/downloads/lpblur_raw/LPBlur"))
BLUR_DIR = DATA_ROOT / "blur"
SHARP_DIR = DATA_ROOT / "sharp"

# Derived artefacts, all reproducible from the raw data.
DERIVED = PROJECT_ROOT / "data"
GRAY_BLUR = DERIVED / "gray" / "blur"
GRAY_SHARP = DERIVED / "gray" / "sharp"
ENHANCED = DERIVED / "enhanced"

RESULTS = PROJECT_ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"
CONFIGS = PROJECT_ROOT / "configs"

# Dataset split.  The tuning split is the only place parameters are chosen.
N_TUNING = 100
N_TEST = 500
SPLIT_SEED = 20261212

# A plate is called low-light when the mean grey level of its SHARP reference
# falls below this value.  The release ships no per-image condition labels, so
# the split is inferred.  The threshold is the 44.87th percentile of the measured
# mean sharp luma, i.e. exactly the low-light share the dataset paper reports
# (4616 of 10288 pairs, 44.9%), and it is frozen before any enhancement runs.
LOWLIGHT_LUMA = 85.82

# The release we downloaded is 350x150; the paper's training crops are 224x112.
EXPECTED_SIZE = (150, 350)  # (height, width)

IMAGE_EXT = ".png"


def ensure_dirs() -> None:
    for d in (GRAY_BLUR, GRAY_SHARP, ENHANCED, TABLES, FIGURES, METRICS, CONFIGS):
        d.mkdir(parents=True, exist_ok=True)
