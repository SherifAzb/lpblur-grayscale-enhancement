#!/usr/bin/env python3
"""Interactive demo: one blurred plate, every method, with its metrics.

Run locally with:

    streamlit run app/streamlit_app.py

The app reads configs/params.json, which is written by
scripts/02_tune_parameters.py from the tuning split. There is no tuning here:
the parameters are exactly the frozen ones used for the evaluation, so the
numbers shown match the report.

Data sources, in order:
1. data/gray/blur + data/gray/sharp, if scripts/01_prepare_dataset.py has run
   (pick any plate from the test split by name);
2. otherwise, upload your own plate image - the app then shows every method and
   the PSNR/SSIM/MSE against your upload, with no reference available for
   enhancement (a reference is only used when it comes from a dataset pair).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpenhance.io_utils import rgb_to_gray                     # noqa: E402
from lpenhance.methods import METHODS, apply_method             # noqa: E402
from lpenhance.metrics import mae, mse, psnr, ssim, gradient_energy  # noqa: E402

PARAMS_PATH = ROOT / "configs" / "params.json"
GRAY_BLUR = ROOT / "data" / "gray" / "blur"
GRAY_SHARP = ROOT / "data" / "gray" / "sharp"
PSF_PATH = ROOT / "results" / "metrics" / "psf_estimates.npz"

st.set_page_config(page_title="LPBlur grayscale enhancement", layout="wide")


@st.cache_data
def load_params():
    if not PARAMS_PATH.exists():
        st.error("configs/params.json is missing. Run scripts/02_tune_parameters.py first.")
        st.stop()
    return json.loads(PARAMS_PATH.read_text())["params"]


@st.cache_data
def load_psfs():
    if not PSF_PATH.exists():
        return {}
    with np.load(PSF_PATH, allow_pickle=True) as z:
        return {k[4:]: z[k] for k in z.files if k.startswith("psf:")}


def available_plates():
    if not GRAY_BLUR.exists():
        return []
    return sorted(p.name for p in GRAY_BLUR.glob("*.png"))


def as_gray(uploaded) -> np.ndarray:
    img = Image.open(uploaded).convert("RGB")
    return rgb_to_gray(np.asarray(img, dtype=np.uint8))


def metrics_row(ref, img):
    return {
        "PSNR (dB)": round(psnr(ref, img), 2),
        "SSIM": round(ssim(ref, img), 4),
        "MSE": round(mse(ref, img), 1),
        "MAE": round(mae(ref, img), 2),
        "Edge energy": round(gradient_energy(img)),
    }


def main():
    st.title("Grayscale license plate enhancement - LPBlur")
    st.caption(
        "Every method below uses the frozen parameters from configs/params.json, "
        "chosen on the 100-pair tuning split. Nothing is tuned here."
    )
    params = load_params()
    psfs = load_psfs()
    plates = available_plates()

    with st.sidebar:
        st.header("Plate")
        source = "dataset"
        if not plates:
            st.info("No prepared dataset found, so upload a plate image.")
            source = "upload"
        else:
            source = st.radio("Source", ["dataset", "upload"], horizontal=True)

        blur = sharp = None
        name = None
        if source == "dataset":
            name = st.selectbox("Plate from the test split", plates)
            blur = np.asarray(Image.open(GRAY_BLUR / name).convert("L"), dtype=np.uint8)
            if (GRAY_SHARP / name).exists():
                sharp = np.asarray(Image.open(GRAY_SHARP / name).convert("L"), dtype=np.uint8)
        else:
            up = st.file_uploader("Blurred plate image", type=["png", "jpg", "jpeg", "bmp"])
            if up is not None:
                blur = as_gray(up)
        st.markdown("---")
        st.caption(
            "PSNR, SSIM and MSE are only shown when a sharp reference exists, "
            "which means a dataset pair. Uploaded images get the enhanced "
            "outputs and their edge energy."
        )

    if blur is None:
        st.stop()

    psf = psfs.get(name) if name else None
    results = {"Blurred input": blur}
    for m in METHODS:
        p = dict(params[m])
        if m in ("rl_blind", "wiener_blind") and psf is not None:
            p["psf"] = psf
        results[METHODS[m]["label"]] = apply_method(m, blur, p)
    if sharp is not None:
        results["Sharp reference"] = sharp

    cols = st.columns([1, 1] if sharp is not None else [1])
    with cols[0]:
        st.subheader("Blurred input")
        st.image(blur, clamp=True, width="stretch")
    if sharp is not None:
        with cols[1]:
            st.subheader("Sharp reference")
            st.image(sharp, clamp=True, width="stretch")

    if sharp is not None:
        st.subheader("Metrics against the sharp reference")
        rows = []
        for label, img in results.items():
            if label == "Sharp reference":
                continue
            r = {"Method": label}
            r.update(metrics_row(sharp, img))
            rows.append(r)
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", hide_index=True)

    st.subheader("Every method")
    labels = [k for k in results if k not in ("Blurred input", "Sharp reference")]
    ncol = 3
    for start in range(0, len(labels), ncol):
        cols = st.columns(ncol)
        for c, label in zip(cols, labels[start:start + ncol]):
            with c:
                st.markdown(f"**{label}**")
                st.image(results[label], clamp=True, width="stretch")
                if sharp is not None:
                    r = metrics_row(sharp, results[label])
                    st.caption(
                        f"PSNR {r['PSNR (dB)']} dB - SSIM {r['SSIM']} - MSE {r['MSE']}"
                    )
                else:
                    st.caption(f"Edge energy {round(gradient_energy(results[label]))}")

    with st.expander("What the numbers mean"):
        st.markdown(
            "The blurred input usually scores highest on PSNR and SSIM, because those "
            "metrics reward staying close to the reference pixel by pixel and blur "
            "preserves the local mean. Methods that change tone pay a large PSNR price "
            "for a change of brightness rather than a loss of structure. See section 6 "
            "of the report for the full argument."
        )


if __name__ == "__main__":
    main()
