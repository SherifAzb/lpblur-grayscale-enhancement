#!/usr/bin/env python3
"""Interactive demo for the LPBlur grayscale enhancement study.

The app never tunes anything: it loads the frozen parameters from
configs/params.json, which scripts/02_tune_parameters.py wrote from the 100-pair
tuning split. Every number shown here therefore matches the report.

Run locally:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(ROOT / "src"))

from lpenhance.io_utils import rgb_to_gray                      # noqa: E402
from lpenhance.methods import METHODS, apply_method              # noqa: E402
from lpenhance.metrics import gradient_energy, mae, mse, psnr, ssim  # noqa: E402

PARAMS_PATH = ROOT / "configs" / "params.json"
SAMPLE_DIR = APP_DIR / "samples"
PSF_PATH = ROOT / "results" / "metrics" / "psf_estimates.npz"
ICON_PATH = APP_DIR / "icon.png"

INK = "#0f172a"
NAVY = "#1e3a5f"
BLUE = "#2b6cb0"
PAPER = "#f7fafc"
MUTED = "#4a5568"

# A curated default set: the ones that actually show something different.
DEFAULT_METHODS = ["clahe", "gamma", "unsharp", "wiener", "wiener_blind", "rl_blind"]

# Readable plates first, near-black ones last, so the first thing a visitor sees
# is a plate whose sharp reference can actually be read.
SAMPLE_ORDER = [
    "grab6536.png", "grab6430.png", "grab6374.png", "grab8114.png", "grab4470.png",
    "grab8401.png", "grab9801.png", "grab6036.png", "grab1080.png", "grab2376.png",
    "grab10242.png", "grab3362.png",
]

st.set_page_config(
    page_title="LPBlur enhancement lab",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
      .stApp {{ background: {PAPER}; }}
      html, body, [class*="css"] {{ font-family: "Inter", "Helvetica Neue", Arial, sans-serif; }}
      h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
      .block-container {{ padding-top: 2.2rem; max-width: 1250px; }}
      header[data-testid="stHeader"] {{ background: transparent; }}
      #MainMenu, footer {{ visibility: hidden; }}
      .eyebrow {{ text-transform: uppercase; letter-spacing: .14em; font-size: .68rem;
                  color: {BLUE}; font-weight: 600; margin-bottom: .3rem; }}
      .lede {{ color: {MUTED}; font-size: .95rem; max-width: 60rem; line-height: 1.5; }}
      .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
               padding: .7rem .8rem .55rem .8rem; margin-bottom: .6rem; }}
      .card h4 {{ margin: 0 0 .35rem 0; font-size: .82rem; color: {NAVY}; font-weight: 600; }}
      .card .num {{ font-variant-numeric: tabular-nums; font-size: .72rem; color: {MUTED}; }}
      .best {{ border-color: {BLUE}; box-shadow: 0 0 0 1px {BLUE} inset; }}
      .pill {{ display:inline-block; background:#e6effa; color:{NAVY}; border-radius: 999px;
               padding: .1rem .5rem; font-size:.66rem; font-weight:600; letter-spacing:.02em; }}
      .note {{ font-size:.8rem; color:{MUTED}; }}
      .stats {{ display: flex; flex-wrap: wrap; gap: .55rem; margin: .1rem 0 .2rem 0; }}
      .stat {{ flex: 1 1 8.5rem; min-width: 0; background: #ffffff; border: 1px solid #e2e8f0;
               border-radius: 10px; padding: .5rem .6rem; }}
      .stat .k {{ font-size: .6rem; text-transform: uppercase; letter-spacing: .1em;
                  color: {MUTED}; font-weight: 600; }}
      .stat .v {{ font-size: 1.3rem; font-weight: 650; color: {INK}; line-height: 1.25;
                  font-variant-numeric: tabular-nums; white-space: nowrap; }}
      .stat .d {{ font-size: .66rem; color: {BLUE}; font-variant-numeric: tabular-nums; }}
      div[data-testid="stSidebar"] {{ background: #ffffff; border-right: 1px solid #e2e8f0; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_params() -> dict:
    if not PARAMS_PATH.exists():
        st.error("configs/params.json is missing. Run scripts/02_tune_parameters.py first.")
        st.stop()
    return json.loads(PARAMS_PATH.read_text())["params"]


@st.cache_data(show_spinner=False)
def load_psfs() -> dict:
    if not PSF_PATH.exists():
        return {}
    with np.load(PSF_PATH, allow_pickle=True) as z:
        return {k[4:]: z[k] for k in z.files if k.startswith("psf:")}


@st.cache_data(show_spinner=False)
def sample_list() -> list:
    if not SAMPLE_DIR.exists():
        return []
    found = [p.name for p in SAMPLE_DIR.glob("*.png") if not p.name.endswith("_sharp.png")]
    rank = {n: i for i, n in enumerate(SAMPLE_ORDER)}
    return sorted(found, key=lambda n: (rank.get(n, len(rank)), n))


@st.cache_data(show_spinner=False)
def load_pair(name: str):
    blur = np.asarray(Image.open(SAMPLE_DIR / name).convert("L"), dtype=np.uint8)
    sharp_path = SAMPLE_DIR / name.replace(".png", "_sharp.png")
    sharp = (np.asarray(Image.open(sharp_path).convert("L"), dtype=np.uint8)
             if sharp_path.exists() else None)
    return blur, sharp


@st.cache_data(show_spinner=False)
def run_method(name: str, method: str, image_bytes: bytes, shape: tuple) -> np.ndarray:
    """Apply one method to one image. Cached on the image bytes and the method."""
    img = np.frombuffer(image_bytes, dtype=np.uint8).reshape(shape)
    params = dict(load_params()[method])
    if method in ("rl_blind", "wiener_blind"):
        params["psf"] = load_psfs().get(name) if name else None
    return apply_method(method, img, params)


def measure(ref: np.ndarray, img: np.ndarray) -> dict:
    return {
        "PSNR (dB)": round(psnr(ref, img), 2),
        "SSIM": round(ssim(ref, img), 4),
        "MSE": round(mse(ref, img), 1),
        "Edge energy": int(round(gradient_energy(img))),
    }


def split_view(left: np.ndarray, right: np.ndarray, pct: int) -> np.ndarray:
    """Left image on the left of a vertical cut, right image on the right."""
    h, w = left.shape
    cut = int(w * pct / 100.0)
    out = np.concatenate([left[:, :cut], right[:, cut:]], axis=1)
    out[:, max(0, cut - 1):cut + 1] = 255
    return out


def card(title: str, image: np.ndarray, caption: str, best: bool = False) -> None:
    """One self-contained card: title, picture and numbers in a single block."""
    buf = io.BytesIO()
    Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    cls = "card best" if best else "card"
    st.markdown(
        f'<div class="{cls}"><h4>{title}</h4>'
        f'<img src="data:image/png;base64,{b64}" alt="{title}" '
        f'style="width:100%;display:block;border-radius:6px"/>'
        f'<div class="num">{caption}</div></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    params = load_params()
    samples = sample_list()

    st.markdown('<div class="eyebrow">Image processing project</div>', unsafe_allow_html=True)
    st.title("Can classical image processing rescue a blurred plate?")
    st.markdown(
        '<div class="lede">Thirteen grayscale methods, applied to real motion-blurred licence '
        'plates from the LPBlur dataset and scored against the sharp reference that comes with '
        'each one. Parameters are the frozen ones chosen on a held-out tuning split, so nothing '
        'here is tuned to the image you are looking at.</div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown('<div class="eyebrow">Plate</div>', unsafe_allow_html=True)
        name = None
        blur = sharp = None
        if samples:
            name = st.selectbox("From the test split", samples, index=0)
            blur, sharp = load_pair(name)
        else:
            st.caption("No bundled samples found. Upload a plate below.")
        uploaded = st.file_uploader("Or upload a plate", type=["png", "jpg", "jpeg", "bmp"])
        if uploaded is not None:
            blur = rgb_to_gray(np.asarray(Image.open(uploaded).convert("RGB"), dtype=np.uint8))
            sharp, name = None, None

        st.markdown('<div class="eyebrow" style="margin-top:1.2rem">Methods</div>',
                    unsafe_allow_html=True)
        chosen = st.multiselect(
            "Shown in the comparison",
            options=list(METHODS),
            default=DEFAULT_METHODS,
            format_func=lambda m: METHODS[m]["label"],
        )
        zoom = st.slider("Zoom", 1.0, 2.5, 1.0, 0.5,
                         help="Crop to the middle of the plate and enlarge.")

    if blur is None:
        st.info("Pick a plate from the list or upload one to begin.")
        st.stop()

    key_bytes = blur.tobytes()
    results = {"blurred": blur}
    for m in chosen:
        results[m] = run_method(name or "", m, key_bytes, blur.shape)

    tab_compare, tab_metrics, tab_about = st.tabs(
        ["Compare", "Metrics", "What the numbers mean"]
    )

    with tab_compare:
        left, right = st.columns([1.05, 1])
        with left:
            st.markdown('<div class="eyebrow">Reference</div>', unsafe_allow_html=True)
            if sharp is not None:
                pct = st.slider("Reveal the sharp reference", 0, 100, 50,
                                help="Drag to wipe between the blurred plate and its reference.")
                st.image(split_view(blur, sharp, pct), clamp=True, width="stretch")
                st.caption(f"Left of the line: blurred input. Right: sharp reference. {name}")
            else:
                st.image(blur, clamp=True, width="stretch")
                st.caption("Uploaded image: there is no reference, so only the outputs are shown.")
        with right:
            st.markdown('<div class="eyebrow">Quick read</div>', unsafe_allow_html=True)
            if sharp is not None:
                rows = [{"Method": "Blurred input", **measure(sharp, blur)}]
                for m in chosen:
                    rows.append({"Method": METHODS[m]["label"], **measure(sharp, results[m])})
                df = pd.DataFrame(rows)[["Method", "PSNR (dB)", "SSIM", "Edge energy"]]
                best_psnr = int(df.iloc[1:]["PSNR (dB)"].idxmax())
                best_ssim = int(df.iloc[1:]["SSIM"].idxmax())
                best_edge = int(df.iloc[1:]["Edge energy"].idxmax())
                ref_edge = gradient_energy(sharp)
                st.markdown(
                    f'<div class="stats">'
                    f'<div class="stat"><div class="k">Best PSNR</div>'
                    f'<div class="v">{df.loc[best_psnr, "PSNR (dB)"]:.2f} dB</div>'
                    f'<div class="d">{df.loc[best_psnr, "PSNR (dB)"] - df.loc[0, "PSNR (dB)"]:+.2f}'
                    f' vs input</div></div>'
                    f'<div class="stat"><div class="k">Best SSIM</div>'
                    f'<div class="v">{df.loc[best_ssim, "SSIM"]:.4f}</div>'
                    f'<div class="d">{df.loc[best_ssim, "SSIM"] - df.loc[0, "SSIM"]:+.4f}'
                    f' vs input</div></div>'
                    f'<div class="stat"><div class="k">Most edge energy</div>'
                    f'<div class="v">{df.loc[best_edge, "Edge energy"]:,.0f}</div>'
                    f'<div class="d">reference {ref_edge:,.0f}</div></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                in_psnr = df.loc[0, "PSNR (dB)"]
                best_p = df.loc[best_psnr, "PSNR (dB)"]
                if best_p <= in_psnr + 1e-9:
                    psnr_clause = "no method beats the blurred input's PSNR"
                elif best_p - in_psnr < 0.1:
                    psnr_clause = (f'{df.loc[best_psnr, "Method"]} edges the input by '
                                   f'{best_p - in_psnr:.2f} dB, which is smoothing, not '
                                   f'deblurring')
                else:
                    psnr_clause = f'{df.loc[best_psnr, "Method"]} has the best PSNR'
                st.markdown(
                    f'<div class="note" style="margin-top:.2rem">On this plate {psnr_clause} '
                    f'({df.loc[best_psnr, "PSNR (dB)"]:.2f} dB against {in_psnr:.2f} for the '
                    f'input), {df.loc[best_ssim, "Method"]} has the best SSIM '
                    f'({df.loc[best_ssim, "SSIM"]:.4f} against {df.loc[0, "SSIM"]:.4f}), and '
                    f'{df.loc[best_edge, "Method"]} adds the most edge energy '
                    f'({df.loc[best_edge, "Edge energy"]:,} against '
                    f'{df.loc[0, "Edge energy"]:,}).</div>',
                    unsafe_allow_html=True,
                )
                b_ssim, in_ssim = df.loc[best_ssim, "SSIM"], df.loc[0, "SSIM"]
                if b_ssim > in_ssim + 5e-5:
                    msg = (f'<span class="pill">Best structure</span> '
                           f'<span class="note">{df.loc[best_ssim, "Method"]} keeps the most '
                           f'structure here, SSIM {b_ssim:.4f} against {in_ssim:.4f} for the '
                           f'blurred input, a {b_ssim - in_ssim:.4f} gain that is too small to '
                           f'make a plate readable.</span>')
                else:
                    msg = (f'<span class="pill">No gain over the input</span> '
                           f'<span class="note">The blurred input already scores SSIM '
                           f'{in_ssim:.4f} on this plate; the closest method is '
                           f'{df.loc[best_ssim, "Method"]} at {b_ssim:.4f}. Blur costs little in '
                           f'pixel terms here, which is why the project also tracks edge '
                           f'energy.</span>')
                st.markdown(f'<div style="margin-top:.6rem">{msg}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="note">Metrics need a reference image, so they appear '
                            'for the bundled plates only.</div>', unsafe_allow_html=True)

        if sharp is not None:
            st.markdown('<div class="eyebrow" style="margin-top:1rem">The numbers on this '
                        'plate</div>', unsafe_allow_html=True)
            st.dataframe(
                df, hide_index=True, width="stretch",
                height=min(420, 40 + 35 * len(df)),
                column_config={
                    "Method": st.column_config.TextColumn(width="medium"),
                    "PSNR (dB)": st.column_config.NumberColumn(format="%.2f"),
                    "SSIM": st.column_config.NumberColumn(format="%.4f"),
                    "Edge energy": st.column_config.NumberColumn(format="%d"),
                },
            )

        st.markdown("---")
        st.markdown('<div class="eyebrow">Every method, same plate</div>', unsafe_allow_html=True)
        cols = st.columns(3)
        best_m = None
        if sharp is not None and chosen:
            best_m = max(chosen, key=lambda m: ssim(sharp, results[m]))
        for i, m in enumerate(chosen):
            img = results[m]
            if zoom > 1.0:
                h, w = img.shape
                ch, cw = int(h / zoom), int(w / zoom)
                y0, x0 = (h - ch) // 2, (w - cw) // 2
                img = img[y0:y0 + ch, x0:x0 + cw]
            cap = (f"PSNR {psnr(sharp, results[m]):.2f} dB · SSIM {ssim(sharp, results[m]):.4f}"
                   if sharp is not None else f"Edge energy {gradient_energy(results[m]):.0f}")
            with cols[i % 3]:
                card(METHODS[m]["label"], img, cap, best=(m == best_m))

    with tab_metrics:
        st.markdown('<div class="eyebrow">All thirteen methods, 500 test plates</div>',
                    unsafe_allow_html=True)
        table_path = ROOT / "results" / "metrics" / "test_metrics.csv"
        if not table_path.exists():
            st.info("results/metrics/test_metrics.csv is not in this checkout.")
        else:
            df = pd.read_csv(table_path)
            agg = (df.groupby("method")[["psnr", "ssim", "mse", "mae", "grad_energy"]]
                     .mean().round({"psnr": 2, "ssim": 4, "mse": 1, "mae": 2, "grad_energy": 0}))
            agg = agg.reset_index().rename(columns={
                "method": "Method", "psnr": "PSNR (dB)", "ssim": "SSIM",
                "mse": "MSE", "mae": "MAE", "grad_energy": "Edge energy"})
            agg["Method"] = agg["Method"].map(
                lambda m: "Blurred input" if m == "blurred" else METHODS.get(m, {}).get("label", m))
            agg = agg.sort_values("PSNR (dB)", ascending=False)
            st.dataframe(agg, hide_index=True, width="stretch",
                         column_config={"PSNR (dB)": st.column_config.NumberColumn(format="%.2f")})
            top = agg.iloc[0]
            blur_psnr = float(agg.loc[agg["Method"] == "Blurred input", "PSNR (dB)"].iloc[0])
            bars = (
                alt.Chart(agg)
                .mark_bar(size=26)
                .encode(
                    x=alt.X("Method:N", sort="-y",
                            axis=alt.Axis(labelAngle=-45, labelLimit=220, title=None)),
                    y=alt.Y("PSNR (dB):Q", title="Mean PSNR (dB), 500 test plates"),
                    color=alt.condition(
                        alt.datum.Method == top["Method"],
                        alt.value(NAVY), alt.value("#c3ccd8"),
                    ),
                    tooltip=[
                        alt.Tooltip("Method:N"),
                        alt.Tooltip("PSNR (dB):Q", format=".2f"),
                        alt.Tooltip("SSIM:Q", format=".4f"),
                        alt.Tooltip("Edge energy:Q", format=",d"),
                    ],
                )
                .properties(height=330)
            )
            rule = (
                alt.Chart(pd.DataFrame({"y": [blur_psnr]}))
                .mark_rule(color=BLUE, strokeDash=[5, 4], size=1.5)
                .encode(y="y:Q")
            )
            st.altair_chart(bars + rule, width="stretch")
            st.markdown(
                f'<div class="note"><span class="pill">Highest PSNR</span> '
                f'{top["Method"]} at {top["PSNR (dB)"]:.2f} dB, the dashed line is the blurred '
                f'input at {blur_psnr:.2f} dB. Two smoothing filters clear that line by 0.02 to '
                f'0.04 dB, which is texture removal, not deblurring; every method that '
                f'attempts deblurring or tone work sits below it. Edge energy is the other '
                f'axis, and it is where deconvolution shows its work.</div>',
                unsafe_allow_html=True,
            )

    with tab_about:
        st.markdown(
            """
**PSNR** compares pixel values. Higher is better. It punishes any change of brightness,
which is why the tone operators look worse than they feel.

**SSIM** compares local structure. Higher is better, and closer to how the eye judges.

**MSE** is the squared pixel error the other two are built from. Lower is better.

**Edge energy** is how much sharp detail the image carries. The sharp references average
3243 on the 500 test plates, the blurred inputs 1092, so roughly two thirds of the edge content is gone before
any method runs.

The honest conclusion of the project: no classical method here is useful deblurring. Two
smoothing filters land marginally above the blurred input (Gaussian 22.92 dB / 0.7102, median
22.90 dB / 0.7080, against 22.88 dB / 0.7049), a gain of 0.02 to 0.04 dB and 0.003 to 0.005
SSIM that comes from removing fine texture rather than from recovering characters, and both
lower edge energy (879 and 1028 against 1092). Every method that attempts deblurring or tone
work loses ground, because real motion blur with a different kernel per image is a
convolution and a tone curve cannot undo a convolution. Wiener deconvolution with a blind per-image
PSF does put the edge energy back (3104 against the reference's 3243), and it pays for
that with ringing and about 1.5 dB. The full argument, with tables and figures, is in
`report/report.pdf`.
            """
        )


if __name__ == "__main__":
    main()
