#!/usr/bin/env bash
# End-to-end reproduction. Every step is resumable, so a slow machine can
# interrupt and re-run this script.
set -euo pipefail
cd "$(dirname "$0")"

python3 scripts/00_download_data.py
python3 scripts/01_prepare_dataset.py
python3 scripts/01_prepare_dataset.py --subset --report
python3 scripts/06_blind_psf.py
python3 scripts/02_tune_parameters.py
python3 scripts/03_run_and_evaluate.py
python3 scripts/03b_tone_robust.py
python3 scripts/04_ocr_readability.py --collect --score
python3 scripts/05_make_figures.py
python3 scripts/07_build_report.py
bash scripts/08_build_pdf.sh
python3 scripts/09_build_deck.py
python3 tests/test_units.py
echo "done"
