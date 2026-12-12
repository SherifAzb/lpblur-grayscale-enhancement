#!/usr/bin/env bash
# Render report/report.md to report/report.pdf.
# pandoc -> styled HTML -> wkhtmltopdf, because this machine's LaTeX install
# lacks packages the default pandoc template needs.
set -euo pipefail
cd "$(dirname "$0")/.."
pandoc report/report.md -s --toc --toc-depth=2 \
  --metadata pagetitle="Grayscale License Plate Enhancement on LPBlur" \
  -c style.css -o report/report.html
wkhtmltopdf --quiet --enable-local-file-access \
  --page-size A4 --margin-top 16mm --margin-bottom 16mm \
  --margin-left 14mm --margin-right 14mm \
  --footer-font-size 7 --footer-right "[page] / [topage]" \
  report/report.html report/report.pdf
echo "wrote report/report.pdf"
