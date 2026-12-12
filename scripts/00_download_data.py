#!/usr/bin/env python3
"""Fetch and unpack the LPBlur dataset from its official release.

Source: the Google Drive link published in the LPDGAN repository README
(https://github.com/haoyGONG/LPDGAN), which is the dataset link the assignment
refers to. The archive contains LPBlur/blur and LPBlur/sharp with matching
file names.
"""
from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpenhance import config as C  # noqa: E402

DRIVE_ID = "1ygdpsYdFVUbDoBtcTpb-D0ag9g-ONi0S"
ARCHIVE = Path("/downloads/lpblur_raw")


def main() -> None:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    zip_path = ARCHIVE / "LPBlur.zip"
    if not zip_path.exists():
        subprocess.run([sys.executable, "-m", "gdown", "--continue",
                        f"https://drive.google.com/file/d/{DRIVE_ID}/view"],
                       cwd=str(ARCHIVE), check=True)
    if not (ARCHIVE / "LPBlur" / "blur").exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(ARCHIVE)
    n = len(list((ARCHIVE / "LPBlur" / "blur").glob("*.jpg")))
    print(f"{n} blurred images in {ARCHIVE / 'LPBlur' / 'blur'}")
    print(f"config expects {C.BLUR_DIR}")


if __name__ == "__main__":
    main()
