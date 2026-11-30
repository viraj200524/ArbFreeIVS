"""Compile every standalone diagram in figures_src/, copy the PDFs to figures/ and render previews.

Usage: python tools/build_figures.py TECTONIC [name ...]
With names (e.g. d01_architecture) only those diagrams are rebuilt (e.g. fig_arch).
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "figures_src"
OUT = ROOT / "figures"
PREVIEW = SRC / "_preview"


def build(tectonic, tex):
    run = subprocess.run([tectonic, "-X", "compile", tex.name], cwd=SRC, capture_output=True, text=True)
    errors = [ln for ln in run.stderr.splitlines() if ln.startswith("error") or "Overfull" in ln]
    pdf = tex.with_suffix(".pdf")
    if run.returncode != 0 or not pdf.exists():
        print(f"FAIL {tex.name}")
        print("\n".join(errors[:6]))
        return False
    shutil.copy(pdf, OUT / pdf.name)
    PREVIEW.mkdir(exist_ok=True)
    page = pymupdf.open(pdf)[0]
    page.get_pixmap(dpi=110).save(PREVIEW / f"{tex.stem}.png")
    w, h = page.rect.width / 72 * 2.54, page.rect.height / 72 * 2.54
    print(f"ok   {tex.stem}: {w:.1f} x {h:.1f} cm" + ("  " + "; ".join(errors) if errors else ""))
    return True


def main():
    tectonic, names = sys.argv[1], sys.argv[2:]
    OUT.mkdir(exist_ok=True)
    files = sorted(SRC.glob("fig_*.tex"))
    if names:
        files = [f for f in files if f.stem in names]
    ok = all([build(tectonic, f) for f in files])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
