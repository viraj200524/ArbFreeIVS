"""Static checks on the blackbook sources and PDF.

Usage: python tools/check_book.py
Fails (exit 1) on forbidden words, em dashes or a page count outside 105-125.
"""
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ["kaggle", "artifact", "artefact", "provenance", "remediation", "audit",
             "delve", "crucial", "leverage", "seamless", "furthermore", "moreover",
             "notably", "comprehensive"]


def main():
    bad = []
    for tex in ROOT.rglob("*.tex"):
        if "attachments" in tex.parts or tex.name == "preamble.tex":
            continue
        text = "\n".join(l.split("%")[0] if not l.lstrip().startswith("%") else "" for l in tex.read_text(encoding="utf-8").splitlines())
        low = text.lower().replace("leverage effect", "")
        for w in FORBIDDEN:
            for m in re.finditer(r"\b" + w, low):
                line = low.count("\n", 0, m.start()) + 1
                bad.append(f"{tex.relative_to(ROOT)}:{line}: '{w}'")
        for m in re.finditer("---|—", text):
            line = text.count("\n", 0, m.start()) + 1
            bad.append(f"{tex.relative_to(ROOT)}:{line}: em dash")
    pdf = ROOT / "main.pdf"
    if pdf.exists():
        n = pymupdf.open(pdf).page_count
        print("pages:", n)
        if not 105 <= n <= 125:
            bad.append(f"page count {n} outside 105-125")
    for b in bad:
        print(b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
