"""Render selected PDF pages to PNG for visual inspection.

Usage: python tools/render_pages.py main.pdf OUTDIR 1 2 5-9 [--dpi 70]
"""
import sys
from pathlib import Path

import pymupdf


def parse(spec, n):
    pages = []
    for part in spec:
        if "-" in part:
            a, b = part.split("-")
            pages.extend(range(int(a), int(b) + 1))
        else:
            pages.append(int(part))
    return [p for p in pages if 1 <= p <= n]


def main():
    args = sys.argv[1:]
    dpi = 70
    if "--dpi" in args:
        i = args.index("--dpi")
        dpi = int(args[i + 1])
        del args[i:i + 2]
    pdf, out = args[0], Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf)
    for p in parse(args[2:], doc.page_count):
        doc[p - 1].get_pixmap(dpi=dpi).save(out / f"p{p:03d}.png")
    print(doc.page_count, "pages")


if __name__ == "__main__":
    main()
