from __future__ import annotations

from pathlib import Path
import re
import sys

import pymupdf


OVERFULL_RE = re.compile(r"Overfull \\hbox \(([0-9]+(?:\.[0-9]+)?)pt too wide\)")


def inspect_build(log_path: Path, pdf_path: Path) -> list[str]:
    """Return mechanical defects found in a LaTeX log and its rendered PDF."""
    log_path = Path(log_path)
    pdf_path = Path(pdf_path)
    errors: list[str] = []

    if not log_path.is_file():
        return [f"missing build log: {log_path}"]
    if not pdf_path.is_file():
        return [f"missing PDF: {pdf_path}"]

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    for match in OVERFULL_RE.finditer(log_text):
        amount = float(match.group(1))
        if amount > 0.0:
            errors.append(f"overfull box present: {match.group(1)}pt")

    lower_log = log_text.lower()
    log_patterns = (
        (r"citation\s+[`'].+?[`'].*undefined", "undefined citation"),
        (r"reference\s+[`'].+?[`'].*undefined", "undefined reference"),
        (r"label.*multiply defined|multiply defined label", "multiply defined label"),
        (r"(?:latex error:\s*)?file\s+[`'].+?[`']\s+not found", "missing file"),
        (r"fatal error", "fatal TeX error"),
        (r"emergency stop", "fatal TeX emergency stop"),
    )
    for pattern, label in log_patterns:
        if re.search(pattern, lower_log):
            errors.append(label)

    document = pymupdf.open(pdf_path)
    try:
        for index in range(1, max(1, document.page_count - 1)):
            if index >= document.page_count - 1:
                break
            page = document[index]
            text_chars = len("".join(page.get_text("text").split()))
            graphic_objects = len(page.get_images(full=True)) + len(page.get_drawings())
            if text_chars < 40 and graphic_objects == 0:
                errors.append(f"nearly empty interior page {index + 1}")
    finally:
        document.close()

    return errors


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: inspect_build.py BUILD_LOG PDF")
        return 2
    errors = inspect_build(Path(argv[1]), Path(argv[2]))
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("build inspection passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
