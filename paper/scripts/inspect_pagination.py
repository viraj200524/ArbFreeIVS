from __future__ import annotations

from pathlib import Path
import re
import sys

import pymupdf


def reference_start_page(pdf_path: Path) -> int | None:
    """Return the one-based page containing a standalone References heading."""
    document = pymupdf.open(Path(pdf_path))
    try:
        for index, page in enumerate(document):
            lines = [line.strip() for line in page.get_text("text").splitlines()]
            if "References" in lines:
                return index + 1
    finally:
        document.close()
    return None


def validate_reference_start(pdf_path: Path, expected_page: int = 13) -> list[str]:
    """Report whether the bibliography begins on the required page."""
    actual = reference_start_page(pdf_path)
    if actual is None:
        return ["References heading not found in PDF"]
    if actual != expected_page:
        return [f"references begin on page {actual}; expected page {expected_page}"]
    return []


def table_caption_pages(pdf_path: Path) -> tuple[int, ...]:
    """Return one-based pages containing numbered table captions."""
    document = pymupdf.open(Path(pdf_path))
    try:
        pages: list[int] = []
        for index, page in enumerate(document):
            if any(
                re.match(r"Table\s+\d+:", block[4].strip())
                for block in page.get_text("blocks")
            ):
                pages.append(index + 1)
        return tuple(pages)
    finally:
        document.close()


def validate_page_fill(
    pdf_path: Path, page_number: int, minimum_body_fraction: float = 0.68
) -> list[str]:
    """Reject a page whose substantive content ends far above the lower margin."""
    document = pymupdf.open(Path(pdf_path))
    try:
        if page_number < 1 or page_number > len(document):
            return [f"page {page_number} does not exist"]
        page = document[page_number - 1]
        body_bottoms: list[float] = []
        for block in page.get_text("blocks"):
            text = block[4].strip()
            if not text or text.isdigit():
                continue
            body_bottoms.append(float(block[3]))
        if not body_bottoms or max(body_bottoms) < page.rect.height * minimum_body_fraction:
            return [f"page {page_number} has excessive unused lower-page space"]
    finally:
        document.close()
    return []


def validate_table_top_alignment(
    pdf_path: Path, page_numbers: tuple[int, ...], maximum_top: float = 86.0
) -> list[str]:
    """Require top-of-page table captions to align with the normal text area."""
    document = pymupdf.open(Path(pdf_path))
    errors: list[str] = []
    try:
        for page_number in page_numbers:
            if page_number < 1 or page_number > len(document):
                errors.append(f"page {page_number} does not exist")
                continue
            page = document[page_number - 1]
            caption_tops = [
                float(block[1])
                for block in page.get_text("blocks")
                if re.match(r"Table\s+\d+:", block[4].strip())
            ]
            if not caption_tops:
                errors.append(f"page {page_number} has no table caption")
                continue
            caption_top = min(caption_tops)
            if caption_top > maximum_top:
                errors.append(
                    f"page {page_number} table caption starts too low: "
                    f"{caption_top:.1f}pt"
                )
    finally:
        document.close()
    return errors


def validate_table_widths(
    pdf_path: Path,
    page_numbers: tuple[int, ...],
    minimum_page_fraction: float = 0.70,
) -> list[str]:
    """Require dense full-width tables to use a balanced share of the page."""
    document = pymupdf.open(Path(pdf_path))
    errors: list[str] = []
    try:
        for page_number in page_numbers:
            if page_number < 1 or page_number > len(document):
                errors.append(f"page {page_number} does not exist")
                continue
            page = document[page_number - 1]
            horizontal_widths: list[float] = []
            for drawing in page.get_drawings():
                for item in drawing["items"]:
                    if item[0] != "l":
                        continue
                    start, end = item[1], item[2]
                    if abs(float(start.y) - float(end.y)) <= 0.5:
                        horizontal_widths.append(abs(float(end.x) - float(start.x)))
            if not horizontal_widths:
                errors.append(f"page {page_number} has no horizontal table rule")
                continue
            fraction = max(horizontal_widths) / float(page.rect.width)
            if fraction < minimum_page_fraction:
                errors.append(
                    f"page {page_number} table width is too narrow: "
                    f"{fraction * 100:.1f}%"
                )
    finally:
        document.close()
    return errors


def main(argv: list[str]) -> int:
    if len(argv) not in {2, 3}:
        print("usage: inspect_pagination.py PDF [EXPECTED_PAGE]")
        return 2
    expected_page = int(argv[2]) if len(argv) == 3 else 13
    pdf_path = Path(argv[1])
    failures = validate_reference_start(pdf_path, expected_page)
    table_pages = table_caption_pages(pdf_path)
    if len(table_pages) != 3:
        failures.append(f"expected 3 table pages; found {len(table_pages)}")
    failures.extend(validate_table_top_alignment(pdf_path, page_numbers=table_pages))
    failures.extend(validate_table_widths(pdf_path, page_numbers=table_pages))
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}")
        return 1
    print(f"pagination inspection passed: references begin on page {expected_page}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
