from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import importlib
import pymupdf
import unittest


def load_inspector():
    try:
        module = importlib.import_module("paper.scripts.inspect_pagination")
    except ModuleNotFoundError as exc:
        raise AssertionError("inspect_pagination module is missing") from exc
    for name in ("reference_start_page", "validate_reference_start"):
        if not hasattr(module, name):
            raise AssertionError(f"inspect_pagination.{name} API is missing")
    return module


def write_pdf(path: Path, headings: dict[int, str], page_count: int = 14) -> None:
    document = pymupdf.open()
    for page_number in range(1, page_count + 1):
        page = document.new_page(width=612, height=792)
        page.insert_text((72, 72), headings.get(page_number, f"Body page {page_number}"))
    document.save(path)
    document.close()


def write_layout_pdf(path: Path, body_bottom: float) -> None:
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_textbox(
        pymupdf.Rect(72, 72, 540, body_bottom),
        "Substantive manuscript text. " * 80,
        fontsize=10,
    )
    page.insert_text((72, body_bottom), "Closing paragraph.", fontsize=10)
    page.insert_text((300, 770), "9", fontsize=9)
    document.save(path)
    document.close()


def write_table_pdf(path: Path, caption_top: float) -> None:
    document = pymupdf.open()
    page = document.new_page(width=595.3, height=841.9)
    page.insert_text((170, caption_top + 8), "Table 2: Representative methods.", fontsize=8)
    page.insert_text((38, caption_top + 28), "Paper  Ref.  Guarantee domain", fontsize=8)
    document.save(path)
    document.close()


def write_table_width_pdf(path: Path, left: float, right: float) -> None:
    document = pymupdf.open()
    page = document.new_page(width=595.3, height=841.9)
    page.draw_line((left, 100), (right, 100), width=0.8)
    page.draw_line((left, 140), (right, 140), width=0.8)
    document.save(path)
    document.close()


def write_multi_table_pdf(path: Path) -> None:
    document = pymupdf.open()
    for page_number in range(1, 6):
        page = document.new_page(width=595.3, height=841.9)
        if page_number in {2, 4, 5}:
            page.insert_text(
                (170, 80),
                f"Table {len([p for p in (2, 4, 5) if p <= page_number])}: Representative methods.",
                fontsize=8,
            )
    document.save(path)
    document.close()


class PaginationInspectionTests(unittest.TestCase):
    def test_discovers_table_pages_instead_of_assuming_fixed_pagination(self):
        inspector = load_inspector()
        self.assertTrue(
            hasattr(inspector, "table_caption_pages"),
            "inspect_pagination.table_caption_pages API is missing",
        )
        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "survey.pdf"
            write_multi_table_pdf(pdf)

            self.assertEqual(inspector.table_caption_pages(pdf), (2, 4, 5))

    def test_finds_standalone_references_heading(self):
        inspector = load_inspector()
        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "survey.pdf"
            write_pdf(pdf, {13: "References"})
            self.assertEqual(inspector.reference_start_page(pdf), 13)

    def test_rejects_references_before_target(self):
        inspector = load_inspector()
        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "survey.pdf"
            write_pdf(pdf, {9: "References"})
            self.assertEqual(
                inspector.validate_reference_start(pdf, expected_page=13),
                ["references begin on page 9; expected page 13"],
            )

    def test_rejects_missing_references_heading(self):
        inspector = load_inspector()
        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "survey.pdf"
            write_pdf(pdf, {})
            self.assertEqual(
                inspector.validate_reference_start(pdf),
                ["References heading not found in PDF"],
            )

    def test_rejects_large_unused_lower_half_of_page(self):
        inspector = load_inspector()
        self.assertTrue(
            hasattr(inspector, "validate_page_fill"),
            "inspect_pagination.validate_page_fill API is missing",
        )
        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "survey.pdf"
            write_layout_pdf(pdf, body_bottom=360)

            errors = inspector.validate_page_fill(pdf, page_number=1)

            self.assertEqual(errors, ["page 1 has excessive unused lower-page space"])

    def test_accepts_page_with_body_text_in_lower_region(self):
        inspector = load_inspector()
        self.assertTrue(
            hasattr(inspector, "validate_page_fill"),
            "inspect_pagination.validate_page_fill API is missing",
        )
        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "survey.pdf"
            write_layout_pdf(pdf, body_bottom=680)

            self.assertEqual(inspector.validate_page_fill(pdf, page_number=1), [])

    def test_rejects_table_caption_below_normal_text_top(self):
        inspector = load_inspector()
        self.assertTrue(
            hasattr(inspector, "validate_table_top_alignment"),
            "inspect_pagination.validate_table_top_alignment API is missing",
        )
        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "survey.pdf"
            write_table_pdf(pdf, caption_top=91)

            errors = inspector.validate_table_top_alignment(pdf, page_numbers=(1,))

            self.assertEqual(errors, ["page 1 table caption starts too low: 90.4pt"])

    def test_accepts_table_caption_aligned_with_normal_text_top(self):
        inspector = load_inspector()
        self.assertTrue(
            hasattr(inspector, "validate_table_top_alignment"),
            "inspect_pagination.validate_table_top_alignment API is missing",
        )
        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "survey.pdf"
            write_table_pdf(pdf, caption_top=84)

            self.assertEqual(
                inspector.validate_table_top_alignment(pdf, page_numbers=(1,)), []
            )

    def test_rejects_table_that_is_too_narrow_for_page(self):
        inspector = load_inspector()
        self.assertTrue(
            hasattr(inspector, "validate_table_widths"),
            "inspect_pagination.validate_table_widths API is missing",
        )
        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "survey.pdf"
            write_table_width_pdf(pdf, left=110, right=485)

            errors = inspector.validate_table_widths(pdf, page_numbers=(1,))

            self.assertEqual(errors, ["page 1 table width is too narrow: 63.0%"])

    def test_accepts_table_with_balanced_page_width(self):
        inspector = load_inspector()
        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "survey.pdf"
            write_table_width_pdf(pdf, left=80, right=515)

            self.assertEqual(
                inspector.validate_table_widths(pdf, page_numbers=(1,)), []
            )


if __name__ == "__main__":
    unittest.main()
