from __future__ import annotations

from math import ceil
from pathlib import Path
import sys

import pymupdf
from PIL import Image, ImageChops, ImageDraw


def validate_standalone_figure(source: Path, dpi: int = 240) -> None:
    """Require one nonblank page whose visible content is inset from the page edge."""
    document = pymupdf.open(source)
    try:
        if document.page_count != 1:
            raise ValueError(f"standalone figure must have exactly one page: {source}")
        page = document[0]
        if not (page.get_text().strip() or page.get_drawings() or page.get_images(full=True)):
            raise ValueError(f"standalone figure has no visible content: {source}")
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(dpi / 72.0, dpi / 72.0), alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        background = Image.new("RGB", image.size, "white")
        bounds = ImageChops.difference(image, background).getbbox()
        if bounds is None:
            raise ValueError(f"standalone figure has no visible content: {source}")
        left, top, right, bottom = bounds
        if left < 4 or top < 4 or right > image.width - 4 or bottom > image.height - 4:
            raise ValueError(f"standalone figure content touches page edge: {source}")
    finally:
        document.close()


def render_pdf(
    source: Path, output_dir: Path, dpi: int = 180, min_width: int = 1000
) -> list[Path]:
    source = Path(source)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_page in output_dir.glob("page-*.png"):
        stale_page.unlink()

    document = pymupdf.open(source)
    if document.page_count == 0:
        raise ValueError(f"PDF has no pages: {source}")

    rendered: list[Path] = []
    matrix = pymupdf.Matrix(dpi / 72.0, dpi / 72.0)
    for index, page in enumerate(document, start=1):
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        if pixmap.width < min_width:
            raise ValueError(
                f"rendered page {index} is only {pixmap.width}px wide; expected at least {min_width}px"
            )
        target = output_dir / f"page-{index:03d}.png"
        pixmap.save(target)
        rendered.append(target)
    document.close()

    _write_contact_sheet(rendered, output_dir / "contact-sheet.png")
    return rendered


def _write_contact_sheet(page_paths: list[Path], target: Path) -> None:
    columns = 4
    thumb_width = 360
    gap = 20
    label_height = 28
    thumbs: list[Image.Image] = []
    for path in page_paths:
        with Image.open(path) as image:
            ratio = thumb_width / image.width
            height = round(image.height * ratio)
            thumbs.append(image.convert("RGB").resize((thumb_width, height)))

    cell_height = max(image.height for image in thumbs) + label_height
    rows = ceil(len(thumbs) / columns)
    sheet = Image.new(
        "RGB",
        (columns * thumb_width + (columns + 1) * gap, rows * cell_height + (rows + 1) * gap),
        "#E9EDF2",
    )
    draw = ImageDraw.Draw(sheet)
    for index, thumbnail in enumerate(thumbs):
        row, column = divmod(index, columns)
        x = gap + column * (thumb_width + gap)
        y = gap + row * cell_height
        sheet.paste(thumbnail, (x, y))
        draw.text((x, y + thumbnail.height + 4), f"Page {index + 1}", fill="#1F2933")
    sheet.save(target)


def main() -> int:
    if len(sys.argv) not in {2, 3, 4, 5}:
        print("usage: render_pdf.py PDF [OUTPUT_DIR] [DPI] [--figure]", file=sys.stderr)
        return 2
    source = Path(sys.argv[1])
    if len(sys.argv) >= 3:
        output = Path(sys.argv[2])
    else:
        workspace = Path(__file__).resolve().parents[2]
        output = workspace / "tmp" / "pdfs" / "arbfreeivs"
    dpi = int(sys.argv[3]) if len(sys.argv) == 4 else 180
    figure_mode = len(sys.argv) == 5
    if figure_mode:
        if sys.argv[4] != "--figure":
            print(f"unknown option: {sys.argv[4]}", file=sys.stderr)
            return 2
        dpi = int(sys.argv[3])
        validate_standalone_figure(source, dpi=dpi)
    pages = render_pdf(source, output, dpi=dpi, min_width=300 if figure_mode else 1000)
    print(f"rendered {len(pages)} pages to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
