from __future__ import annotations

from pathlib import Path
import re
import shutil
import sys
import zipfile

try:
    from paper.scripts.validate_manuscript import REQUIRED_FIGURE_IDS
except ModuleNotFoundError:
    from validate_manuscript import REQUIRED_FIGURE_IDS


INPUT_RE = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")


def _active_tex_sources(paper_root: Path) -> list[Path]:
    paper_root = paper_root.resolve()
    entry = paper_root / "survey.tex"
    if not entry.is_file():
        raise FileNotFoundError(entry)
    sources: list[Path] = []
    visited: set[Path] = set()

    def visit(path: Path) -> None:
        resolved = path.resolve()
        try:
            resolved.relative_to(paper_root)
        except ValueError as exc:
            raise ValueError(f"TeX input escapes paper root: {path}") from exc
        if resolved in visited:
            return
        if not resolved.is_file():
            raise FileNotFoundError(f"missing active TeX input: {resolved.name}")
        visited.add(resolved)
        sources.append(resolved)
        source = resolved.read_text(encoding="utf-8")
        for match in INPUT_RE.finditer(source):
            child = paper_root / match.group(1).strip()
            if not child.suffix:
                child = child.with_suffix(".tex")
            visit(child)

    visit(entry)
    return sources


def collect_submission_files(paper_root: Path) -> dict[str, Path]:
    """Return the complete, flat filename-to-source map for submission."""
    paper_root = Path(paper_root).resolve()
    files: dict[str, Path] = {}

    def add(path: Path, export_name: str | None = None) -> None:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"missing submission dependency: {path.name}")
        name = export_name or resolved.name
        if "/" in name or "\\" in name:
            raise ValueError(f"non-flat export name: {name}")
        if name in files and files[name] != resolved:
            raise ValueError(
                f"filename collision while flattening: {name} maps to "
                f"{files[name]} and {resolved}"
            )
        files[name] = resolved

    for source in _active_tex_sources(paper_root):
        add(source)

    for name in ("references.bib", "elsarticle-num.bst", "elsarticle.cls", "highlights.txt"):
        add(paper_root / name)

    for figure_id in sorted(REQUIRED_FIGURE_IDS):
        add(paper_root / "build" / "figures" / f"{figure_id}.pdf")

    add(paper_root.parent / "output" / "pdf" / "ArbFreeIVS_Survey.pdf")
    return dict(sorted(files.items()))


def _rewrite_flat_tex(source: str) -> str:
    def replace_input(match: re.Match[str]) -> str:
        target = Path(match.group(1).strip()).name
        if target.endswith(".tex"):
            target = target[:-4]
        command = "include" if match.group(0).lstrip().startswith(r"\include") else "input"
        return rf"\{command}{{{target}}}"

    source = INPUT_RE.sub(replace_input, source)
    source = re.sub(
        r"build/figures/([A-Za-z0-9_-]+\.pdf)",
        r"\1",
        source,
    )
    return source


def _write_deterministic_zip(source_dir: Path, archive: Path) -> None:
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(source_dir.iterdir(), key=lambda item: item.name.lower()):
            if not path.is_file():
                raise ValueError(f"submission directory is not flat: {path}")
            info = zipfile.ZipInfo(path.name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            bundle.writestr(info, path.read_bytes())


def package_submission(paper_root: Path, output_dir: Path) -> Path:
    """Create a validated flat submission directory and deterministic ZIP."""
    paper_root = Path(paper_root).resolve()
    output_dir = Path(output_dir).resolve()
    files = collect_submission_files(paper_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "ArbFreeIVS_JOCS"
    staging = output_dir / ".ArbFreeIVS_JOCS.staging"
    archive = output_dir / "ArbFreeIVS_JOCS.zip"

    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        for name, source in files.items():
            destination = staging / name
            if source.suffix.lower() == ".tex":
                destination.write_text(
                    _rewrite_flat_tex(source.read_text(encoding="utf-8")),
                    encoding="utf-8",
                    newline="\n",
                )
            else:
                shutil.copyfile(source, destination)

        if any(path.is_dir() for path in staging.iterdir()):
            raise ValueError("submission staging directory is not flat")
        if target.exists():
            shutil.rmtree(target)
        staging.replace(target)
        if archive.exists():
            archive.unlink()
        _write_deterministic_zip(target, archive)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return archive


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: package_submission.py PAPER_ROOT OUTPUT_DIR")
        return 2
    archive = package_submission(Path(argv[1]), Path(argv[2]))
    print(f"submission package created: {archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
