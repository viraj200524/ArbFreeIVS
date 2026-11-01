from __future__ import annotations

from pathlib import Path
import csv
import re
import sys


REQUIRED_INPUTS = [
    "sections/01_introduction",
    "sections/02_methodology",
    "sections/03_foundations",
    "sections/04_taxonomy",
    "sections/05_constraints",
    "sections/06_computational_comparison",
    "sections/07_evaluation",
    "sections/08_model_selection",
    "sections/09_limitations",
    "sections/10_future_work",
    "sections/11_conclusion",
]

MATRIX_COLUMNS = {
    "paper_short_name",
    "citekey",
    "year",
    "task",
    "market",
    "representation",
    "conditioning",
    "constraint_mechanism",
    "guarantee_domain",
    "dataset",
    "metrics",
    "calibration_cost",
    "sampling_cost",
    "code_status",
    "comparability_note",
}

REQUIRED_FIGURE_IDS = {
    "jocs_01_surface_arbitrage",
    "jocs_02_method_evolution",
    "jocs_04_arbfree_vae_pipeline",
    "jocs_05_constraint_taxonomy",
    "jocs_06_evaluation_pipeline",
    "jocs_08_smile_deformations",
}


INPUT_PATTERN = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")


def discover_tex_sources(root: Path) -> list[Path]:
    """Return survey.tex and its recursive local inputs in discovery order."""
    root = Path(root).resolve()
    entry_point = root / "survey.tex"
    if not entry_point.exists():
        return []

    discovered: list[Path] = []
    visited: set[Path] = set()

    def visit(path: Path) -> None:
        resolved = path.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"TeX input escapes manuscript root: {path}") from exc
        if resolved in visited:
            return
        visited.add(resolved)
        if not resolved.exists():
            return
        discovered.append(resolved)
        source = resolved.read_text(encoding="utf-8")
        for match in INPUT_PATTERN.finditer(source):
            child = root / match.group(1).strip()
            if child.suffix == "":
                child = child.with_suffix(".tex")
            visit(child)

    visit(entry_point)
    return discovered


def validate_template_contract(main_text: str, active_text: str) -> list[str]:
    """Return violations of the Elsevier class and single numeric citation policy."""
    errors: list[str] = []
    if r"\documentclass[preprint,12pt]{elsarticle}" not in main_text:
        errors.append("manuscript must use the elsarticle preprint,12pt class")
    if r"\biboptions{numbers,sort&compress}" not in main_text:
        errors.append("manuscript must enable numbers,sort&compress bibliography options")
    if r"\bibliographystyle{elsarticle-num}" not in main_text:
        errors.append("manuscript must use elsarticle-num bibliography style")
    if re.search(r"\\(?:citet|citep|citeauthor|citeyear)\*?\s*\{", active_text):
        errors.append("mixed citation command found; use \\cite throughout")
    if "IEEEtran" in active_text or r"\usepackage{cite}" in active_text:
        errors.append("IEEE citation or document configuration remains in active sources")
    return errors


def validate_active_outline(main_text: str) -> list[str]:
    """Validate the exact top-level section input sequence."""
    errors: list[str] = []
    inputs = [match.group(1).strip().removesuffix(".tex") for match in INPUT_PATTERN.finditer(main_text)]
    section_inputs = [name for name in inputs if name.startswith("sections/")]
    for required in REQUIRED_INPUTS:
        if required not in section_inputs:
            errors.append(f"missing active section input: {required}")
    duplicates = sorted({name for name in section_inputs if section_inputs.count(name) > 1})
    for duplicate in duplicates:
        errors.append(f"duplicate active section input: {duplicate}")
    present_required = [name for name in section_inputs if name in REQUIRED_INPUTS]
    expected_present = [name for name in REQUIRED_INPUTS if name in section_inputs]
    if present_required != expected_present:
        errors.append("active section inputs are out of order")
    return errors


def validate_deprecated_artifacts(active_text: str) -> list[str]:
    """Reject manuscript artifacts that the approved design removed."""
    errors: list[str] = []
    if r"\label{tab:future-roadmap}" in active_text:
        errors.append("removed roadmap table remains active: tab:future-roadmap")
    return errors


def validate_draft_residue(active_text: str) -> list[str]:
    """Reject reader-visible editorial instructions and defensive caption notes."""
    visible_text = "\n".join(
        line.split("%", 1)[0] for line in active_text.splitlines()
    )
    patterns = (
        r"must be confirmed before submission",
        r"must be supplied and approved(?: by all authors)? before submission",
        r"authors? must confirm the final",
        r"intentionally contextual rather than pooled",
        r"not reported(?:''|\b) is retained where",
        r"intentionally left as (?:``)?not reported",
        r"built around a project reference set",
        r"recorded as not reported",
    )
    errors: list[str] = []
    for pattern in patterns:
        match = re.search(pattern, visible_text, re.IGNORECASE)
        if match:
            excerpt = re.sub(r"\s+", " ", match.group(0)).strip()
            errors.append(f"reader-visible drafting residue: {excerpt}")
    return errors


def validate_source_hygiene(source_text: str) -> list[str]:
    """Reject internal authoring instructions and visible identity placeholders."""
    errors: list[str] = []
    editorial_comment = re.compile(
        r"(?mi)^\s*%.*\b(?:provisional|placeholder|before (?:journal )?submission|"
        r"add the approved|author action|complete author)\b"
    )
    for match in editorial_comment.finditer(source_text):
        excerpt = re.sub(r"\s+", " ", match.group(0)).strip()
        errors.append(f"internal editorial comment remains: {excerpt}")
    for match in re.finditer(
        r"\\author(?:\[[^\]]+\])?\{Author (?:One|Two|Three|Four)\}",
        source_text,
    ):
        errors.append(f"placeholder author remains: {match.group(0)}")
    if re.search(
        r"pdfauthor\s*=\s*\{[^}]*\b(?:confirmation required|placeholder|unknown)\b[^}]*\}",
        source_text,
        re.IGNORECASE,
    ):
        errors.append("placeholder PDF metadata remains: pdfauthor")
    return errors


def validate_submission_metadata(active_text: str) -> list[str]:
    """Require the supplied author identities and end-matter statements."""
    errors: list[str] = []
    authors = (
        ("Kavya Rambhia", "knrambhia_b23@ce.vjti.ac.in"),
        ("Mihir Katakdhond", "mnkatakdhond_b23@ce.vjti.ac.in"),
        ("Swayam Shah", "skshah_b23@ce.vjti.ac.in"),
        ("Viraj Vora", "vrvorra_b23@ce.vjti.ac.in"),
        ("Sandip Shingade", "stshingade@it.vjti.ac.in"),
    )
    for name, email in authors:
        if name not in active_text or email not in active_text:
            errors.append(f"missing author identity or email: {name}")
    for orcid in (
        "0009-0007-9049-9827",
        "0009-0009-0818-0353",
        "0009-0005-8092-547X",
        "0009-0005-3855-0686",
        "0000-0001-9625-6948",
    ):
        if orcid not in active_text:
            errors.append(f"missing supplied ORCID: {orcid}")
    required_sections = (
        "CRediT authorship contribution statement",
        "Declaration of competing interest",
        "Acknowledgments",
        "Data availability",
    )
    for heading in required_sections:
        if rf"\section*{{{heading}}}" not in active_text:
            errors.append(f"missing submission statement: {heading}")
    if "Department of Computer Engineering and Information Technology" not in active_text:
        errors.append("missing combined Computer Engineering and Information Technology affiliation")
    credit = re.search(
        r"\\textbf\{Sandip Shingade:\}(.*?)(?=\\textbf|\\section\*|\Z)",
        active_text,
        re.DOTALL,
    )
    required_roles = ("Project administration", "Validation", "Writing -- review and editing")
    if not credit or any(role not in credit.group(1) for role in required_roles):
        errors.append("missing requested CRediT roles for Sandip Shingade")
    corresponding_authors = [
        line
        for line in active_text.splitlines()
        if r"\author" in line and r"\corref{cor1}" in line
    ]
    if (
        len(corresponding_authors) != 1
        or "Sandip Shingade" not in corresponding_authors[0]
        or r"\cortext[cor1]" not in active_text
    ):
        errors.append("corresponding author must be Sandip Shingade")
    credit_statement = re.search(
        r"\\section\*\{CRediT authorship contribution statement\}(.*?)(?=\\section\*|\Z)",
        active_text,
        re.DOTALL,
    )
    if credit_statement:
        for name, roles in re.findall(
            r"\\textbf\{([^{}]+):\}(.*?)(?=\\textbf\{|\Z)",
            credit_statement.group(1),
            re.DOTALL,
        ):
            if name.strip() != "Sandip Shingade" and "Project administration" in roles:
                errors.append(
                    "Project administration must be assigned only to Sandip Shingade"
                )
    return errors


def validate_keywords(main_text: str) -> list[str]:
    """Require an alphabetical keyword list with technical and economic coverage."""
    match = re.search(
        r"\\begin\{keyword\}(.*?)\\end\{keyword\}",
        main_text,
        re.DOTALL,
    )
    if not match:
        return ["missing keyword environment"]
    keywords = [
        re.sub(r"\s+", " ", item).strip()
        for item in re.split(r"\\sep", match.group(1))
        if item.strip()
    ]
    errors: list[str] = []
    if keywords != sorted(keywords, key=str.casefold):
        errors.append("keywords must appear in alphabetical order")
    technical = {"arbitrage constraints", "generative modelling", "scientific machine learning"}
    economic = {"computational finance", "option pricing", "risk management"}
    lowered = {keyword.casefold() for keyword in keywords}
    if not (lowered & technical) or not (lowered & economic):
        errors.append("keywords must include technical and economic terms")
    return errors


def validate_introduction_structure(introduction_text: str) -> list[str]:
    """Require two explicit contributions followed by a compact section guide."""
    errors: list[str] = []
    enumerations = re.findall(
        r"\\begin\{enumerate\}(.*?)\\end\{enumerate\}",
        introduction_text,
        re.DOTALL,
    )
    contribution_count = sum(
        len(re.findall(r"\\item\b", block)) for block in enumerations
    )
    if contribution_count != 2:
        errors.append("introduction must contain exactly two contribution points")
    if not (
        "Section~\\ref{sec:methodology}" in introduction_text
        and "sec:future-work" in introduction_text
    ):
        errors.append("introduction must include a section guide after the contributions")
    return errors


def validate_full_width_figures(active_text: str) -> list[str]:
    """Allow only the requested Figure 4 to use a single column."""
    single_column = re.findall(
        r"\\begin\{figure\}(?!\*)(.*?)\\end\{figure\}",
        active_text,
        re.DOTALL,
    )
    if len(single_column) > 1 or any(
        r"\label{fig:constraint-taxonomy}" not in block
        for block in single_column
    ):
        return ["single-column figure remains in active manuscript"]
    return []


def validate_comparison_table_spacing(table_text: str) -> list[str]:
    """Prevent loose row padding in the two dense comparison tables."""
    errors: list[str] = []
    match = re.search(
        r"\\renewcommand\{\\arraystretch\}\{([0-9]+(?:\.[0-9]+)?)\}",
        table_text,
    )
    if match and float(match.group(1)) > 1.05:
        errors.append(
            f"comparison table row spacing exceeds 1.05: {match.group(1)}"
        )
    tabularx = re.search(r"\\begin\{tabularx\}[^\n]+", table_text)
    if tabularx and re.search(
        r"(?<![A-Za-z])(?:X|Y)(?![A-Za-z])", tabularx.group(0)
    ):
        errors.append("dense literature table uses a stretched X/Y column")
    return errors


def validate_language_consistency(active_text: str) -> list[str]:
    """Enforce the British-English house style selected by the manuscript title."""
    checked_text = re.sub(
        r"\\section\*\{CRediT authorship contribution statement\}.*?(?=\\section\*|\Z)",
        "",
        active_text,
        flags=re.DOTALL,
    )
    checked_text = checked_text.replace("organization={", "={")
    us_variants = (
        r"parameterizations?",
        r"normalizations?",
        r"optimizations?",
        r"initializations?",
        r"artifacts?",
        r"behaviors?",
        r"stylized",
        r"organiz(?:e|es|ed|ing|ation|ations)",
        r"summariz(?:e|es|ed|ing)",
        r"regulariz(?:e|es|ed|ing|ation)",
        r"normaliz(?:e|es|ed|ing)",
        r"realiz(?:e|es|ed|ing)",
        r"emphasiz(?:e|es|ed|ing)",
        r"standardiz(?:e|es|ed|ing|ation)",
        r"idealiz(?:e|es|ed|ing)",
        r"stabiliz(?:e|es|ed|ing)",
        r"amortiz(?:e|es|ed|ing|ation)",
        r"visualiz(?:e|es|ed|ing|ation|ations)",
        r"discretization",
        r"optimizers?",
    )
    errors: list[str] = []
    for variant in us_variants:
        match = re.search(rf"\b(?:{variant})\b", checked_text, re.IGNORECASE)
        if match:
            errors.append(
                f"British-English consistency violation: {match.group(0)}"
            )
    return errors


def validate_prose_style(active_text: str) -> list[str]:
    """Reject stock phrases that make otherwise technical prose sound generic."""
    patterns = (
        r"it is worth noting",
        r"\bcomprehensive\b",
        r"\bunderscores?\b",
        r"\bpivotal\b",
        r"\brobust\b",
        r"\bdelves?\b",
        r"\bmultifaceted\b",
        r"\bnuanced\b",
        r"\bseamless(?:ly)?\b",
        r"\bparamount\b",
        r"\bcrucial\b",
        r"\bholistic\b",
        r"\btransformative\b",
        r"\bgroundbreaking\b",
        r"\bcutting-edge\b",
        r"\btapestry\b",
        r"\brealm\b",
    )
    errors: list[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, active_text, re.IGNORECASE):
            errors.append(f"stock prose expression: {match.group(0)}")
    return errors


def validate_run_in_headings(active_text: str) -> list[str]:
    """Prevent doubled punctuation added by elsarticle run-in headings."""
    errors: list[str] = []
    for match in re.finditer(r"\\paragraph\{([^}]*)\}", active_text):
        heading = match.group(1).strip()
        if heading.endswith((".", ":", ";", "!", "?")):
            errors.append(
                f"run-in paragraph heading has terminal punctuation: {heading}"
            )
    return errors


def validate_recent_preprints(bib: str) -> list[str]:
    errors: list[str] = []
    starts = list(re.finditer(r"(?m)^@(\w+)\s*\{\s*([^,]+),", bib))
    for index, match in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(bib)
        entry_type = match.group(1).lower()
        key = match.group(2).strip()
        entry = bib[match.start() : end]
        year_match = re.search(r'(?i)\byear\s*=\s*[\{"]?(\d{4})', entry)
        if entry_type != "misc" or not year_match or int(year_match.group(1)) < 2025:
            continue
        required = {
            "eprint": r"(?i)\beprint\s*=",
            "archivePrefix": r"(?i)\barchivePrefix\s*=",
            "urldate": r"(?i)\burldate\s*=",
        }
        missing = [name for name, pattern in required.items() if not re.search(pattern, entry)]
        if missing:
            errors.append(f"recent preprint {key} missing: {', '.join(missing)}")
    return errors


def validate_matrix(path: Path) -> list[str]:
    if not path.exists():
        return [f"missing literature matrix: {path}"]
    errors: list[str] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        for column in sorted(MATRIX_COLUMNS - columns):
            errors.append(f"literature matrix missing column: {column}")
        seen: set[str] = set()
        for line_number, row in enumerate(reader, start=2):
            key = (row.get("citekey") or "").strip()
            if key in seen:
                errors.append(f"literature matrix duplicate citekey at line {line_number}: {key}")
            seen.add(key)
            for column in ("guarantee_domain", "comparability_note"):
                if column in columns and not (row.get(column) or "").strip():
                    errors.append(f"literature matrix blank {column} at line {line_number}")
    return errors


def validate_guarantee_language(text: str) -> list[str]:
    errors: list[str] = []
    prose_lines = [
        line
        for line in text.splitlines()
        if not line.lstrip().startswith(("\\title", "\\bibliographystyle", "\\bibliography"))
    ]
    prose = " ".join(prose_lines)
    scope_markers = (
        "on the tested",
        "on fitted",
        "on the fitted",
        "on its certified",
        "under stated",
        "under the stated",
        "within the",
        "subject to",
        "by construction",
        "admissible model",
        "parameter restriction",
        "reported as",
    )
    for sentence in re.split(r"(?<=[.!?])\s+", prose):
        lowered = sentence.lower()
        if "arbitrage-free" not in lowered:
            continue
        if not re.search(r"\b(is|are|remains?|produces?|guarantees?)\b[^.]*arbitrage-free", lowered):
            continue
        if not any(marker in lowered for marker in scope_markers):
            excerpt = re.sub(r"\s+", " ", sentence).strip()
            errors.append(f"unqualified arbitrage-free claim: {excerpt[:180]}")
    return errors


def validate_comparison_table(text: str) -> list[str]:
    errors: list[str] = []
    required_headings = (
        "Task",
        "Data",
        "Constraint",
        "Guarantee domain",
        "Metrics",
        "Comparability",
    )
    for heading in required_headings:
        if heading not in text:
            errors.append(f"comparison table missing heading: {heading}")
    for row in re.split(r"\\\\", text):
        if r"\%" in row and "reported" not in row.lower():
            errors.append(f"comparison table percentage lacks reported label: {row.strip()[:140]}")
    return errors


def validate_literature_table(text: str) -> list[str]:
    """Require a first-position, citation-only reference column."""
    errors: list[str] = []
    cleaned = re.sub(r"\\(?:toprule|midrule|bottomrule)\b", "", text)
    rows = [row.strip() for row in re.split(r"\\\\", cleaned) if row.strip()]
    if not rows:
        return ["literature table is empty"]
    headers = [cell.strip() for cell in rows[0].split("&")]
    if "Paper" not in headers or "Ref." not in headers:
        return ["literature table requires a dedicated Ref. column beside Paper"]
    if headers[0] != "Ref.":
        errors.append("literature table requires Ref. as its first column")
    ref_index = headers.index("Ref.")
    citation_only = re.compile(
        r"^\\cite\{[^}]+\}(?:\s*[,;]?\s*\\cite\{[^}]+\})*$"
    )
    for row in rows[1:]:
        cells = [cell.strip() for cell in row.split("&")]
        if len(cells) <= ref_index:
            continue
        ref_cell = cells[ref_index]
        if ref_cell and not citation_only.fullmatch(ref_cell):
            errors.append(f"literature table requires citation-only Ref. cell: {ref_cell[:80]}")
    return errors


def validate_figure_lineage(
    path: Path, bib_keys: set[str], required_ids: set[str] | None = None
) -> list[str]:
    """Validate figure attribution, bibliography keys, and direct-reuse licences."""
    required_ids = REQUIRED_FIGURE_IDS if required_ids is None else required_ids
    required_columns = {
        "figure_id",
        "caption_mode",
        "source_keys",
        "source_url",
        "licence",
        "redraw_notes",
    }
    if not path.exists():
        return [f"missing figure lineage registry: {path}"]
    errors: list[str] = []
    seen: set[str] = set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        for column in sorted(required_columns - columns):
            errors.append(f"figure lineage missing column: {column}")
        for line_number, row in enumerate(reader, start=2):
            figure_id = (row.get("figure_id") or "").strip()
            mode = (row.get("caption_mode") or "").strip()
            source_keys = [
                key.strip()
                for key in (row.get("source_keys") or "").split(";")
                if key.strip()
            ]
            if figure_id in seen:
                errors.append(f"duplicate figure lineage id at line {line_number}: {figure_id}")
            seen.add(figure_id)
            if mode in {"adapted", "synthesis"} and not source_keys:
                errors.append(f"{figure_id} {mode} figure requires source_keys")
            for key in source_keys:
                if key not in bib_keys:
                    errors.append(f"{figure_id} uses unknown bibliography key: {key}")
            licence = (row.get("licence") or "").strip().lower()
            if mode == "direct-reuse" and licence in {"", "unknown", "not-applicable"}:
                errors.append(f"{figure_id} direct reuse requires a verified licence")
    for missing in sorted(required_ids - seen):
        errors.append(f"missing figure lineage id: {missing}")
    for unexpected in sorted(seen - required_ids):
        errors.append(f"unexpected figure lineage id: {unexpected}")
    return errors


def validate(root: Path) -> list[str]:
    errors: list[str] = []
    survey_path = root / "survey.tex"
    if not survey_path.exists():
        return ["missing manuscript entry point: survey.tex"]

    bib_path = root / "references.bib"
    bib = bib_path.read_text(encoding="utf-8") if bib_path.exists() else ""
    bib_keys = set(re.findall(r"@[A-Za-z]+\s*\{\s*([^,]+)", bib))
    cited: set[str] = set()
    sources = discover_tex_sources(root)
    active_text_parts: list[str] = []
    for path in sources:
        source = path.read_text(encoding="utf-8")
        active_text_parts.append(source)
        errors.extend(validate_source_hygiene(source))
        for group in re.findall(r"\\cite\w*\{([^}]+)\}", source):
            cited.update(key.strip() for key in group.split(",") if key.strip())
        errors.extend(validate_guarantee_language(source))
    if sources:
        main_text = sources[0].read_text(encoding="utf-8")
        active_text = "\n".join(active_text_parts)
        errors.extend(
            validate_template_contract(
                main_text, active_text
            )
        )
        errors.extend(validate_active_outline(main_text))
        errors.extend(validate_deprecated_artifacts(active_text))
        errors.extend(validate_draft_residue(active_text))
        errors.extend(validate_submission_metadata(active_text))
        errors.extend(validate_keywords(main_text))
        introduction = next(
            (
                source.read_text(encoding="utf-8")
                for source in sources
                if source.name == "01_introduction.tex"
            ),
            "",
        )
        errors.extend(validate_introduction_structure(introduction))
        errors.extend(validate_full_width_figures(active_text))
        errors.extend(validate_language_consistency(active_text))
        errors.extend(validate_prose_style(active_text))
        errors.extend(validate_run_in_headings(active_text))
        literature_labels = (
            r"\label{tab:design-taxonomy}",
            r"\label{tab:evidence-guarantees}",
            r"\label{tab:computational-characteristics}",
        )
        for source in active_text_parts:
            for table in re.findall(
                r"\\begin\{table\*?\}.*?\\end\{table\*?\}", source, re.DOTALL
            ):
                if any(label in table for label in literature_labels):
                    errors.extend(validate_comparison_table_spacing(table))
                    tabular_match = re.search(
                        r"\\begin\{tabularx?\}.*?\n(.*?)\\end\{tabularx?\}",
                        table,
                        re.DOTALL,
                    )
                    if tabular_match:
                        errors.extend(validate_literature_table(tabular_match.group(1)))
    for key in sorted(cited - bib_keys):
        errors.append(f"missing bibliography key: {key}")
    errors.extend(validate_recent_preprints(bib))

    matrix_path = root / "research" / "literature_matrix.csv"
    if matrix_path.exists():
        errors.extend(validate_matrix(matrix_path))
    lineage_path = root / "research" / "figure_lineage.csv"
    if lineage_path.exists():
        errors.extend(validate_figure_lineage(lineage_path, bib_keys))
    return errors


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "paper")
    failures = validate(root)
    print("\n".join(failures) if failures else "manuscript validation passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
