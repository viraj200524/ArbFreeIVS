from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import importlib
import csv
import unittest


def load_validate():
    try:
        module = importlib.import_module("paper.scripts.validate_manuscript")
    except ModuleNotFoundError as exc:
        raise AssertionError("validate_manuscript module is missing") from exc
    if not hasattr(module, "validate"):
        raise AssertionError("validate(root) API is missing")
    return module.validate


def load_render_pdf():
    try:
        module = importlib.import_module("paper.scripts.render_pdf")
    except ModuleNotFoundError as exc:
        raise AssertionError("render_pdf module is missing") from exc
    if not hasattr(module, "render_pdf"):
        raise AssertionError("render_pdf(source, output_dir) API is missing")
    return module.render_pdf


def load_inspect_build():
    try:
        module = importlib.import_module("paper.scripts.inspect_build")
    except ModuleNotFoundError as exc:
        raise AssertionError("inspect_build module is missing") from exc
    if not hasattr(module, "inspect_build"):
        raise AssertionError("inspect_build(log_path, pdf_path) API is missing")
    return module.inspect_build


class ManuscriptValidationTests(unittest.TestCase):
    def test_discovers_only_transitively_input_tex_files(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sections").mkdir()
            (root / "survey.tex").write_text(
                r"\input{sections/live}", encoding="utf-8"
            )
            (root / "sections/live.tex").write_text("Live", encoding="utf-8")
            (root / "sections/legacy.tex").write_text(
                r"Legacy \citep{unused}", encoding="utf-8"
            )

            found = module.discover_tex_sources(root)

            self.assertEqual(
                [path.relative_to(root).as_posix() for path in found],
                ["survey.tex", "sections/live.tex"],
            )

    def test_requires_elsarticle_numeric_contract(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        invalid = r"""\documentclass[journal]{IEEEtran}
        Text \citep{A}. \bibliographystyle{IEEEtran}"""

        errors = module.validate_template_contract(invalid, invalid)

        self.assertTrue(any("elsarticle" in error for error in errors))
        self.assertTrue(any("elsarticle-num" in error for error in errors))
        self.assertTrue(any("mixed citation command" in error for error in errors))

    def test_accepts_single_numeric_citation_contract(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        valid = r"""\documentclass[preprint,12pt]{elsarticle}
        \biboptions{numbers,sort&compress}
        Text \cite{A}. \bibliographystyle{elsarticle-num}"""

        self.assertEqual(module.validate_template_contract(valid, valid), [])

    def test_reports_missing_bib_key(self):
        validate = load_validate()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "survey.tex").write_text(
                r"\section{Introduction}\cite{missing}", encoding="utf-8"
            )
            (root / "references.bib").write_text("", encoding="utf-8")
            errors = validate(root)
            self.assertTrue(any("missing" in error for error in errors))

    def test_active_outline_requires_future_work_input(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        inputs = [
            "sections/01_introduction",
            "sections/02_methodology",
            "sections/03_foundations",
            "sections/04_taxonomy",
            "sections/05_constraints",
            "sections/06_computational_comparison",
            "sections/07_evaluation",
            "sections/08_model_selection",
            "sections/09_limitations",
            "sections/11_conclusion",
        ]
        source = "\n".join(rf"\input{{{name}}}" for name in inputs)

        errors = module.validate_active_outline(source)

        self.assertIn(
            "missing active section input: sections/10_future_work", errors
        )

    def test_rejects_removed_future_roadmap_table(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        self.assertTrue(
            hasattr(module, "validate_deprecated_artifacts"),
            "validate_deprecated_artifacts(active_text) API is missing",
        )
        text = r"\caption{Research roadmap}\label{tab:future-roadmap}"
        self.assertEqual(
            module.validate_deprecated_artifacts(text),
            ["removed roadmap table remains active: tab:future-roadmap"],
        )

    def test_rejects_reader_visible_drafting_residue(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        self.assertTrue(
            hasattr(module, "validate_draft_residue"),
            "validate_draft_residue(active_text) API is missing",
        )
        text = (
            "Corresponding-author details must be confirmed before submission.\n"
            "Dataset descriptions are intentionally contextual rather than pooled.\n"
            "Not reported is retained where measurements are unavailable."
        )

        errors = module.validate_draft_residue(text)

        self.assertEqual(len(errors), 3)
        self.assertTrue(all("drafting residue" in error for error in errors))

    def test_rejects_internal_editorial_comments_and_placeholder_authors(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        self.assertTrue(
            hasattr(module, "validate_source_hygiene"),
            "validate_source_hygiene(source_text) API is missing",
        )
        source = (
            "% Replace the provisional author metadata before submission.\n"
            "\\author[inst1]{Author One}\n"
            "pdfauthor={Author confirmation required}\n"
        )

        errors = module.validate_source_hygiene(source)

        self.assertEqual(len(errors), 3)
        self.assertTrue(any("editorial comment" in error for error in errors))
        self.assertTrue(any("placeholder author" in error for error in errors))
        self.assertTrue(any("placeholder PDF metadata" in error for error in errors))

    def test_submission_metadata_requires_authors_and_declarations(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        self.assertTrue(
            hasattr(module, "validate_submission_metadata"),
            "validate_submission_metadata(main_text) API is missing",
        )
        errors = module.validate_submission_metadata(
            r"\author[inst1]{Kavya Rambhia}\section*{Data availability}"
        )

        self.assertTrue(any("missing author" in error for error in errors))
        self.assertTrue(any("CRediT" in error for error in errors))
        self.assertTrue(any("competing interest" in error for error in errors))
        self.assertTrue(any("Acknowledgments" in error for error in errors))
        self.assertIn(
            "missing supplied ORCID: 0009-0005-3855-0686",
            errors,
        )
        self.assertIn(
            "missing supplied ORCID: 0000-0001-9625-6948",
            errors,
        )

    def test_submission_metadata_accepts_complete_author_block(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        source = r"""
        \author[inst1]{Kavya Rambhia}\ead{knrambhia_b23@ce.vjti.ac.in}
        \author[inst1]{Mihir Katakdhond}\ead{mnkatakdhond_b23@ce.vjti.ac.in}
        \author[inst1]{Swayam Shah}\ead{skshah_b23@ce.vjti.ac.in}
        \author[inst1]{Viraj Vora}\ead{vrvorra_b23@ce.vjti.ac.in}
        \author[inst1]{Sandip Shingade\corref{cor1}}\ead{stshingade@it.vjti.ac.in}
        \cortext[cor1]{Corresponding author.}
        ORCID: 0009-0007-9049-9827
        ORCID: 0009-0009-0818-0353
        ORCID: 0009-0005-8092-547X
        ORCID: 0009-0005-3855-0686
        ORCID: 0000-0001-9625-6948
        Department of Computer Engineering and Information Technology
        \section*{CRediT authorship contribution statement}
        \textbf{Sandip Shingade:} Project administration, Supervision, Validation, Writing -- review and editing.
        \section*{Declaration of competing interest}
        \section*{Acknowledgments}
        \section*{Data availability}
        """

        self.assertEqual(module.validate_submission_metadata(source), [])

    def test_corresponding_author_is_sandip_shingade(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        source = r"""
        \author[inst1]{Kavya Rambhia\corref{cor1}}\ead{knrambhia_b23@ce.vjti.ac.in}
        \author[inst1]{Mihir Katakdhond}\ead{mnkatakdhond_b23@ce.vjti.ac.in}
        \author[inst1]{Swayam Shah}\ead{skshah_b23@ce.vjti.ac.in}
        \author[inst1]{Viraj Vora}\ead{vrvorra_b23@ce.vjti.ac.in}
        \author[inst1]{Sandip Shingade}\ead{stshingade@it.vjti.ac.in}
        \cortext[cor1]{Corresponding author.}
        ORCID: 0009-0007-9049-9827
        ORCID: 0009-0009-0818-0353
        ORCID: 0009-0005-8092-547X
        ORCID: 0009-0005-3855-0686
        ORCID: 0000-0001-9625-6948
        Department of Computer Engineering and Information Technology
        \section*{CRediT authorship contribution statement}
        \textbf{Sandip Shingade:} Project administration, Supervision, Validation, Writing -- review and editing.
        \section*{Declaration of competing interest}
        \section*{Acknowledgments}
        \section*{Data availability}
        """

        errors = module.validate_submission_metadata(source)

        self.assertIn(
            "corresponding author must be Sandip Shingade",
            errors,
        )

    def test_project_administration_is_reserved_for_sandip(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        source = r"""
        \section*{CRediT authorship contribution statement}
        \textbf{Kavya Rambhia:} Conceptualization, Project administration.
        \textbf{Sandip Shingade:} Project administration, Supervision,
        Validation, Writing -- review and editing.
        """

        errors = module.validate_submission_metadata(source)

        self.assertTrue(
            any("Project administration must be assigned only to Sandip Shingade" in error for error in errors)
        )

    def test_keywords_must_be_alphabetical_and_include_technical_and_economic_terms(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        bad = r"""
        \begin{keyword}
        volatility surface \sep generative modelling
        \end{keyword}
        """

        errors = module.validate_keywords(bad)

        self.assertTrue(any("alphabetical" in error for error in errors))
        self.assertTrue(any("technical and economic" in error for error in errors))

    def test_keywords_accept_alphabetical_balanced_list(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        good = r"""
        \begin{keyword}
        arbitrage constraints \sep computational finance \sep generative modelling
        \sep implied volatility surface \sep option pricing \sep risk management
        \end{keyword}
        """

        self.assertEqual(module.validate_keywords(good), [])

    def test_introduction_requires_two_contribution_points_and_section_guide(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        bad = r"""
        \section{Introduction}
        The survey makes four contributions.
        """

        errors = module.validate_introduction_structure(bad)

        self.assertTrue(any("exactly two contribution points" in error for error in errors))
        self.assertTrue(any("section guide" in error for error in errors))

    def test_introduction_accepts_two_contribution_points_and_section_guide(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        good = r"""
        \section{Introduction}
        \begin{enumerate}
        \item First contribution.
        \item Second contribution.
        \end{enumerate}
        Section~\ref{sec:methodology} explains the review method; Sections~\ref{sec:foundations}--\ref{sec:future-work} develop the analysis.
        """

        self.assertEqual(module.validate_introduction_structure(good), [])

    def test_all_manuscript_figures_must_span_both_columns(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        bad = r"""
        \begin{figure}[tbp]
        \includegraphics[width=\linewidth]{one.pdf}
        \end{figure}
        \begin{figure*}[tbp]
        \includegraphics[width=0.96\textwidth]{two.pdf}
        \end{figure*}
        """

        errors = module.validate_full_width_figures(bad)

        self.assertEqual(errors, ["single-column figure remains in active manuscript"])

    def test_constraint_taxonomy_is_the_only_allowed_single_column_figure(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        good = r"""
        \begin{figure}[tbp]
        \includegraphics[width=0.96\linewidth]{constraint.pdf}
        \label{fig:constraint-taxonomy}
        \end{figure}
        \begin{figure*}[tbp]
        \includegraphics[width=0.96\textwidth]{surface.pdf}
        \label{fig:surface-arbitrage}
        \end{figure*}
        """

        self.assertEqual(module.validate_full_width_figures(good), [])

    def test_comparison_tables_require_compact_row_spacing(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        self.assertTrue(
            hasattr(module, "validate_comparison_table_spacing"),
            "validate_comparison_table_spacing(table_text) API is missing",
        )
        loose = r"""
        \label{tab:evidence-guarantees}
        \footnotesize
        \renewcommand{\arraystretch}{1.13}
        """

        errors = module.validate_comparison_table_spacing(loose)

        self.assertEqual(
            errors,
            ["comparison table row spacing exceeds 1.05: 1.13"],
        )

    def test_dense_tables_reject_stretched_columns(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        stretched = r"""
        \begin{tabularx}{\textwidth}{@{}L{2cm}Y L{2cm}@{}}
        Paper & Metrics & Status \\
        \end{tabularx}
        """

        errors = module.validate_comparison_table_spacing(stretched)

        self.assertIn(
            "dense literature table uses a stretched X/Y column",
            errors,
        )

    def test_rejects_us_variants_in_british_english_manuscript(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        self.assertTrue(
            hasattr(module, "validate_language_consistency"),
            "validate_language_consistency(active_text) API is missing",
        )
        text = "The parameterization uses normalization and optimization of the artifact."

        errors = module.validate_language_consistency(text)

        self.assertEqual(len(errors), 4)
        self.assertTrue(all("British-English consistency" in error for error in errors))

    def test_rejects_mixed_ise_and_ize_style(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        text = (
            "The review organizes and summarizes results, regularizes the model, "
            "uses normalizing flows, and reports realized volatility."
        )

        errors = module.validate_language_consistency(text)

        self.assertEqual(len(errors), 5)

    def test_language_check_accepts_elsarticle_and_credit_terms(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        text = r"""
        \affiliation[inst1]{organization={Veermata Jijabai Technological Institute}}
        \section*{CRediT authorship contribution statement}
        \textbf{Kavya Rambhia:} Conceptualization, Visualization.
        \section*{Acknowledgments}
        Thank you.
        """

        self.assertEqual(module.validate_language_consistency(text), [])

    def test_rejects_stock_model_like_prose(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        self.assertTrue(
            hasattr(module, "validate_prose_style"),
            "validate_prose_style(active_text) API is missing",
        )
        text = (
            "It is worth noting that the method provides a comprehensive framework. "
            "The results underscore the pivotal role of robust evaluation."
        )

        errors = module.validate_prose_style(text)

        self.assertEqual(len(errors), 5)
        self.assertTrue(all("stock prose" in error for error in errors))

    def test_rejects_terminal_punctuation_in_run_in_heading(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        self.assertTrue(
            hasattr(module, "validate_run_in_headings"),
            "validate_run_in_headings(active_text) API is missing",
        )
        self.assertEqual(
            module.validate_run_in_headings(r"\paragraph{A shared benchmark.}"),
            ["run-in paragraph heading has terminal punctuation: A shared benchmark."],
        )

    def test_recent_preprints_require_arxiv_and_access_date(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        if not hasattr(module, "validate_recent_preprints"):
            self.fail("validate_recent_preprints(bib) API is missing")
        bib = """@misc{Recent2025, title={Recent Work}, year={2025}}"""
        errors = module.validate_recent_preprints(bib)
        self.assertTrue(any("Recent2025" in error for error in errors))

    def test_literature_matrix_requires_comparison_fields(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        if not hasattr(module, "validate_matrix"):
            self.fail("validate_matrix(path) API is missing")
        required = {
            "citekey",
            "year",
            "task",
            "market",
            "representation",
            "constraint_mechanism",
            "guarantee_domain",
            "dataset",
            "metrics",
            "comparability_note",
        }
        with TemporaryDirectory() as tmp:
            matrix = Path(tmp) / "literature_matrix.csv"
            fields = sorted(required - {"comparability_note"})
            with matrix.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow({name: "value" for name in fields})
            errors = module.validate_matrix(matrix)
            self.assertTrue(any("comparability_note" in error for error in errors))

    def test_unqualified_arbitrage_free_claim_is_reported(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        if not hasattr(module, "validate_guarantee_language"):
            self.fail("validate_guarantee_language(text) API is missing")
        errors = module.validate_guarantee_language("The model is arbitrage-free.")
        self.assertEqual(len(errors), 1)

    def test_scoped_arbitrage_free_claim_is_accepted(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        if not hasattr(module, "validate_guarantee_language"):
            self.fail("validate_guarantee_language(text) API is missing")
        errors = module.validate_guarantee_language(
            "The model is arbitrage-free on the tested strike--maturity grid."
        )
        self.assertEqual(errors, [])

    def test_comparison_table_requires_all_context_columns(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        if not hasattr(module, "validate_comparison_table"):
            self.fail("validate_comparison_table(text) API is missing")
        table = r"Task & Data & Constraint & Metrics \\"
        errors = module.validate_comparison_table(table)
        self.assertTrue(any("Guarantee domain" in error for error in errors))
        self.assertTrue(any("Comparability" in error for error in errors))

    def test_comparison_percentage_requires_reported_label(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        if not hasattr(module, "validate_comparison_table"):
            self.fail("validate_comparison_table(text) API is missing")
        table = (
            r"Task & Data & Constraint & Guarantee domain & Metrics & Comparability \\ "
            r"Generation & SPX & M1 & tested grid & 90.8\% compliance & unmatched setup \\"
        )
        errors = module.validate_comparison_table(table)
        self.assertTrue(any("percentage" in error for error in errors))

    def test_reported_percentage_is_accepted(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        if not hasattr(module, "validate_comparison_table"):
            self.fail("validate_comparison_table(text) API is missing")
        table = (
            r"Task & Data & Constraint & Guarantee domain & Metrics & Comparability \\ "
            r"Generation & SPX & M1 & tested grid & reported 90.8\% compliance & unmatched setup \\"
        )
        self.assertEqual(module.validate_comparison_table(table), [])

    def test_literature_table_requires_separate_paper_and_ref_columns(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        bad = (
            r"Paper & Year & Task \\ "
            r"Ning et al. \cite{NingEtAl2023} & 2023 & generation \\"
        )

        errors = module.validate_literature_table(bad)

        self.assertTrue(any("dedicated Ref. column" in error for error in errors))

    def test_literature_table_accepts_citation_only_ref_cells(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        good = (
            r"Ref. & Paper & Year & Task \\ "
            r"\cite{NingEtAl2023} & ArbFreeIV-VAE & 2023 & generation \\"
        )

        self.assertEqual(module.validate_literature_table(good), [])

    def test_literature_table_requires_ref_as_first_column(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        bad = (
            r"Paper & Ref. & Year & Task \\ "
            r"ArbFreeIV-VAE & \cite{NingEtAl2023} & 2023 & generation \\"
        )

        errors = module.validate_literature_table(bad)

        self.assertIn("literature table requires Ref. as its first column", errors)

    def test_literature_table_rejects_prose_in_ref_cell(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        bad = (
            r"Ref. & Paper & Year & Task \\ "
            r"Ning et al. \cite{NingEtAl2023} & ArbFreeIV-VAE & 2023 & generation \\"
        )

        errors = module.validate_literature_table(bad)

        self.assertTrue(any("citation-only Ref. cell" in error for error in errors))

    def test_literature_table_accepts_booktabs_rules(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        table = (
            "\\toprule\n"
            r"Ref. & Paper & Year & Task \\ "
            "\\midrule\n"
            r"\cite{NingEtAl2023} & ArbFreeIV-VAE & 2023 & generation \\ "
            "\\bottomrule"
        )

        self.assertEqual(module.validate_literature_table(table), [])

    def test_figure_lineage_requires_sources_for_adapted_figures(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        with TemporaryDirectory() as tmp:
            lineage = Path(tmp) / "figure_lineage.csv"
            lineage.write_text(
                "figure_id,caption_mode,source_keys,source_url,licence,redraw_notes\n"
                "jocs_04_arbfree_vae_pipeline,adapted,,,,redrawn\n",
                encoding="utf-8",
            )

            errors = module.validate_figure_lineage(
                lineage, {"NingEtAl2023"}, required_ids={"jocs_04_arbfree_vae_pipeline"}
            )

            self.assertTrue(any("requires source_keys" in error for error in errors))

    def test_figure_lineage_rejects_unknown_bibliography_key(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        with TemporaryDirectory() as tmp:
            lineage = Path(tmp) / "figure_lineage.csv"
            lineage.write_text(
                "figure_id,caption_mode,source_keys,source_url,licence,redraw_notes\n"
                "jocs_04_arbfree_vae_pipeline,adapted,UnknownKey,https://example.test,,redrawn\n",
                encoding="utf-8",
            )

            errors = module.validate_figure_lineage(
                lineage, {"NingEtAl2023"}, required_ids={"jocs_04_arbfree_vae_pipeline"}
            )

            self.assertTrue(any("unknown bibliography key" in error for error in errors))

    def test_figure_lineage_requires_verified_licence_for_direct_reuse(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        with TemporaryDirectory() as tmp:
            lineage = Path(tmp) / "figure_lineage.csv"
            lineage.write_text(
                "figure_id,caption_mode,source_keys,source_url,licence,redraw_notes\n"
                "jocs_01_surface_arbitrage,direct-reuse,BreedenLitzenberger1978,https://example.test,unknown,reused\n",
                encoding="utf-8",
            )

            errors = module.validate_figure_lineage(
                lineage, {"BreedenLitzenberger1978"}, required_ids={"jocs_01_surface_arbitrage"}
            )

            self.assertTrue(any("verified licence" in error for error in errors))

    def test_figure_lineage_accepts_complete_synthesis(self):
        module = importlib.import_module("paper.scripts.validate_manuscript")
        with TemporaryDirectory() as tmp:
            lineage = Path(tmp) / "figure_lineage.csv"
            lineage.write_text(
                "figure_id,caption_mode,source_keys,source_url,licence,redraw_notes\n"
                "jocs_01_surface_arbitrage,synthesis,BreedenLitzenberger1978;Roper2010,https://example.test,not-applicable,original redraw\n",
                encoding="utf-8",
            )

            errors = module.validate_figure_lineage(
                lineage,
                {"BreedenLitzenberger1978", "Roper2010"},
                required_ids={"jocs_01_surface_arbitrage"},
            )

            self.assertEqual(errors, [])


class PdfRenderingTests(unittest.TestCase):
    def test_renders_each_page_and_contact_sheet(self):
        from pypdf import PdfWriter

        render_pdf = load_render_pdf()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.pdf"
            output = root / "rendered"
            writer = PdfWriter()
            writer.add_blank_page(width=612, height=792)
            with source.open("wb") as handle:
                writer.write(handle)

            pages = render_pdf(source, output)

            self.assertEqual([path.name for path in pages], ["page-001.png"])
            self.assertTrue((output / "contact-sheet.png").exists())

    def test_removes_stale_page_images_before_rendering(self):
        from pypdf import PdfWriter

        render_pdf = load_render_pdf()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.pdf"
            output = root / "rendered"
            output.mkdir()
            stale = output / "page-999.png"
            stale.write_bytes(b"obsolete render")

            writer = PdfWriter()
            writer.add_blank_page(width=612, height=792)
            with source.open("wb") as handle:
                writer.write(handle)

            render_pdf(source, output)

            self.assertFalse(stale.exists())

    def test_blank_standalone_figure_is_rejected(self):
        from pypdf import PdfWriter
        module = importlib.import_module("paper.scripts.render_pdf")
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "blank.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=300, height=200)
            with source.open("wb") as handle:
                writer.write(handle)

            with self.assertRaisesRegex(ValueError, "no visible content"):
                module.validate_standalone_figure(source)

    def test_nonblank_single_page_figure_is_accepted(self):
        import pymupdf
        module = importlib.import_module("paper.scripts.render_pdf")
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "figure.pdf"
            document = pymupdf.open()
            page = document.new_page(width=300, height=200)
            page.draw_rect(pymupdf.Rect(40, 40, 260, 160), color=(0, 0, 0))
            page.insert_text((70, 105), "Standalone figure")
            document.save(source)
            document.close()

            module.validate_standalone_figure(source)

    def test_narrow_figure_can_use_figure_specific_width_threshold(self):
        import pymupdf
        module = importlib.import_module("paper.scripts.render_pdf")
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "narrow.pdf"
            output = Path(tmp) / "rendered"
            document = pymupdf.open()
            page = document.new_page(width=150, height=100)
            page.draw_rect(pymupdf.Rect(20, 20, 130, 80), color=(0, 0, 0))
            document.save(source)
            document.close()

            pages = module.render_pdf(source, output, dpi=240, min_width=300)

            self.assertEqual(len(pages), 1)


class BuildInspectionTests(unittest.TestCase):
    def _write_pdf(self, path: Path, page_text: list[str]) -> None:
        import pymupdf

        document = pymupdf.open()
        for text in page_text:
            page = document.new_page(width=612, height=792)
            if text:
                page.insert_textbox(
                    pymupdf.Rect(72, 72, 540, 720),
                    text,
                    fontsize=11,
                )
        document.save(path)
        document.close()

    def test_large_overfull_box_is_reported(self):
        inspect_build = load_inspect_build()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "survey.log"
            pdf = root / "survey.pdf"
            log.write_text(
                r"Overfull \hbox (12.0pt too wide) in paragraph at lines 1--2",
                encoding="utf-8",
            )
            self._write_pdf(pdf, ["A complete final page."])

            errors = inspect_build(log, pdf)

            self.assertTrue(any("12.0pt" in error for error in errors))

    def test_small_overfull_box_is_reported(self):
        inspect_build = load_inspect_build()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "survey.log"
            pdf = root / "survey.pdf"
            log.write_text(
                r"Overfull \hbox (0.8pt too wide) in paragraph at lines 1--2",
                encoding="utf-8",
            )
            self._write_pdf(pdf, ["A complete final page."])

            errors = inspect_build(log, pdf)

            self.assertTrue(any("0.8pt" in error for error in errors))

    def test_unresolved_citations_and_references_are_reported(self):
        inspect_build = load_inspect_build()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "survey.log"
            pdf = root / "survey.pdf"
            log.write_text(
                "LaTeX Warning: Citation `Missing' on page 1 undefined.\n"
                "LaTeX Warning: Reference `fig:missing' on page 1 undefined.\n",
                encoding="utf-8",
            )
            self._write_pdf(pdf, ["A complete final page."])

            errors = inspect_build(log, pdf)

            self.assertTrue(any("undefined citation" in error for error in errors))
            self.assertTrue(any("undefined reference" in error for error in errors))

    def test_empty_middle_page_is_reported(self):
        inspect_build = load_inspect_build()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "survey.log"
            pdf = root / "survey.pdf"
            log.write_text("clean log", encoding="utf-8")
            full_page = "Substantive manuscript text. " * 80
            self._write_pdf(pdf, [full_page, "", full_page])

            errors = inspect_build(log, pdf)

            self.assertIn("nearly empty interior page 2", errors)

    def test_sparse_final_page_is_not_rejected_for_low_text(self):
        inspect_build = load_inspect_build()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "survey.log"
            pdf = root / "survey.pdf"
            log.write_text("clean log", encoding="utf-8")
            self._write_pdf(pdf, ["Short final page."])

            self.assertEqual(inspect_build(log, pdf), [])


if __name__ == "__main__":
    unittest.main()
