from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import importlib
import unittest


REQUIRED_FIGURE_IDS = {
    "jocs_01_surface_arbitrage",
    "jocs_02_method_evolution",
    "jocs_04_arbfree_vae_pipeline",
    "jocs_05_constraint_taxonomy",
    "jocs_06_evaluation_pipeline",
    "jocs_08_smile_deformations",
}

REDUNDANT_FIGURE_IDS = {
    "jocs_03_architecture_comparison",
    "jocs_07_future_roadmap",
}


class SubmissionPackageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.workspace = Path(self.temporary.name)
        self.paper_root = self.workspace / "paper"
        (self.paper_root / "sections").mkdir(parents=True)
        (self.paper_root / "build" / "figures").mkdir(parents=True)
        (self.paper_root / "research").mkdir(parents=True)
        (self.workspace / "output" / "pdf").mkdir(parents=True)
        (self.paper_root / "survey.tex").write_text(
            "\\documentclass{elsarticle}\n"
            "\\input{preamble}\n"
            "\\input{sections/required}\n",
            encoding="utf-8",
        )
        (self.paper_root / "preamble.tex").write_text("% preamble\n", encoding="utf-8")
        (self.paper_root / "sections" / "required.tex").write_text(
            "\\includegraphics{build/figures/jocs_01_surface_arbitrage.pdf}\n",
            encoding="utf-8",
        )
        for name in ("references.bib", "elsarticle-num.bst", "elsarticle.cls", "highlights.txt"):
            (self.paper_root / name).write_text(name, encoding="utf-8")
        for name in ("evidence.csv", "literature_matrix.csv", "figure_lineage.csv"):
            (self.paper_root / "research" / name).write_text("header\n", encoding="utf-8")
        for figure_id in REQUIRED_FIGURE_IDS:
            (self.paper_root / "build" / "figures" / f"{figure_id}.pdf").write_bytes(b"%PDF-figure")
        for figure_id in REDUNDANT_FIGURE_IDS:
            (self.paper_root / "build" / "figures" / f"{figure_id}.pdf").write_bytes(b"%PDF-redundant")
        (self.workspace / "output" / "pdf" / "ArbFreeIVS_Survey.pdf").write_bytes(b"%PDF-manuscript")

    def tearDown(self):
        self.temporary.cleanup()

    def _module(self):
        return importlib.import_module("paper.scripts.package_submission")

    def test_package_is_flat(self):
        files = self._module().collect_submission_files(self.paper_root)
        self.assertTrue(all("/" not in name and "\\" not in name for name in files))

    def test_missing_active_input_fails(self):
        (self.paper_root / "sections" / "required.tex").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "required.tex"):
            self._module().collect_submission_files(self.paper_root)

    def test_filename_collision_fails(self):
        (self.paper_root / "appendix").mkdir()
        (self.paper_root / "appendix" / "required.tex").write_text("collision", encoding="utf-8")
        with (self.paper_root / "survey.tex").open("a", encoding="utf-8") as handle:
            handle.write("\\input{appendix/required}\n")

        with self.assertRaisesRegex(ValueError, "filename collision"):
            self._module().collect_submission_files(self.paper_root)

    def test_exact_figure_manifest_is_packaged(self):
        files = self._module().collect_submission_files(self.paper_root)
        self.assertEqual(
            {name for name in files if name.startswith("jocs_") and name.endswith(".pdf")},
            {f"{figure_id}.pdf" for figure_id in REQUIRED_FIGURE_IDS},
        )

    def test_redundant_diagrams_are_not_packaged(self):
        files = self._module().collect_submission_files(self.paper_root)
        self.assertTrue(
            REDUNDANT_FIGURE_IDS.isdisjoint(
                {Path(name).stem for name in files if name.endswith(".pdf")}
            )
        )

    def test_internal_research_registries_are_not_packaged(self):
        files = self._module().collect_submission_files(self.paper_root)
        self.assertTrue(
            {"evidence.csv", "literature_matrix.csv", "figure_lineage.csv"}.isdisjoint(files)
        )

    def test_preview_build_refreshes_submission_sources_before_copying(self):
        script = (
            Path(__file__).resolve().parents[1] / "scripts" / "build_preview.ps1"
        ).read_text(encoding="utf-8")

        package_call = script.find("package_submission.py")
        source_copy = script.find("Copy-Item -Destination $previewSource")
        self.assertGreaterEqual(package_call, 0)
        self.assertGreater(source_copy, package_call)

    def test_export_rewrites_inputs_and_figure_paths(self):
        output = self.workspace / "submission"
        archive = self._module().package_submission(self.paper_root, output)
        target = output / "ArbFreeIVS_JOCS"

        self.assertTrue(archive.is_file())
        self.assertIn(r"\input{required}", (target / "survey.tex").read_text(encoding="utf-8"))
        self.assertIn(
            r"\includegraphics{jocs_01_surface_arbitrage.pdf}",
            (target / "required.tex").read_text(encoding="utf-8"),
        )


if __name__ == "__main__":
    unittest.main()
