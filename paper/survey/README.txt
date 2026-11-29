ArbFreeIVS Survey - Springer Nature (Computational Economics) manuscript
========================================================================

Title: Arbitrage-Free Generation of Implied Volatility Surfaces:
       A Critical Review and a Certified Local-Variance Framework

Upload the folder (or a ZIP of it) to Overleaf (New Project > Upload Project).
Main document: main.tex.  Compiler: pdfLaTeX.  Bibliography: BibTeX.
Template: Springer Nature sn-jnl (December 2024 package), option sn-apa
(author-year citations, as the journal requires).

FILES
  main.tex         complete manuscript in one file (Springer asks for no \input)
  references.bib   verified bibliography (DOI or arXiv id on every entry)
  sn-jnl.cls       Springer Nature class file
  sn-apacite.bst   APA-based reference style used by option sn-apa
  figures/         Fig1.pdf ... Fig8.pdf, vector, numbered by order of appearance
  figures_src/     TikZ/PGFPlots sources of the eight figures (+ figpre.tex)
  main.pdf         compiled manuscript
  code/            Python code for the proposed framework and the illustrative study
  results/         numerical outputs quoted in Section 7 and the theory checks

FIGURE SOURCES -> FIGURE NUMBERS
  Fig1  jocs_01_surface_arbitrage        Fig5  jocs_05_constraint_taxonomy
  Fig2  jocs_08_smile_deformations       Fig6  jocs_04_arbfree_vae_pipeline
  Fig3  jocs_02_method_evolution         Fig7  jocs_06_evaluation_pipeline
  Fig4  jocs_03_architecture_comparison  Fig8  jocs_07_future_roadmap
  Each source compiles on its own (standalone class); copy the PDF into
  figures/ under the number above. Every caption cites the works the
  figure is based on.

CODE (Python 3.12; numpy, scipy, pandas, torch, osqp)
  code/lattice.py       log local-variance chart, closed-form inverse and
                        log-determinant, arbitrage LP, capacity, spread gap
  code/test_theory.py   numerical checks of every proposition in Section 6
                        -> results/theory_checks.json
  code/prepare_spy.py   builds the daily SPY lattice panel from the public
                        Kaggle CC0 file spy_2020_2022.csv
                        (kylegraupe/spy-daily-eod-options-quotes-2020-2022)
                        usage: python prepare_spy.py <csv> ../results/spy_panel.npz
  code/experiment.py    illustrative study of Section 7
                        usage: python experiment.py ../results/spy_panel.npz ../results
  The panel file spy_panel.npz (about 7 MB) is not committed; rebuild it
  with prepare_spy.py.

BEFORE SUBMITTING
  1. Check author contribution roles in the Statements and Declarations.
  2. Run the PDF through the institute's similarity checker.
  3. Springer asks authors to disclose substantive use of large language
     models in the manuscript; decide whether a statement is needed.
  4. Re-check preprint references (2025-2026 arXiv items) for journal versions.

Length: 32 pages in the single-column Springer submission layout.
