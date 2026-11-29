# Blackbook Rewrite: Design Specification

**Date:** 2026-11-29
**Branch:** `feature/viraj`
**Location:** `paper/blackbook/` (rebuilt in place; the previous version remains in git history)
**Reference for format:** `reference black book.pdf` (SR-KV, VJTI, A.Y. 2026-27)

## 1. Goal

Produce the final B.Tech project report (blackbook) for submission. It must match the reference blackbook's structure and formatting, document the whole project (problem, literature, design, methodology, repository and code, testing, results), and attach the two papers. Target length: 60-65 pages of chapter content (chapter estimates below sum to 65), about 115-120 pages in total: front matter about 14, references about 4, Appendices A-C about 10, Appendix D about 31.

## 2. Fixed decisions

| Item | Decision |
|---|---|
| Title | Arbitrage-Free Implied Volatility Surface Generation with Latent Flow Matching |
| Footer short title | Arbitrage-Free IVS Generation with Latent Flow Matching |
| Model name | Exact LFM (unchanged, so it matches the research paper) |
| Team (cover order) | Viraj Vora (231070078), Kavya Rambhia (231070049), Swayam Shah (231070062), Mihir Katakdhond (231070025) |
| Guide | Dr. Sandip Shingade |
| Head of Department | Dr. V. B. Nikam |
| Academic year | 2026-2027 |
| Attached papers | The survey (Springer sn-jnl, recompiled two-column) and the research paper (`paper/research_paper`, guide name corrected to Sandip) |
| Removed | Old 3.5.2 Deployment diagram; old 5.6 Kaggle workflow; old 5.8 dashboard snapshots; every mention of Kaggle or cloud execution; all figures of the old survey; all dashboard screenshots |
| Kept but rewritten | Old 5.7 Testing, as its own chapter, with no Kaggle content |

## 3. Format (copied from the reference)

- `report` class, 12 pt, A4, one-sided, Computer Modern (lmodern), margins about 25 mm, line spread 1.1.
- Chapter openings: "Chapter N" then the title, both large bold, left aligned; plain page style with a centred page number.
- Body pages: header "CHAPTER N. TITLE" at top left (no rule); footer with the italic short title at left and the page number at right.
- Front matter: roman page numbers centred in the footer; headings in bold capitals, centred.
- Cover: "Final Year Project Report on", title, "Submitted in partial fulfillment of the requirement for the Degree of Bachelor of Technology in Computer Engineering", "by", names with roll numbers, "Under the Guidance of", guide, VJTI emblem, department and institute block, A.Y.
- Statement of Candidate, Approval Sheet, Certificate and Acknowledgement each end with a fully ruled table (Name of Candidate, Roll No., Signature). Approval and Certificate have signature lines for the supervisor and examiners; the Certificate also has the HOD and "College Seal/Stamp".
- Contents with dotted leaders (depth: subsection), List of Figures, List of Tables, List of Abbreviations (two-column list, no rules).
- Tables: booktabs, no vertical rules, fixed column widths with ragged-right text, caption above as "Table 5.1:" in bold label. Figures: caption below as "Figure 6.2:".
- Code listings: line-numbered, light grey background, monospace, as in the reference's Appendix C.
- References: numbered IEEE style `[n]`, ordered by first citation.

## 4. Document structure

Front matter: Cover; Statement of Candidate; Approval Sheet; Certificate; Acknowledgement; Contents; List of Figures; List of Tables; List of Abbreviations.

| Ch. | Title | Content | Pages |
|---|---|---|---|
| 1 | Synopsis | Abstract; problem statement; objectives and research questions; contributions; publications arising; organisation | 4 |
| 2 | Introduction and Background | Options and implied volatility; the surface and its stylised facts; static arbitrage and why validity is binary; data scarcity and the case for generation; NIFTY and SPY markets; motivation; scope | 5 |
| 3 | Literature Survey | Overview and taxonomy (survey figures); classical no-arbitrage theory; parametric surfaces (SVI, SSVI, eSSVI); structural models and Fourier pricing; deep generative models; the base paper (Ning et al. 2023) in depth; each later method in Introduction / Proposed solution / Results / Gap form; comparison table | 10 |
| 4 | Literature Gaps | Each gap as Observation / Need; table mapping each gap to the project's response | 3 |
| 5 | Proposed Solution | Objective; overview of Exact LFM; design-decision table with alternatives; experimental framework; hypotheses | 3 |
| 6 | System Analysis and Design | Stakeholders; functional and non-functional requirements; datasets; system architecture; data flow; use-case, sequence, activity and component diagrams; module design; timeline (Gantt) | 7 |
| 7 | Methodology | Notation; static-arbitrage battery; global eSSVI; price-mixture proposition; Exact VAE; latent flow matching; VIX conditioning; structural models (CTMC, MRS-J, Levy additive); COS pricing and panel calibration; base-paper generators; metrics; downstream risk tests; hyperparameter table | 8 |
| 8 | System Implementation | Overview; repository organisation table; package `niftyvol` module by module; scripts and pipelines; command-line interface; key algorithms (pseudocode and short listings); reproducibility measures | 7 |
| 9 | Testing and Validation | Strategy; unit and integration suites (table); oracle tests against independent pricers; adversarial tests; data audit; result-provenance checks | 4 |
| 10 | Technology Stack | Software; libraries; hardware (local RTX 3050 and two NVIDIA T4 GPUs, with no reference to cloud services); tools | 2 |
| 11 | Result Analysis | Data overview; calibration accuracy; base-paper protocol (NIFTY, SPY); generation benchmarks; ablations; arbitrage testing; downstream risk (with the corrected claims); statistical significance; discussion | 9 |
| 12 | Conclusion and Future Scope | Conclusion; limitations; future scope | 3 |

Back matter: References; Appendix A Dataset and grid specification; Appendix B Configuration and reproduction commands; Appendix C Source code of core modules (`essvi.py`, `mixture.py`, `arbitrage.py`, core of `exact_lfm.py`); Appendix D Publications (a details page for each paper, then the full PDFs).

## 5. Figures

### 5.1 New diagrams (TikZ, built as standalone PDFs in `paper/blackbook/figures_src/`)

1. System architecture (layers: data, calibration, generation, evaluation, outputs)
2. NIFTY data pipeline (bhavcopy to audited grid)
3. Exact LFM architecture (encoder, latent, eSSVI mixture decoder, pricing, IV inversion; flow in latent space)
4. Training and sampling workflow (stage 1 VAE, stage 2 flow, sampling)
5. Use-case diagram
6. Sequence diagram (generate and validate a surface)
7. Activity diagram (evaluation battery)
8. Component diagram (`niftyvol` modules and their dependencies)
9. Base-paper protocol pipeline
10. Risk backtest pipeline
11. Project timeline (Gantt)

Style rules: greys plus one navy accent; sans-serif labels; orthogonal arrows; uniform box heights within a row; no arrow passes through a box or a label; labels sit beside lines, never on them; no hyphenation inside boxes. Every diagram is rendered and inspected before use.

### 5.2 Reused figures

- The eight figures of the new survey (`paper/survey/figures/Fig1-8.pdf`), cited to their sources, in Chapters 2 and 3.
- Data and result plots from `paper/research_paper/figs/` and `figures/report/` where they show measured results.

### 5.3 Removed figures

Old survey PNGs, dashboard screenshots, the deployment diagram.

## 6. Content sources and accuracy

- Sources: the current blackbook chapters, `README.md`, `paper/research_paper`, the new survey, the code itself, result JSON files.
- Numbers are taken from the research paper, the README and the current blackbook; no per-number cross-check against result files is required.
- Claims the project itself has found to be wrong (for example, the history-conditioned model passing all four risk books) are not presented as results.
- The book does not use the words "artifact" or "provenance", and does not discuss audits, remediation or result bookkeeping.
- Prose is newly written: no em dashes, no filler phrases.

## 7. Attached papers

- Survey: compile a two-column copy of `paper/survey/main.tex` (`twocolumn` option; wide floats become `figure*`/`table*`) to `paper/blackbook/attachments/survey_2col.pdf`. The single-column submission source is not changed.
- Research paper: correct the guide's name to Dr. Sandip Shingade in `paper/research_paper/main.tex`, rebuild, and attach.

## 8. Build and acceptance

- Build with Tectonic: `tectonic -X compile main.tex` in `paper/blackbook`.
- Acceptance: no LaTeX errors and no undefined references; total length 110-120 pages; no occurrence of "Kaggle" in the blackbook source; every figure page rendered and inspected; all tables fit the text width.
