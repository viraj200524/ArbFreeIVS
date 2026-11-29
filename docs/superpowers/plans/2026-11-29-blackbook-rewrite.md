# Blackbook Rewrite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild `paper/blackbook` as the final VJTI project report in the reference blackbook's format, about 115-120 pages, with new diagrams and both papers attached.

**Architecture:** A LaTeX `report` document assembled from one preamble, one file per front-matter page, one file per chapter and one per appendix. Diagrams are standalone TikZ files compiled to PDF and included as graphics. The survey is recompiled two-column and attached with the research paper through `pdfpages`. Build with Tectonic.

**Tech Stack:** LaTeX (report class, lmodern, fancyhdr, titlesec, tocloft, booktabs, tabularx, caption, listings, algorithmicx, pdfpages, pgfgantt), TikZ, Tectonic 0.17, Python with PyMuPDF for page rendering and checks.

**Spec:** `docs/superpowers/specs/2026-11-29-blackbook-rewrite-design.md`

---

## Conventions for every task

- Build command (from `paper/blackbook`): `"$TECTONIC" -X compile main.tex --keep-logs`
- `$TECTONIC` is the binary extracted in Task 1.
- "Check" in a task means: build, grep the log for `^!` and `undefined`, render the named pages with `tools/render_pages.py`, and look at each rendered page.
- Writing rules for all prose: no em dashes (`---` or Unicode), no filler words (crucial, delve, leverage, robust, seamless, notably, furthermore, moreover, comprehensive), no mention of Kaggle, cloud execution, artifacts, provenance, audits or remediation. British spelling as in the existing documents.
- Numbers come from `paper/research_paper/*.tex`, `README.md` and the old chapters (readable with `git show HEAD~3:paper/blackbook/chapters/<file>`).
- Commit at the end of every task.

## File structure

```
paper/blackbook/
  main.tex                    assembly only
  preamble.tex                packages, page style, headings, captions, listings, theorem styles
  macros.tex                  \projtitle, \shorttitle, team, guide, HOD, year, numeric macros
  frontmatter/
    cover.tex statement.tex approval.tex certificate.tex acknowledgement.tex abbreviations.tex
    candidates.tex            shared signature table
  chapters/
    ch01_synopsis.tex ch02_introduction.tex ch03_literature.tex ch04_gaps.tex
    ch05_proposed.tex ch06_design.tex ch07_methodology.tex ch08_implementation.tex
    ch09_testing.tex ch10_techstack.tex ch11_results.tex ch12_conclusion.tex
  appendix/
    appA_data.tex appB_config.tex appC_code.tex appD_publications.tex
  refs.tex                    thebibliography, IEEE style
  figures_src/                figstyle.tex + one .tex per diagram (standalone)
  figures/                    compiled diagram PDFs, survey figures, result plots
  attachments/                survey_2col.pdf, research_paper.pdf
  tools/render_pages.py       renders chosen pages to PNG for inspection
  tools/check_book.py         page count, Kaggle/em-dash/forbidden-word scan
```

Files removed from the old blackbook: `frontmatter/{title,orientation,arrangement,synopsis,abstract}.tex`, `chapters/ch[1-7]_*.tex`, `bp_*.tex`, `appendix/appendix_[ab].tex`, `figs/` (dashboard screenshots).

---

### Task 1: Tooling

**Files:**
- Create: `paper/blackbook/tools/render_pages.py`, `paper/blackbook/tools/check_book.py`

- [ ] **Step 1: Extract Tectonic from the `feature/paper` branch into the scratch area**

```bash
mkdir -p "$TEMP/blackbook_tools"
git show feature/paper:paper/tools/tectonic/tectonic.exe > "$TEMP/blackbook_tools/tectonic.exe"
"$TEMP/blackbook_tools/tectonic.exe" --version
```
Expected: `Tectonic 0.17.0`

- [ ] **Step 2: Write `tools/render_pages.py`**

```python
"""Render selected PDF pages to PNG for visual inspection.

Usage: python tools/render_pages.py main.pdf OUTDIR 1 2 5-9
"""
import sys
from pathlib import Path

import pymupdf


def parse(spec, n):
    pages = []
    for part in spec:
        if "-" in part:
            a, b = part.split("-")
            pages.extend(range(int(a), int(b) + 1))
        else:
            pages.append(int(part))
    return [p for p in pages if 1 <= p <= n]


def main():
    pdf, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf)
    for p in parse(sys.argv[3:], doc.page_count):
        doc[p - 1].get_pixmap(dpi=70).save(out / f"p{p:03d}.png")
    print(doc.page_count, "pages")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Write `tools/check_book.py`**

```python
"""Static checks on the blackbook sources and PDF.

Usage: python tools/check_book.py
Fails (exit 1) on forbidden words, em dashes or a page count outside 105-125.
"""
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ["kaggle", "artifact", "artefact", "provenance", "remediation", "audit",
             "delve", "crucial", "leverage", "seamless", "furthermore", "moreover",
             "notably", "comprehensive"]


def main():
    bad = []
    for tex in ROOT.rglob("*.tex"):
        if "attachments" in tex.parts:
            continue
        text = tex.read_text(encoding="utf-8")
        low = text.lower()
        for w in FORBIDDEN:
            for m in re.finditer(r"\b" + w, low):
                line = low.count("\n", 0, m.start()) + 1
                bad.append(f"{tex.relative_to(ROOT)}:{line}: '{w}'")
        for m in re.finditer("---|—", text):
            line = text.count("\n", 0, m.start()) + 1
            bad.append(f"{tex.relative_to(ROOT)}:{line}: em dash")
    pdf = ROOT / "main.pdf"
    if pdf.exists():
        n = pymupdf.open(pdf).page_count
        print("pages:", n)
        if not 105 <= n <= 125:
            bad.append(f"page count {n} outside 105-125")
    for b in bad:
        print(b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Commit**

```bash
git add paper/blackbook/tools && git commit -m "blackbook: page render and check tools"
```

---

### Task 2: Preamble, macros and assembly skeleton

**Files:**
- Create: `paper/blackbook/preamble.tex`, `paper/blackbook/macros.tex`, `paper/blackbook/main.tex` (replace)
- Delete: old front matter, chapters, `bp_*.tex`, appendices, `figs/`

- [ ] **Step 1: Remove the old sources**

```bash
cd paper/blackbook
git rm -q -r chapters appendix figs bp_calib_section.tex bp_macros.tex bp_novelty_section.tex bp_numbers.tex bp_results_section.tex frontmatter
```

- [ ] **Step 2: Write `macros.tex`**

```latex
\newcommand{\projtitle}{Arbitrage-Free Implied Volatility Surface Generation with Latent Flow Matching}
\newcommand{\shorttitle}{Arbitrage-Free IVS Generation with Latent Flow Matching}
\newcommand{\guide}{Dr.\ Sandip Shingade}
\newcommand{\hod}{Dr.\ V.\ B.\ Nikam}
\newcommand{\acyear}{2026--2027}
\newcommand{\subdate}{\today}
```

- [ ] **Step 3: Write `preamble.tex`**

```latex
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[a4paper,top=25mm,bottom=28mm,left=28mm,right=25mm,headheight=15pt,footskip=12mm]{geometry}
\linespread{1.1}
\usepackage{amsmath,amssymb,amsthm,bm}
\usepackage{graphicx}
\graphicspath{{figures/}}
\usepackage{booktabs,tabularx,array,multirow,longtable}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{tocloft}
\usepackage[font=small,labelfont=bf,labelsep=colon,skip=6pt]{caption}
\usepackage{float}
\usepackage{pdfpages}
\usepackage{listings}
\usepackage{algorithm}
\usepackage[noend]{algpseudocode}
\usepackage{microtype}
\usepackage[hidelinks]{hyperref}

% running header and footer as in the reference
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\chaptermark}[1]{\markboth{\MakeUppercase{\chaptername\ \thechapter.\ #1}}{}}
\fancyhead[L]{\small\leftmark}
\fancyfoot[L]{\small\itshape\shorttitle}
\fancyfoot[R]{\small\thepage}
\renewcommand{\headrulewidth}{0pt}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\small\thepage}\renewcommand{\headrulewidth}{0pt}}
\fancypagestyle{front}{\fancyhf{}\fancyfoot[C]{\small\thepage}\renewcommand{\headrulewidth}{0pt}}

% chapter headings: "Chapter N" then title, both large bold
\titleformat{\chapter}[display]{\bfseries\Huge}{\chaptertitlename\ \thechapter}{18pt}{\Huge}
\titlespacing*{\chapter}{0pt}{40pt}{30pt}
\titleformat{\section}{\bfseries\Large}{\thesection}{1em}{}
\titleformat{\subsection}{\bfseries\large}{\thesubsection}{1em}{}
\titleformat{\subsubsection}{\bfseries\normalsize}{\thesubsubsection}{1em}{}
\setcounter{secnumdepth}{3}
\setcounter{tocdepth}{2}
\renewcommand{\cftchapleader}{\cftdotfill{\cftdotsep}}

% centred front-matter heading
\newcommand{\fronthead}[1]{\begin{center}{\bfseries\Large #1}\end{center}\vspace{12pt}}

% tables
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\renewcommand{\arraystretch}{1.18}
\captionsetup[table]{position=above}
\captionsetup[figure]{position=below}

% theorem styles
\theoremstyle{plain}
\newtheorem{proposition}{Proposition}[chapter]
\newtheorem{lemma}[proposition]{Lemma}
\theoremstyle{definition}
\newtheorem{definition}[proposition]{Definition}
\theoremstyle{remark}
\newtheorem{remark}[proposition]{Remark}

% code listings as in the reference's Appendix C
\definecolor{codebg}{gray}{0.96}
\lstset{basicstyle=\ttfamily\scriptsize, backgroundcolor=\color{codebg}, frame=single,
  rulecolor=\color{gray!50}, breaklines=true, columns=fullflexible, keepspaces=true,
  showstringspaces=false, keywordstyle=\bfseries\color{blue!50!black},
  commentstyle=\itshape\color{green!35!black}, stringstyle=\color{red!45!black},
  numbers=left, numberstyle=\tiny\color{gray}, xleftmargin=2em, language=Python}

\setlist[itemize]{itemsep=2pt,topsep=4pt}
\setlist[enumerate]{itemsep=2pt,topsep=4pt}
\renewcommand{\topfraction}{0.9}
\renewcommand{\textfraction}{0.08}
\renewcommand{\floatpagefraction}{0.75}
\setlength{\parskip}{4pt}
\setlength{\parindent}{0pt}
```

- [ ] **Step 4: Write `main.tex`** with `\input` lines for every file in the file-structure list, `\pagenumbering{roman}` with `\pagestyle{front}` before the contents, `\pagenumbering{arabic}` and `\pagestyle{fancy}` before Chapter 1, `\addcontentsline` for References, `\appendix` before Appendix A. Create each chapter and appendix file containing only its `\chapter{...}` line and a `\label`.

- [ ] **Step 5: Build and check** that the skeleton compiles and page 1 of Chapter 1 shows "Chapter 1 / Synopsis" with a centred page number.

- [ ] **Step 6: Commit** `blackbook: new preamble and skeleton in the reference format`

---

### Task 3: Front matter

**Files:** `frontmatter/cover.tex`, `candidates.tex`, `statement.tex`, `approval.tex`, `certificate.tex`, `acknowledgement.tex`, `abbreviations.tex`

- [ ] **Step 1:** `candidates.tex`: centred `tabular{|L{5cm}|L{3cm}|L{3.8cm}|}` with `\hline` rules, header row "Name of Candidate / Roll No. / Signature", rows: Viraj Vora 231070078; Kavya Rambhia 231070049; Swayam Shah 231070062; Mihir Katakdhond 231070025; each row 0.9 cm high.
- [ ] **Step 2:** `cover.tex`: `titlepage`, centred: "Final Year Project Report" / "on" (bold), title in `\LARGE\bfseries` over three lines, "Submitted / in partial fulfillment of / the requirement of the degree for the Degree of / Bachelor of Technology in Computer Engineering" (bold), "by" (bold italic), the four names with roll numbers in parentheses, "Under the Guidance of", `\Large\bfseries\guide`, VJTI emblem (Step 3), then "DEPARTMENT OF COMPUTER ENGINEERING AND INFORMATION TECHNOLOGY", `\large\bfseries VEERMATA JIJABAI TECHNOLOGICAL INSTITUTE`, "(An Autonomous Institute Affiliated to Mumbai University)", "(Central Technological Institute, Maharashtra State)", "Matunga, MUMBAI - 400019", "A.Y. 2026--2027".
- [ ] **Step 3:** Emblem: crop the logo from page 1 of `reference black book.pdf` with PyMuPDF (`page.get_pixmap(clip=rect, dpi=300)` around the centred image, found with `page.get_images()` and `page.get_image_bbox`) and save as `figures/vjti_logo.png`.
- [ ] **Step 4:** `statement.tex`, `approval.tex`, `certificate.tex`, `acknowledgement.tex`: wording modelled on the reference (pages i-iv), with the new title in bold quotes, guide \guide, HOD \hod for the acknowledgement and certificate, signature lines for B.Tech. Supervisor and three Examiners, "College Seal/Stamp" on the certificate, Date and Place lines, and `\input{frontmatter/candidates}`. The acknowledgement thanks the guide, the HOD, the department staff, peers and families.
- [ ] **Step 5:** `abbreviations.tex`: `\chapter*{List of Abbreviations}` with a two-column `tabular{@{}L{3cm}L{11cm}@{}}` and no rules. Entries: AI, ASD, ATM, CDF, CFM, CGMY, CI, COS, CRPS, CTMC, CVAE, DDPM, DE-JD, DM, ES, eSSVI, FM, FZ0, GAN, GM-JD, GPU, GRU, IV, IVS, KDE, LFM, LoRA, MCS, MMD, MRS-J, NIFTY, NSE, ODE, OTM, PCA, RMSE, SDE, SPY, SSVI, SVI, SWD, VAE, VaR, VIX, W1.
- [ ] **Step 6:** Build, render pages 1-6 and the abbreviations page, compare against reference pages 1-5 and 14. Commit `blackbook: front matter`.

---

### Task 4: Figure style and the 11 new diagrams

**Files:** `figures_src/figstyle.tex`, `figures_src/d01_architecture.tex` ... `d11_timeline.tex`, compiled PDFs copied to `figures/`

- [ ] **Step 1: Write `figures_src/figstyle.tex`**

```latex
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc,fit,backgrounds,shapes.geometric,shapes.multipart}
\usepackage[scaled=0.92]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\hyphenpenalty=10000 \exhyphenpenalty=10000
\definecolor{ink}{HTML}{1F2933}
\definecolor{line}{HTML}{52606D}
\definecolor{soft}{HTML}{F5F7FA}
\definecolor{rule}{HTML}{CBD2D9}
\definecolor{accent}{HTML}{1F4E79}
\definecolor{accentsoft}{HTML}{E6EEF6}
\tikzset{
  every node/.style={font=\small, text=ink},
  blk/.style={draw=line, line width=0.6pt, fill=white, rounded corners=1.5pt, align=center,
              minimum height=10mm, inner sep=4pt, text width=#1},
  blk/.default=30mm,
  key/.style={blk=#1, draw=accent, fill=accentsoft, line width=0.8pt},
  key/.default=30mm,
  grp/.style={draw=rule, line width=0.6pt, rounded corners=2pt, inner sep=6pt},
  grplabel/.style={font=\footnotesize\bfseries, text=line, anchor=south west},
  to/.style={-{Stealth[length=2.2mm,width=1.6mm]}, line width=0.6pt, draw=line},
  note/.style={font=\footnotesize, text=line, align=center},
}
```

- [ ] **Step 2: Write the diagrams.** Each file is `\documentclass[tikz,border=4pt]{standalone}` + `\input{figstyle}`. Content (nodes, then edges; arrows use `|-`/`-|` routing, labels placed `above`/`right` with `sloped=false` and offset so they never sit on a line):
  1. `d01_architecture`: five stacked layers in `grp` boxes, left labels: Data (NSE bhavcopies, index closes, India VIX; SPY option chains, CBOE VIX), Preparation (parity forwards, IV inversion, SVI slices, grid, input checks), Calibration (eSSVI and eSSVI mixtures, CTMC, MRS-J, DE-JD, GM-JD, CGMY via COS), Generation (Exact VAE, latent flow matching, VIX-conditioned flow, base-paper VAEs and CVAEs, grid baselines), Evaluation (arbitrage battery, W1/SWD/MMD, base-paper protocol, risk backtests); arrows between layers on the centre line.
  2. `d02_data_pipeline`: left-to-right row of six `blk` (Bhavcopy and closes → Quote filters → Put-call parity forward → OTM prices to IV → SVI fit per expiry → 6x9 grid), second row right-to-left (Static checks → Audited panel → Calibration input); counts as `note` under boxes (689,329 OTM quotes; 14,823 slices; 1,909 dates; 1,752 complete grids).
  3. `d03_exact_lfm`: encoder chain (IV grid → standardise → MLP 256-128-64 → mu, log var → z), decoder chain (z → MLP → unconstrained parameters → global eSSVI x3 → Black prices → softmax weights shared → mixed prices → IV inversion → surface), flow block below z (Gaussian noise → velocity network → ODE (Heun, 128 steps) → z), key boxes for the eSSVI mixture.
  4. `d04_training`: two `grp` stages (Stage 1: train Exact VAE on calibrated grids, 1,200 epochs, beta warm-up; Stage 2: encode posterior means, train latent flow 40,000 steps) and a sampling lane (noise → flow → decoder → validity battery → samples).
  5. `d05_usecase`: actor Researcher on the left and Risk analyst on the right, system boundary rectangle, ellipses: Prepare surface data, Calibrate decoder families, Train generator, Generate surfaces, Check static arbitrage, Compare with base paper, Run risk backtest, Export tables and figures; straight connectors only.
  6. `d06_sequence`: lifelines User, CLI, Generator, Decoder, Battery, Store; messages 1-8 (sample request; load checkpoint; sample latent; decode to prices; invert IV; check constraints; save samples; report metrics), arrows horizontal, message labels above arrows.
  7. `d07_activity`: start, load surface, compute normalised call prices, check bounds, check call spreads, check butterflies, check calendars, decision "all pass?" with Yes to "mark valid" and No to "record violation type", merge, end.
  8. `d08_components`: UML component boxes for `surface`, `black`, `essvi`, `mixture`, `models`, `calibrate`, `generative`, `exact_lfm`, `basepaper`, `arbitrage`, `metrics`, `risk`, `risk_pipeline`, `protocol`, `cli`; dependency arrows following the actual imports (Task 4 Step 3).
  9. `d09_bp_protocol`: train/test split → calibrate each family → train generator grid (beta x latent) → generate 5 sets → W1 to held-out test → bootstrap CIs → tables.
  10. `d10_risk`: origin date t → 21-day window and today's state → conditional flow → 1,000 scenarios of return and latent increment → decode next surface → reprice four books → VaR and ES → Kupiec, Christoffersen, FZ0.
  11. `d11_timeline`: `pgfgantt` chart, months Jul 2026 to Apr 2027: literature and survey; data pipeline; structural models and COS; exact decoder; Exact LFM; baselines; base-paper comparison; risk study; papers; report.

- [ ] **Step 3:** For `d08`, read the imports: `grep -h "^from \.\|^from niftyvol\|^import niftyvol" niftyvol/*.py` per module and draw exactly those edges.
- [ ] **Step 4:** Compile each diagram, render each to PNG, inspect for crossings and text-line overlap, fix and recompile until clean. Copy PDFs to `figures/`.
- [ ] **Step 5:** Copy `paper/survey/figures/Fig1-8.pdf` to `figures/survey_fig1.pdf` ... `survey_fig8.pdf`, and the result plots used in Chapter 11 from `paper/research_paper/figs/` and `figures/report/`.
- [ ] **Step 6:** Commit `blackbook: diagrams and figures`.

---

### Tasks 5-16: Chapters (one task per chapter)

Each chapter task: write the file to its page target, build, render its pages, read them, fix layout (tables in width, figures placed near reference, no widows of a lone heading), run `tools/check_book.py`, commit `blackbook: chapter N`.

| Task | File | Pages | Content and sources |
|---|---|---|---|
| 5 | `ch01_synopsis.tex` | 4 | 1.1 Abstract (problem, method, data, headline results: decoder RMSE 0.45/0.38 vs base-paper 0.57-0.79/0.72-2.62; SWD 0.178 NIFTY, 0.159 SPY; VIX-conditioned W1 37.67 vs 65.49 SPY, 7.75 vs 8.00 NIFTY); 1.2 Problem statement with four numbered difficulties; 1.3 Objectives and research questions RQ1-RQ4; 1.4 Contributions; 1.5 Publications arising (survey, research paper); 1.6 Organisation of the report |
| 6 | `ch02_introduction.tex` | 5 | Options and Black-Scholes; implied volatility; the surface and stylised facts (survey Fig 1, Fig 2); static arbitrage and Breeden-Litzenberger; why surfaces are scarce; NIFTY and SPY; motivation; scope |
| 7 | `ch03_literature.tex` | 10 | Overview and taxonomy (survey Fig 3, 4, 5); classical theory (Merton, Breeden-Litzenberger, Carr-Madan, Roper, Lee, Durrleman); SVI, SSVI, eSSVI (Gatheral-Jacquier, Hendriks-Martini, Mingone); structural models and COS (Heston, Bates, CGMY, Fang-Oosterlee); deep generative models (VAE, GAN, DDPM, flow matching); the base paper in depth with survey Fig 6; later methods each as Introduction / Proposed solution / Results / Gap: Ackerer et al., Bergeron et al., Zhang-Li-Zhang, Cohen-Reisinger-Wang, VolGAN, Jin-Agarwal, Brooks et al., Han et al., Wiese et al. DLV; summary table |
| 8 | `ch04_gaps.tex` | 3 | Gaps as Observation / Need: restricted expressiveness of structural families; incomplete cross-maturity control in grid generators; calendar gap of CTMC normalisation; heterogeneous arbitrage tests; no emerging-market evidence; little downstream risk testing; table gap to response |
| 9 | `ch05_proposed.tex` | 3 | Objective; Exact LFM overview (d03); design decisions table (decoder family, mixture in price space, latent size 6, flow matching vs diffusion, Heun sampling, VIX conditioning, battery tolerance); experimental framework (markets, splits, protocols); hypotheses H1-H4 |
| 10 | `ch06_design.tex` | 7 | Stakeholders; functional and non-functional requirements tables; datasets (NIFTY, SPY tables, d02, data overview plot); architecture (d01); data flow; use-case (d05); sequence (d06); activity (d07); component (d08); module design table; timeline (d11). No deployment diagram |
| 11 | `ch07_methodology.tex` | 8 | Notation; battery (bounds, spreads, butterflies, calendars, tolerance 1e-7); global eSSVI with Mingone constraints; price mixture proposition with proof; Exact VAE objective and settings; flow matching loss and sampling; VIX conditioning; CTMC and its calendar gap; MRS-J exponent; Levy additive families; COS pricer and panel calibration; base-paper generators; metrics (W1, SWD, MMD, shape W1, noise floors); risk tests (Kupiec, Christoffersen, FZ0); hyperparameter table |
| 12 | `ch08_implementation.tex` | 7 | Overview; repository organisation table (every top-level folder and every `niftyvol` module, `scripts/`, `baselines/`, `tests/`, `notebooks/`, `paper/`); package walkthrough module by module (from the module docstrings); command-line tools (`arbfreeivs` CLI entry points from `pyproject.toml`); key algorithms as `algorithm` blocks (calibration, Exact LFM training, sampling, battery, base-paper evaluation); short listings (mixture decoder, battery); reproducibility (seeds, config, saved checkpoints) |
| 13 | `ch09_testing.tex` | 4 | Strategy; suites table (from `tests/`, counts by `grep -c "def test_"`); oracle tests (CTMC 5.5e-11, Merton Poisson series, MRS-J Monte Carlo, Lewis integral 2e-5); adversarial tests (CTMC calendar counterexample, latent 10-sigma stress: 2 of 200 at 10 sigma); data checks (85.1% raw slices violate, complete-grid validity 93.4%) |
| 14 | `ch10_techstack.tex` | 2 | Language and libraries table (Python, PyTorch, NumPy, SciPy, pandas, Matplotlib, POT, Streamlit, pytest, LaTeX); hardware (local RTX 3050 6 GB; training on two NVIDIA T4 16 GB GPUs); tools (Git, VS Code, Jupyter) |
| 15 | `ch11_results.tex` | 9 | Data overview; calibration table and plot; base-paper protocol tables for NIFTY and SPY with CIs (README tables); SPY and NIFTY generation benchmark tables; ablation table; arbitrage testing; risk study: memoryless exact model and baselines (README historical memoryless rows and causal memoryless), history model stated as not supported; significance; discussion |
| 16 | `ch12_conclusion.tex` | 3 | Conclusion; limitations (American SPY options, retrospective panel calibration, static not dynamic arbitrage, single market split); future scope |

---

### Task 17: References

- [ ] Write `refs.tex` as `thebibliography` (IEEE style) containing every work cited in Tasks 5-16, numbered by first citation. Take entries from `paper/survey/references.bib` and `paper/research_paper/refs.tex`. Build twice; confirm no undefined citations. Commit.

### Task 18: Appendices A-C

- [ ] A: grid specification (NIFTY tenors and moneyness nodes, SPY cube), filters, sample surface table.
- [ ] B: configuration table of main runs and reproduction commands (local CLI only).
- [ ] C: listings of `niftyvol/essvi.py`, `niftyvol/mixture.py`, `niftyvol/arbitrage.py` and the model class of `niftyvol/exact_lfm.py` via `\lstinputlisting[firstline=..,lastline=..]` with paths relative to the repository; a table of the remaining modules. Keep to about 6 pages.
- [ ] Build, check, commit.

### Task 19: Attached papers and Appendix D

- [ ] **Research paper:** in `paper/research_paper/main.tex` replace "Sandeep" with "Sandip", rebuild with Tectonic, copy to `attachments/research_paper.pdf`.
- [ ] **Survey two-column:** create `paper/survey/main_2col.tex` by script from `main.tex`: class options `[pdflatex,sn-apa,twocolumn]`; `figure` with `width=\textwidth` and every `tabularx`/`tabular*` table becomes `figure*`/`table*`; build; inspect every page; copy to `attachments/survey_2col.pdf`.
- [ ] `appD_publications.tex`: D.1 and D.2 details pages in the reference's format (Title, Authors, Journal/Status, Type, Abstract), each followed by `\includepdf[pages=-,pagecommand={\thispagestyle{empty}}]{attachments/...}`.
- [ ] Build, check, commit.

### Task 20: Final pass

- [ ] Build twice; zero errors and zero undefined references.
- [ ] `python tools/check_book.py` passes (page count 105-125, no forbidden words or em dashes).
- [ ] Render every page; inspect each figure and table page; fix any overfull table, stray float or lone heading.
- [ ] Commit `blackbook: final build`.
