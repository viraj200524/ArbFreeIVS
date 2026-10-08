# ArbFreeIVS JOCS survey manuscript

The editable manuscript uses Elsevier's supplied `elsarticle` class in `preprint,12pt` mode, bracketed numeric citations through `elsarticle-num`, modular section sources, and independently compiled vector figures. The primary artifact is `output/pdf/ArbFreeIVS_Survey.pdf`; `output/pdf/ArbFreeIVS_Survey_5p_preview.pdf` is a derived layout check, not the submission manuscript.

## Reproducible Windows workflow

Run these commands from the workspace root.

Install the PDF-rendering requirements into the existing environment if needed:

```powershell
.\paper\.venv\Scripts\python.exe -m pip install -r .\paper\requirements-render.txt
```

Run all unit tests and the active-source validator:

```powershell
.\paper\.venv\Scripts\python.exe -m unittest discover -s paper\tests -v
.\paper\.venv\Scripts\python.exe .\paper\scripts\validate_manuscript.py .\paper
```

Build and render the six standalone figures:

```powershell
powershell -ExecutionPolicy Bypass -File .\paper\scripts\build_figures.ps1
```

Build, mechanically inspect, and render the primary PDF:

```powershell
powershell -ExecutionPolicy Bypass -File .\paper\scripts\build.ps1
.\paper\.venv\Scripts\python.exe .\paper\scripts\inspect_build.py .\paper\build\survey.log .\output\pdf\ArbFreeIVS_Survey.pdf
```

Review every standalone preview under `tmp/figures/<figure-id>/` and every manuscript page plus `contact-sheet.png` under `tmp/pdfs/arbfreeivs/`.

Create the flat Elsevier source directory and deterministic ZIP:

```powershell
.\paper\.venv\Scripts\python.exe .\paper\scripts\package_submission.py .\paper .\output\submission
```

Compile the optional two-column `5p` stress-test preview from that flat package:

```powershell
powershell -ExecutionPolicy Bypass -File .\paper\scripts\build_preview.ps1
.\paper\.venv\Scripts\python.exe .\paper\scripts\inspect_pagination.py .\output\pdf\ArbFreeIVS_Survey_5p_preview.pdf 13
```

## Submission contents

`output/submission/ArbFreeIVS_JOCS/` is flat and contains the active TeX modules, bibliography, Elsevier class/style, six vector figure PDFs, highlights, evidence registries, and the primary manuscript PDF. `output/submission/ArbFreeIVS_JOCS.zip` contains the same files with stable member ordering and timestamps.

Before uploading, complete every item in `AUTHOR_CHECKLIST.md`: author metadata, ORCIDs, corresponding-author details, CRediT roles, funding, conflicts, acknowledgements, the final data statement, figure-licence confirmation, and any disclosure required by Elsevier. Insert only author-approved declarations into the manuscript.
