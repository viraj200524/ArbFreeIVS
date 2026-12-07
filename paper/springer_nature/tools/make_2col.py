"""Write a two-column copy of the research article (sn-article.tex -> sn-article_2col.tex) for the report appendix.

The single-column submission source is left unchanged. Page-wide floats are already starred in the source, and
narrow floats use \\columnwidth, so only the class options, the geometry and the front page are changed here.
Usage (from paper/springer_nature): python tools/make_2col.py
"""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

# front page: full-width abstract and tighter vertical spacing around the title block (as in the survey copy)
FRONT_PAGE = r"""\usepackage{etoolbox}
\makeatletter
\def\abstractfont{\reset@font\fontsize{9bp}{11bp}\selectfont\leftskip=0pt\rightskip=0pt\parfillskip=0pt plus 1fil}
\def\keywordfont{\reset@font\fontsize{8bp}{9.5bp}\selectfont\leftskip=0pt\rightskip=0pt plus0.5fill}
\patchcmd{\@maketitle}{\vskip21pt}{\vskip0pt}{}{}
\patchcmd{\@maketitle}{\removelastskip\vskip20pt\nointerlineskip}{\removelastskip\vskip2pt\nointerlineskip}{}{}
\patchcmd{\@maketitle}{\vskip20pt}{\vskip12pt}{}{}
\patchcmd{\@maketitle}{\removelastskip\vskip24pt}{\removelastskip\vskip12pt}{}{}
\patchcmd{\@maketitle}{\removelastskip\vskip24pt}{\removelastskip\vskip10pt}{}{}
\patchcmd{\@maketitle}{\removelastskip\vskip36pt}{\removelastskip\vskip18pt}{}{}
\makeatother
% float limits (they apply because the floats of this copy carry no "!" specifier, see main)
\setcounter{dbltopnumber}{3}
\renewcommand{\dbltopfraction}{0.85}
\renewcommand{\dblfloatpagefraction}{0.8}% full-width floats get a page of their own only if they nearly fill it
\setcounter{topnumber}{3}
\renewcommand{\topfraction}{0.85}
\renewcommand{\textfraction}{0.1}
\renewcommand{\floatpagefraction}{0.5}
% float pages: stack floats from the top instead of spreading them over the page
\makeatletter
\setlength{\@fptop}{0pt}\setlength{\@fpsep}{14pt plus 4pt}\setlength{\@fpbot}{0pt plus 1fil}
\setlength{\@dblfptop}{0pt}\setlength{\@dblfpsep}{14pt plus 4pt}\setlength{\@dblfpbot}{0pt plus 1fil}
\makeatother
"""


def main():
    src = (HERE / "sn-article.tex").read_text(encoding="utf-8")
    old = "\\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}"
    assert old in src
    src = src.replace(old, "\\documentclass[pdflatex,sn-mathphys-num,twocolumn]{sn-jnl}\n"
                           "\\geometry{a4paper,left=16mm,right=16mm,top=18mm,bottom=20mm,columnsep=7mm}\n"
                           + FRONT_PAGE, 1)
    src = src.replace("%% Single-column submission copy. A two-column copy is written by tools/make_2col.py.",
                      "%% GENERATED two-column copy for the report appendix; edit sn-article.tex and rerun tools/make_2col.py.")
    # balanced columns
    src = src.replace(r"\raggedbottom", r"\flushbottom", 1)
    # "[!t]" lets LaTeX ignore the float limits; in two columns it then fills whole text pages with floats
    # and skips a column after them. Plain "[tp]" keeps the limits and allows proper float pages.
    src = src.replace("[!t]", "[tp]")
    # The pricer table (Table 2) sits after Section 5.6 in the source. In two columns that text already
    # fills the column, so the table moves on and the "Results" heading block no longer fits; flushbottom
    # then stretches the space above 5.6 into a large gap. Placing it before the 5.6 heading lets it float
    # to the top of the column instead.
    tab_start = "\\begin{table}[tp]\n\\caption{Validation of the batched COS engine"
    sub56 = "\\subsection{Implementation and pricer validation}"
    i0 = src.index(tab_start)
    i1 = src.index("\\end{table}\n", i0) + len("\\end{table}\n")
    table = src[i0:i1].replace("[tp]", "[tb]", 1)
    src = src[:i0] + src[i1:]
    j = src.index(sub56)
    src = src[:j] + table + "\n" + src[j:]
    (HERE / "sn-article_2col.tex").write_text(src, encoding="utf-8")
    print("wrote sn-article_2col.tex")


if __name__ == "__main__":
    main()
