"""Write a two-column copy of the survey (paper/survey/main.tex -> main_2col.tex) for the report appendix.

Wide floats become starred floats so they span both columns; the single-column submission source is
left unchanged.
Usage: python tools/make_survey_2col.py
"""
import re
from pathlib import Path

SURVEY = Path(__file__).resolve().parents[2] / "survey"


def star_wide(text, env):
    """Turn \\begin{env}...\\end{env} into env* when the body uses the full text width."""
    out, pos = [], 0
    pat = re.compile(r"\\begin\{" + env + r"\}(\[[^\]]*\])?")
    for m in pat.finditer(text):
        end = text.index("\\end{" + env + "}", m.end())
        body = text[m.end():end]
        out.append(text[pos:m.start()])
        if "\\textwidth" in body:
            place = "[!tp]" if m.group(1) == "[p]" else "[!t]"
            out.append("\\begin{" + env + "*}" + place + body + "\\end{" + env + "*}")
        else:
            out.append(text[m.start():end + len("\\end{" + env + "}")])
        pos = end + len("\\end{" + env + "}")
    out.append(text[pos:])
    return "".join(out)


# front page: full-width abstract and tighter vertical spacing above and around the title block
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
% let page-wide floats sit close to their first mention instead of collecting at the end
\setcounter{dbltopnumber}{3}
\renewcommand{\dbltopfraction}{0.92}
\renewcommand{\dblfloatpagefraction}{0.55}
\setcounter{topnumber}{3}
\renewcommand{\topfraction}{0.9}
\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.6}
"""

# displays that are wider than one column, rewritten over two lines for the two-column copy only
NARROW = [
    (r"c(x,T)=\frac{C(xF_T,T)}{D_T F_T}=\E^{\mathbb{Q}}\bigl[(X_T-x)^+\bigr],\qquad X_T=S_T/F_T .",
     r"\begin{split}c(x,T)&=\frac{C(xF_T,T)}{D_T F_T}=\E^{\mathbb{Q}}\bigl[(X_T-x)^+\bigr],\\ X_T&=S_T/F_T .\end{split}"),
    ("(\\dd c)_i=\\alpha_i c_{i-1}-(\\alpha_i+\\gamma_i)c_i+\\gamma_i c_{i+1},\\qquad\n"
     "\\alpha_i=\\frac{2}{h_i(h_i+h_{i+1})},\\quad \\gamma_i=\\frac{2}{h_{i+1}(h_i+h_{i+1})},",
     r"\begin{split}(\dd c)_i&=\alpha_i c_{i-1}-(\alpha_i+\gamma_i)c_i+\gamma_i c_{i+1},\\"
     r" \alpha_i&=\frac{2}{h_i(h_i+h_{i+1})},\quad \gamma_i=\frac{2}{h_{i+1}(h_i+h_{i+1})},\end{split}"),
    (r"\Pc_L^\circ=\bigl\{c:\ (\dd c_j)_i>0,\ c_{j,i}-c_{j-1,i}>0\ \text{ for all } j=1,\dots,M,\ i=1,\dots,N-1\bigr\},",
     r"\begin{split}\Pc_L^\circ=\bigl\{c:\ &(\dd c_j)_i>0,\ c_{j,i}-c_{j-1,i}>0\\ &\text{for all } j\le M,\ 1\le i\le N-1\bigr\},\end{split}"),
    (r"(I-B_j\dd)\,c_j=c_{j-1}\quad\text{on interior nodes, with }c_{j,0}=1-x_0,\ c_{j,N}=0 .",
     r"\begin{split}&(I-B_j\dd)\,c_j=c_{j-1}\ \text{on interior nodes},\\ &c_{j,0}=1-x_0,\ c_{j,N}=0 .\end{split}"),
    (r"\log\bigl|\det J(\theta)\bigr|=\sum_{j=1}^M\Bigl[\sum_{i=1}^{N-1}\theta_{j,i}+\sum_{i=1}^{N-1}\log(\dd c_j)_i-\log\det\bigl(I-B_j\dd_0\bigr)\Bigr],",
     r"\begin{split}\log\bigl|\det J(\theta)\bigr|=\sum_{j=1}^M\Bigl[&\sum_{i=1}^{N-1}\theta_{j,i}+\sum_{i=1}^{N-1}\log(\dd c_j)_i\\ &-\log\det\bigl(I-B_j\dd_0\bigr)\Bigr],\end{split}"),
]


def main():
    src = (SURVEY / "main.tex").read_text(encoding="utf-8")
    src = src.replace("\\documentclass[pdflatex,sn-apa]{sn-jnl}",
                      "\\documentclass[pdflatex,sn-apa,twocolumn]{sn-jnl}\n"
                      "\\geometry{a4paper,left=16mm,right=16mm,top=18mm,bottom=20mm,columnsep=7mm}\n"
                      + FRONT_PAGE, 1)
    for env in ("figure", "table"):
        src = star_wide(src, env)
    src = src.replace("\\begin{algorithm}[t]", "\\begin{algorithm*}[t]").replace("\\end{algorithm}", "\\end{algorithm*}")
    for old, new in NARROW:
        if old not in src:
            raise SystemExit("display not found: " + old[:50])
        src = src.replace(old, new)
    (SURVEY / "main_2col.tex").write_text(src, encoding="utf-8")
    print("written", SURVEY / "main_2col.tex")


if __name__ == "__main__":
    main()
