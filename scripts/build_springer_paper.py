"""Build the Springer Nature (sn-jnl) single-file manuscript from the modular paper sources.

    python scripts/build_springer_paper.py

Reads paper/research_paper/sn_article_skeleton.tex, inlines every \\input (the template asks for one .tex file),
expands the generated result macros of bp_macros.tex / bp_text.tex into plain text, copies every figure into
paper/springer_nature/figures/ and writes paper/springer_nature/sn-article.tex. The class file, the bst styles and
sn-bibliography.bib live in paper/springer_nature/ (copied from the December 2024 template package).
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "paper" / "research_paper"
OUT = ROOT / "paper" / "springer_nature"
FIG = OUT / "figures"
MACRO_FILES = ("bp_macros.tex", "bp_text.tex")


def read_group(s: str, i: int) -> tuple[str, int]:
    """Return the contents of the balanced {...} group starting at s[i] == '{' and the index after it."""
    assert s[i] == "{", s[i:i + 40]
    depth, j = 0, i
    while True:
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1


def load_macros() -> dict[str, str]:
    """Zero-argument \\newcommand definitions of the generated macro files."""
    macros = {}
    for name in MACRO_FILES:
        s = (SRC / name).read_text(encoding="utf-8")
        for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}", s):
            body, _ = read_group(s, m.end())
            macros[m.group(1)] = body.lstrip("%\n") if body.startswith("%") else body
    return macros


def expand(text: str, macros: dict[str, str]) -> str:
    pat = re.compile(r"\\(" + "|".join(sorted(map(re.escape, macros), key=len, reverse=True)) + r")(?![A-Za-z])(\{\})?")
    for _ in range(10):
        new = pat.sub(lambda m: macros[m.group(1)], text)
        if new == text:
            return text
        text = new
    raise RuntimeError("macro expansion did not converge")


def strip_comment_lines(s: str) -> str:
    return "\n".join(line for line in s.splitlines() if not line.lstrip().startswith("%"))


def flatten(text: str) -> str:
    def if_exists(m):
        return f"\\input{{{m.group(2)}}}" if (SRC / (m.group(1).removesuffix(".tex") + ".tex")).exists() else ""
    text = re.sub(r"\\IfFileExists\{([^}]*)\}\{\\input\{([^}]*)\}\}\{\}", if_exists, text)

    def inline(m):
        name = m.group(1).removesuffix(".tex")
        if name + ".tex" in MACRO_FILES:
            return ""
        body = (SRC / (name + ".tex")).read_text(encoding="utf-8")
        return flatten(strip_comment_lines(body)).strip("\n")
    return re.sub(r"\\input\{([^}]*)\}", inline, text)


def springerise(text: str) -> tuple[str, list[str]]:
    figs = []

    def graphic(m):
        path = m.group(2)
        figs.append(path)
        return f"{m.group(1)}{{figures/{Path(path).name}}}"
    text = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?)\{([^}]*)\}", graphic, text)
    # single-column journal layout: no spanning floats, no column balancing
    text = re.sub(r"\\begin\{(figure|table)\*\}", r"\\begin{\1}", text)
    text = re.sub(r"\\end\{(figure|table)\*\}", r"\\end{\1}", text)
    # [t]-only floats taller than the top-float fraction drift to the end of the document (the 20-row risk
    # table did): allow here, top, bottom or a float page so every float stays near its first reference
    text = re.sub(r"\\begin\{(figure|table)\}(\[[a-zA-Z!]*\])?", r"\\begin{\1}[!htbp]", text)
    # the six-column architecture diagram is unreadable at single-column width: give it a landscape page
    # (sidewaysfigure, supported by the template) at its natural size
    def sideways(m):
        block = m.group(0)
        if "fig_architecture" not in block:
            return block
        block = re.sub(r"\\begin\{figure\}(\[[^\]]*\])?", r"\\begin{sidewaysfigure}", block)
        block = block.replace("\\end{figure}", "\\end{sidewaysfigure}")
        return re.sub(r"\\includegraphics\[[^\]]*\]", r"\\includegraphics[width=0.95\\textheight]", block)
    text = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", sideways, text, flags=re.S)
    text = text.replace("\\balance", "")
    text = text.replace("\\bottomrule", "\\botrule")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text, figs


def main() -> None:
    skeleton = (SRC / "sn_article_skeleton.tex").read_text(encoding="utf-8")
    head, body = skeleton.split("\\begin{document}", 1)
    body = flatten(body)
    body = expand(body, load_macros())
    body, figs = springerise(body)
    left = sorted(set(re.findall(r"\\(bp[A-Z][A-Za-z]*|BP[a-z][A-Za-z]*)(?![A-Za-z])", body)))
    if left:
        raise SystemExit(f"unexpanded macros: {left}")
    if "\\input" in body:
        raise SystemExit("an \\input survived flattening")
    banner = ("% GENERATED by scripts/build_springer_paper.py from paper/research_paper/ -- do not edit here;\n"
              "% edit sn_article_skeleton.tex or the section files there and rerun the script.\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sn-article.tex").write_text(banner + head + "\\begin{document}" + body, encoding="utf-8")
    if FIG.exists():
        shutil.rmtree(FIG)
    FIG.mkdir()
    for f in sorted(set(figs)):
        shutil.copy2(SRC / f, FIG / Path(f).name)
    print(f"wrote {OUT / 'sn-article.tex'} with {len(set(figs))} figures in {FIG}")


if __name__ == "__main__":
    main()
