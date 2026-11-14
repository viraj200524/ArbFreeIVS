"""Build paper/blackbook/refs.tex: the union of the survey and research-paper bibliographies (survey entry wins
on a duplicate key) plus the extra references cited only in the blackbook, restricted to the keys actually cited
in the blackbook sources and in the research-paper tables it inputs, in order of first citation.

    python scripts/build_blackbook_refs.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BB = ROOT / "paper" / "blackbook"
SOURCES = [ROOT / "paper/survey/refs.tex", ROOT / "paper/research_paper/refs.tex"]

EXTRA = {
    "kou02": r"S. G. Kou, ``A jump-diffusion model for option pricing,'' \emph{Management Science}, vol. 48, no. 8, pp. 1086--1101, 2002.",
    "higgins17": r"I. Higgins, L. Matthey, A. Pal, C. Burgess, X. Glorot, M. Botvinick, S. Mohamed and A. Lerchner, ``$\beta$-VAE: Learning basic visual concepts with a constrained variational framework,'' in \emph{Proc. ICLR}, 2017.",
    "sohn15": r"K. Sohn, H. Lee and X. Yan, ``Learning structured output representation using deep conditional generative models,'' in \emph{Advances in Neural Information Processing Systems 28}, 2015.",
    "lewis01": r"A. L. Lewis, ``A simple option formula for general jump-diffusion and other exponential L\'evy processes,'' SSRN 282110, 2001.",
    "kuhn55": r"H. W. Kuhn, ``The Hungarian method for the assignment problem,'' \emph{Naval Research Logistics Quarterly}, vol. 2, pp. 83--97, 1955.",
    "silverman86": r"B. W. Silverman, \emph{Density Estimation for Statistics and Data Analysis}. London: Chapman and Hall, 1986.",
    "villani09": r"C. Villani, \emph{Optimal Transport: Old and New}. Berlin: Springer, 2009.",
    "nse_bhav": r"National Stock Exchange of India, ``F\&O bhavcopy archive and index closing values,'' https://www.nseindia.com, accessed 2026.",
    "cboe_vix": r"Cboe Global Markets, ``VIX index historical data,'' https://www.cboe.com/tradable_products/vix/, accessed November 2026.",
    "paszke19": r"A. Paszke et al., ``PyTorch: An imperative style, high-performance deep learning library,'' in \emph{Advances in Neural Information Processing Systems 32}, 2019.",
}


def parse(path):
    txt = path.read_text(encoding="utf-8")
    items = re.split(r"(?=\\bibitem\{)", txt)
    out = {}
    for it in items:
        m = re.match(r"\\bibitem\{([^}]+)\}\s*(.*)", it, re.S)
        if m:
            body = m.group(2).split(r"\end{thebibliography}")[0].strip()
            out.setdefault(m.group(1), body)
    return out


entries = {}
for src in SOURCES:
    for k, v in parse(src).items():
        entries.setdefault(k, v)
entries.update({k: v for k, v in EXTRA.items() if k not in entries})

texts = [p.read_text(encoding="utf-8") for p in sorted(BB.rglob("*.tex")) if p.name != "refs.tex"]
texts += [p.read_text(encoding="utf-8") for p in sorted((ROOT / "paper/research_paper").glob("tab_*.tex"))]
order = []
for t in texts:
    for grp in re.findall(r"\\cite\{([^}]+)\}", t):
        for k in grp.split(","):
            k = k.strip()
            if k and k not in order:
                order.append(k)
missing = [k for k in order if k not in entries]
if missing:
    raise SystemExit(f"cited but undefined: {missing}")
lines = [r"\begin{thebibliography}{99}", r"\small", r"\setlength{\itemsep}{2pt}"]
lines += [rf"\bibitem{{{k}}} {entries[k]}" for k in order]
lines.append(r"\end{thebibliography}")
(BB / "refs.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{len(order)} references written to {BB / 'refs.tex'}")
