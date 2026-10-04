"""Build NiftyVol_Paper_Overleaf/refs.tex from the survey bibliography, keeping only cited entries."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "paper"
P = ROOT / "research_paper"
S = ROOT / "survey"

refs = (S / "refs.tex").read_text(encoding="utf-8")
items = re.split(r"(?=\\bibitem\{)", refs)
entries = {}
for e in items[1:]:
    key = re.match(r"\\bibitem\{([^}]*)\}", e).group(1)
    entries[key] = e.split("\\end{thebibliography}")[0].rstrip()

cited = []
for f in sorted(P.glob("*.tex")):
    if f.name == "refs.tex":
        continue
    for grp in re.findall(r"\\cite\{([^}]*)\}", f.read_text(encoding="utf-8")):
        for k in grp.split(","):
            k = k.strip()
            if k and k not in cited:
                cited.append(k)

# correct authorship of arXiv:2608.00616 (first author is D. Bajalica, not O. Brooks)
entries["lfm26"] = (r"\bibitem{lfm26} D. Bajalica, O. Brooks, I. Ben Tahar, and Y. Liu, ``Latent flow matching "
                    r"for arbitrage-aware implied volatility surface generation,'' arXiv:2608.00616, 2026.")
# Phase 2/3 references that are not in the survey bibliography
EXTRA = {
    "han26": r"\bibitem{han26} Y. Han et al., ``Diffusion models for dynamic volatility surface generation and data-driven hedging,'' arXiv:2609.13402, 2026. [Preprint.]",
    "mingone22": r"\bibitem{mingone22} G. Mingone, ``No arbitrage global parametrization for the eSSVI volatility surface,'' arXiv:2204.00312, 2022.",
    "hm17": r"\bibitem{hm17} S. Hendriks and C. Martini, ``The extended SSVI volatility surface,'' SSRN 2971502, 2017.",
    "corbetta19": r"\bibitem{corbetta19} J. Corbetta, P. Cohort, I. Laachir, and C. Martini, ``Robust calibration and arbitrage-free interpolation of SSVI slices,'' arXiv:1804.04924, 2018.",
    "kellerer72": r"\bibitem{kellerer72} H. G. Kellerer, ``Markov-Komposition und eine Anwendung auf Martingale,'' \emph{Mathematische Annalen}, vol. 198, pp. 99--122, 1972.",
    "fz16": r"\bibitem{fz16} T. Fissler and J. F. Ziegel, ``Higher order elicitability and Osband's principle,'' \emph{Annals of Statistics}, vol. 44, no. 4, pp. 1680--1707, 2016.",
    "pzc19": r"\bibitem{pzc19} A. J. Patton, J. F. Ziegel, and R. Chen, ``Dynamic semiparametric models for expected shortfall (and Value-at-Risk),'' \emph{Journal of Econometrics}, vol. 211, no. 2, pp. 388--413, 2019.",
    "dm95": r"\bibitem{dm95} F. X. Diebold and R. S. Mariano, ``Comparing predictive accuracy,'' \emph{Journal of Business \& Economic Statistics}, vol. 13, no. 3, pp. 253--263, 1995.",
    "nw87": r"\bibitem{nw87} W. K. Newey and K. D. West, ``A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix,'' \emph{Econometrica}, vol. 55, no. 3, pp. 703--708, 1987.",
    "hln11": r"\bibitem{hln11} P. R. Hansen, A. Lunde, and J. M. Nason, ``The model confidence set,'' \emph{Econometrica}, vol. 79, no. 2, pp. 453--497, 2011.",
    "gr07": r"\bibitem{gr07} T. Gneiting and A. E. Raftery, ``Strictly proper scoring rules, prediction, and estimation,'' \emph{Journal of the American Statistical Association}, vol. 102, no. 477, pp. 359--378, 2007.",
}
for k, v in EXTRA.items():
    entries.setdefault(k, v)
missing = [k for k in cited if k not in entries]
body = "\n".join(entries[k] for k in cited if k in entries)
(P / "refs.tex").write_text("\\begin{thebibliography}{99}\n\\footnotesize\n\\setlength{\\itemsep}{0pt}\n"
                            + body + "\n\\end{thebibliography}\n", encoding="utf-8")
print(len(cited), "cited;", "missing:", missing)
