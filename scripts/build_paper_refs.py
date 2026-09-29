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
missing = [k for k in cited if k not in entries]
body = "\n".join(entries[k] for k in cited if k in entries)
(P / "refs.tex").write_text("\\begin{thebibliography}{99}\n\\footnotesize\n\\setlength{\\itemsep}{0pt}\n"
                            + body + "\n\\end{thebibliography}\n", encoding="utf-8")
print(len(cited), "cited;", "missing:", missing)
