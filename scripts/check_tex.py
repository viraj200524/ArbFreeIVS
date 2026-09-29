"""Static consistency check of the paper sources (no LaTeX install needed)."""
import re
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "paper" / "research_paper"
txt = {f.name: f.read_text(encoding="utf-8") for f in P.glob("*.tex")}
alltxt = "\n".join(txt.values())
labels = set(re.findall(r"\\label\{([^}]*)\}", alltxt))
refs = set(re.findall(r"\\ref\{([^}]*)\}", alltxt))
print("undefined refs:", sorted(refs - labels))
for f in re.findall(r"\\input\{([^}]*)\}", alltxt):
    if not (P / (f + ".tex")).exists() and not (P / f).exists():
        print("missing input:", f)
for g in re.findall(r"\\includegraphics\[[^]]*\]\{([^}]*)\}", alltxt):
    print("figure", g, "exists" if (P / g).exists() else "MISSING")
for n, t in txt.items():
    b = t.count("{") - t.count("}")
    if b:
        print("brace imbalance", n, b)
bib = set(re.findall(r"\\bibitem\{([^}]*)\}", txt.get("refs.tex", "")))
cites = {k.strip() for g in re.findall(r"\\cite\{([^}]*)\}", alltxt) for k in g.split(",")}
print("missing bib entries:", sorted(cites - bib), "| uncited entries:", sorted(bib - cites))
for n, t in txt.items():
    for m in re.finditer(r"(RISKSENTENCE|TODO|XX\b)", t):
        print("placeholder in", n, ":", m.group(0))
