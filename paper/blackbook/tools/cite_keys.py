"""List citation keys in order of first use, and which are missing from refs.tex.

Usage: python tools/cite_keys.py            report used / missing / unused keys
       python tools/cite_keys.py --stub     write a placeholder refs.tex (for drafting only)
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["chapters", "appendix"]


def used_keys():
    keys = []
    files = []
    for d in ORDER:
        files += sorted((ROOT / d).glob("*.tex"))
    for f in files:
        for m in re.finditer(r"\\cite[tp]?\{([^}]*)\}", f.read_text(encoding="utf-8")):
            for k in m.group(1).split(","):
                k = k.strip()
                if k and k not in keys:
                    keys.append(k)
    return keys


def main():
    keys = used_keys()
    refs = ROOT / "refs.tex"
    if "--stub" in sys.argv:
        body = "\\begin{thebibliography}{99}\n" + "".join(f"\\bibitem{{{k}}} x\n" for k in keys)
        refs.write_text(body + "\\end{thebibliography}\n", encoding="utf-8")
        print(len(keys), "stub entries written")
        return
    have = re.findall(r"\\bibitem\{([^}]*)\}", refs.read_text(encoding="utf-8"))
    print("used:", len(keys))
    print("missing:", [k for k in keys if k not in have])
    print("unused:", [k for k in have if k not in keys])


if __name__ == "__main__":
    main()
