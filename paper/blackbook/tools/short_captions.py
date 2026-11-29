"""Give every figure and table caption a short form for the List of Figures and List of Tables.

The short form is the caption's first sentence, without citations. Captions that already have a short
form are left alone. Usage: python tools/short_captions.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def caption_end(text, start):
    """Index just after the closing brace of the caption argument starting at text[start] == '{'."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError("unbalanced caption")


def short_form(body):
    s = re.sub(r"\s*\\cite\{[^}]*\}", "", body)
    s = re.sub(r"\s+", " ", s).strip()
    m = re.search(r"(?<!\bvs)(?<!\bal)(?<!\be\.g)(?<!\bi\.e)\.(\s|$)", s)
    first = s[:m.start()] if m else s
    first = first.rstrip(":;, ")
    if first.count("$") % 2:
        first = s.rstrip(".")
    return first


def main():
    files = sorted((ROOT / "chapters").glob("*.tex")) + sorted((ROOT / "appendix").glob("*.tex"))
    for tex in files:
        text = tex.read_text(encoding="utf-8")
        out, pos, n = [], 0, 0
        for m in re.finditer(r"\\caption\{", text):
            if m.start() < pos:
                continue
            open_brace = m.end() - 1
            end = caption_end(text, open_brace)
            body = text[open_brace + 1:end - 1]
            out.append(text[pos:m.start()])
            out.append("\\caption[" + short_form(body) + "]{" + body + "}")
            pos = end
            n += 1
        out.append(text[pos:])
        if n:
            tex.write_text("".join(out), encoding="utf-8")
            print(tex.name, n)


if __name__ == "__main__":
    main()
