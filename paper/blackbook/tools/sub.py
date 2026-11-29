"""Literal find-and-replace in a file (no regex, no shell escaping).

Usage: python tools/sub.py FILE OLD NEW [OLD NEW ...]
Each OLD must occur at least once; every occurrence is replaced.
"""
import sys
from pathlib import Path


def main():
    path = Path(sys.argv[1])
    pairs = sys.argv[2:]
    if len(pairs) % 2:
        sys.exit("OLD and NEW must come in pairs")
    text = path.read_text(encoding="utf-8")
    for old, new in zip(pairs[::2], pairs[1::2]):
        n = text.count(old)
        if n == 0:
            sys.exit(f"not found in {path}: {old[:60]}")
        text = text.replace(old, new)
        print(f"{path.name}: replaced {n} x {old[:50]}")
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
