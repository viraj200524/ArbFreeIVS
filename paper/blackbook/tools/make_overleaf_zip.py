"""Package the blackbook for Overleaf.

Writes ../blackbook_overleaf.zip with the sources, the figures the book uses, and the
compiled book as Blackbook_compiled.pdf, so a copy can be downloaded even when Overleaf
cannot finish the compile. Build main.pdf first.

Usage (from paper/blackbook): python tools/make_overleaf_zip.py
"""
import glob
import os
import re
import zipfile

SRC = ['main.tex', 'preamble.tex', 'macros.tex', 'refs.tex']
DIRS = ['frontmatter', 'chapters', 'appendix', 'attachments', 'code']
OUT = os.path.join('..', 'blackbook_overleaf.zip')

used = set()
for f in glob.glob('chapters/*.tex') + glob.glob('appendix/*.tex') + glob.glob('frontmatter/*.tex'):
    used |= set(re.findall(r'includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', open(f, encoding='utf8').read()))

if os.path.exists(OUT):
    os.remove(OUT)
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in SRC:
        z.write(f)
    for d in DIRS:
        for p in sorted(glob.glob(d + '/*')):
            if os.path.isfile(p) and not p.endswith(('.log', '.aux')):
                z.write(p, p.replace(os.sep, '/'))
    for u in sorted(used):
        z.write('figures/' + u, 'figures/' + u)
    z.write('main.pdf', 'Blackbook_compiled.pdf')
print(OUT, round(os.path.getsize(OUT) / 1e6, 1), 'MB,', len(used), 'figures')
