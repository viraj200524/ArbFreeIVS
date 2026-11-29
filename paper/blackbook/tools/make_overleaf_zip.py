"""Package the blackbook for Overleaf.

Writes ../blackbook_overleaf.zip with only the sources and the figures the book uses.
The zipped main.tex has the attached papers switched off (\\attachpapersfalse), so it
compiles within the free plan's time limit; set it to true for the final PDF.

Usage (from paper/blackbook): python tools/make_overleaf_zip.py
"""
import glob
import os
import re
import zipfile

SRC = ['preamble.tex', 'macros.tex', 'refs.tex']
DIRS = ['frontmatter', 'chapters', 'appendix', 'attachments', 'code']
OUT = os.path.join('..', 'blackbook_overleaf.zip')

used = set()
for f in glob.glob('chapters/*.tex') + glob.glob('appendix/*.tex') + glob.glob('frontmatter/*.tex'):
    used |= set(re.findall(r'includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', open(f, encoding='utf8').read()))

main = open('main.tex', encoding='utf8').read()
assert r'\attachpaperstrue' in main
main = main.replace(r'\attachpaperstrue', r'\attachpapersfalse')

if os.path.exists(OUT):
    os.remove(OUT)
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    z.writestr('main.tex', main)
    for f in SRC:
        z.write(f)
    for d in DIRS:
        for p in sorted(glob.glob(d + '/*')):
            if os.path.isfile(p) and not p.endswith(('.log', '.aux')):
                z.write(p, p.replace(os.sep, '/'))
    for u in sorted(used):
        z.write('figures/' + u, 'figures/' + u)
print(OUT, round(os.path.getsize(OUT) / 1e6, 1), 'MB,', len(used), 'figures')
