"""Layout checks on the compiled blackbook PDF.

Finds (1) section headings stranded at the bottom of a page, (2) pages that are mostly empty, typically a lone
float pushed to its own page, and (3) large vertical gaps inside a page. Chapter-final pages, chapter-opening
pages and the attached papers are not flagged for emptiness.

Usage: python tools/check_layout.py [main.pdf]
"""
import re
import sys
from pathlib import Path

import pymupdf

HEAD = re.compile(r'^\d+(\.\d+)+\s+\S')     # numbered section headings such as "3.7.11 Hyperparameters"


def body_items(page):
    """Return (blocks, body_top, body_bottom): content boxes between the running header and footer."""
    h = page.rect.height
    top, bottom = 0.075 * h, 0.905 * h        # inside the running header and footer
    items = []
    d = page.get_text('dict')
    for b in d['blocks']:
        x0, y0, x1, y1 = b['bbox']
        if y1 < top or y0 > bottom:
            continue
        if b['type'] == 0:
            text = ' '.join(s['text'] for l in b['lines'] for s in l['spans']).strip()
            if not text:
                continue
            sizes = [s['size'] for l in b['lines'] for s in l['spans']]
            bold = any('Bold' in s['font'] or s['flags'] & 16 for l in b['lines'] for s in l['spans'])
            items.append(dict(kind='text', bbox=(x0, y0, x1, y1), text=text, size=max(sizes), bold=bold))
        else:
            items.append(dict(kind='img', bbox=(x0, y0, x1, y1), text=''))
    for dr in page.get_drawings():
        r = dr['rect']
        if r.y1 < top or r.y0 > bottom or r.width * r.height < 4:
            continue
        items.append(dict(kind='draw', bbox=(r.x0, r.y0, r.x1, r.y1), text=''))
    return items, top, bottom


def is_chapter_start(page):
    return bool(re.search(r'^\s*Chapter\s+\d+', page.get_text(), re.M)) and page.get_text().find('CHAPTER') < 0


def main(pdf):
    doc = pymupdf.open(pdf)
    toc = doc.get_toc()
    chapter_pages = {p - 1 for lvl, t, p in toc if lvl == 1}
    attach = [p - 1 for lvl, t, p in toc if t.startswith('Paper I')]
    attach_from = attach[0] + 1 if attach else doc.page_count
    first_body = min(p - 1 for lvl, t, p in toc if lvl == 1 and t[:1].isalpha() and 'List' not in t and t != 'Contents')
    issues = []
    for i in range(first_body, min(doc.page_count, attach_from)):
        page = doc[i]
        items, top, bottom = body_items(page)
        if not items:
            continue
        height = bottom - top
        texts = [it for it in items if it['kind'] == 'text']
        # (1) stranded heading
        heads = [it for it in texts if HEAD.match(it['text']) and it['bold'] and len(it['text']) < 90]
        if heads:
            last = max(heads, key=lambda it: it['bbox'][1])
            below = [it for it in items if it['bbox'][1] > last['bbox'][3] + 1]
            if not below and last['bbox'][3] > top + 0.80 * height:
                issues.append((i, 'stranded heading', last['text']))
        # (2) mostly empty page
        ys = sorted((it['bbox'][1], it['bbox'][3]) for it in items)
        covered, cur0, cur1 = 0.0, None, None
        for a, b in ys:
            if cur1 is None or a > cur1 + 0.03 * height:      # small gaps (table rows, line spacing) count as used
                if cur1 is not None:
                    covered += cur1 - cur0
                cur0, cur1 = a, b
            else:
                cur1 = max(cur1, b)
        covered += cur1 - cur0
        next_is_chapter = (i + 1) in chapter_pages or (i + 1) >= attach_from
        if covered < 0.55 * height and i not in chapter_pages and not next_is_chapter:
            issues.append((i, f'mostly empty ({covered / height:.0%} used)', ''))
        # (4) content starting well below the top: a lone float centred on its own page
        if i not in chapter_pages and ys[0][0] > top + 0.15 * height:
            issues.append((i, f'content starts {(ys[0][0] - top) / height:.0%} down the page', ''))
        # (3) big internal gap
        gaps = [(ys[k + 1][0] - max(b for _, b in ys[:k + 1]), k) for k in range(len(ys) - 1)]
        if gaps:
            g, k = max(gaps)
            if g > 0.22 * height and i not in chapter_pages:
                issues.append((i, f'gap of {g / height:.0%} of the page', ''))
    for i, kind, what in issues:
        label = doc[i].get_text().strip().split('\n')[-1]
        print(f'pdf page {i + 1:3d} (printed {label:>4}): {kind}  {what[:60]}')
    print(f'{len(issues)} layout issue(s)')
    return issues


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / 'main.pdf'))
