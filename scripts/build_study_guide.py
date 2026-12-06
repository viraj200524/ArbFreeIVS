"""Build docs/study_guide.html from docs/STUDY_GUIDE.md.

A self-contained, responsive reading page: table of contents with scroll tracking, light/dark themes, KaTeX formulas
rendered offline from docs/study_guide_assets/katex, figures with captions and click-to-zoom, and a reading-progress bar.

Usage (from the repository root): python scripts/build_study_guide.py
"""
import html
import re
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'docs' / 'STUDY_GUIDE.md'
OUT = ROOT / 'docs' / 'study_guide.html'


def protect_math(text):
    """Swap $$...$$ and $...$ for placeholders so Markdown does not touch the TeX."""
    store = []

    def keep(tex, display):
        store.append((tex, display))
        return f'@@MATH{len(store) - 1}@@'

    text = re.sub(r'\$\$(.+?)\$\$', lambda m: keep(m.group(1).strip(), True), text, flags=re.S)
    text = re.sub(r'(?<![\\$\w])\$(?!\s)([^$]{1,300}?)(?<!\s)\$(?![\w$])',
                  lambda m: keep(' '.join(m.group(1).split('\n')), False), text)
    return text, store


def restore_math(body, store):
    def put(m):
        tex, display = store[int(m.group(1))]
        tag = 'div' if display else 'span'
        cls = 'math display' if display else 'math'
        return f'<{tag} class="{cls}">{html.escape(tex)}</{tag}>'

    body = re.sub(r'<p>\s*(@@MATH(\d+)@@)\s*</p>', lambda m: put(re.match(r'@@MATH(\d+)@@', m.group(1))), body)
    return re.sub(r'@@MATH(\d+)@@', put, body)


def figures(body):
    """<p><img ...>\\n<em>caption</em></p>  ->  <figure>."""
    pat = re.compile(r'<p>(<img [^>]+>)\s*<em>(.*?)</em></p>', re.S)
    return pat.sub(lambda m: f'<figure>{m.group(1).replace("<img ", "<img loading=\"lazy\" ")}'
                             f'<figcaption>{m.group(2)}</figcaption></figure>', body)


def tables(body):
    return body.replace('<table>', '<div class="table-wrap"><table>').replace('</table>', '</table></div>')


def list_spacing(text):
    """Python-Markdown needs a blank line before a list; GitHub does not. Insert one where it is missing."""
    item = re.compile(r'^(\s*)([-*]|\d+\.)\s')
    out, prev = [], ''
    for line in text.split('\n'):
        if item.match(line) and prev.strip() and not item.match(prev) and not prev.startswith((' ', '\t')):
            out.append('')
        out.append(line)
        prev = line
    return '\n'.join(out)


def build():
    text = list_spacing(SRC.read_text(encoding='utf8'))
    text, store = protect_math(text)
    md = markdown.Markdown(extensions=['tables', 'fenced_code', 'toc', 'sane_lists'],
                           extension_configs={'toc': {'toc_depth': '2-3'}})
    body = md.convert(text)
    body = tables(figures(restore_math(body, store)))
    toc = restore_math(md.toc, store)
    title = 'Study Guide: Arbitrage-Free Implied Volatility Surface Generation'
    OUT.write_text(TEMPLATE.replace('{{TITLE}}', title).replace('{{TOC}}', toc).replace('{{BODY}}', body), encoding='utf8')
    print(f'wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e3:.0f} kB, {len(store)} formulas)')


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{TITLE}}</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%231e3a8a'/%3E%3Cpath d='M6 22 Q13 6 16 16 T26 10' stroke='%23ff7a45' stroke-width='3' fill='none' stroke-linecap='round'/%3E%3C/svg%3E">
<link rel="stylesheet" href="study_guide_assets/katex/katex.min.css">
<style>
:root{
  --bg:#faf9f6; --panel:#f2efe8; --text:#24221f; --muted:#6b665e; --line:#e3ddd2; --accent:#c2562d; --accent-soft:#f6e3d8;
  --navy:#1e3a8a; --code:#f0ece4; --shadow:0 1px 2px rgba(0,0,0,.05),0 4px 16px rgba(0,0,0,.05);
  --serif:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;
  --sans:-apple-system,"Segoe UI",system-ui,Roboto,"Helvetica Neue",Arial,sans-serif;
  --mono:ui-monospace,"Cascadia Code","SF Mono",Consolas,monospace;
}
[data-theme="dark"]{
  --bg:#1f1e1c; --panel:#262522; --text:#ece8e1; --muted:#a39d93; --line:#3a3833; --accent:#e58a5f; --accent-soft:#3a2a22;
  --navy:#9fb0e8; --code:#2c2b28; --shadow:0 1px 2px rgba(0,0,0,.3),0 4px 16px rgba(0,0,0,.25);
}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:72px}
body{margin:0;background:var(--bg);color:var(--text);font:17px/1.75 var(--sans);-webkit-font-smoothing:antialiased;transition:background .2s,color .2s}
#progress{position:fixed;top:0;left:0;height:3px;width:0;background:var(--accent);z-index:60}
header.bar{position:sticky;top:0;z-index:50;display:flex;align-items:center;gap:12px;padding:10px 18px;background:color-mix(in srgb,var(--bg) 88%,transparent);
  backdrop-filter:blur(10px);border-bottom:1px solid var(--line)}
header.bar .t{font-weight:600;font-size:15px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:1}
header.bar .t small{display:block;font-weight:400;color:var(--muted);font-size:12.5px}
.btn{border:1px solid var(--line);background:var(--panel);color:var(--text);border-radius:10px;padding:7px 11px;font:500 14px var(--sans);cursor:pointer}
.btn:hover{border-color:var(--accent)}
#menuBtn{display:none}
.layout{display:grid;grid-template-columns:290px minmax(0,1fr);max-width:1240px;margin:0 auto}
nav.toc{position:sticky;top:58px;height:calc(100vh - 58px);overflow:auto;padding:22px 14px 40px 22px;border-right:1px solid var(--line);font-size:14px}
nav.toc .search{width:100%;padding:8px 10px;border-radius:10px;border:1px solid var(--line);background:var(--panel);color:var(--text);font:14px var(--sans);margin-bottom:12px}
nav.toc ul{list-style:none;margin:0;padding:0}
nav.toc ul ul{padding-left:14px;margin:2px 0 6px;border-left:1px solid var(--line)}
nav.toc a{display:block;padding:4px 10px;border-radius:8px;color:var(--muted);text-decoration:none;line-height:1.35}
nav.toc > div > ul > li > a{color:var(--text);font-weight:600;margin-top:4px}
nav.toc a:hover{background:var(--panel);color:var(--text)}
nav.toc a.active{background:var(--accent-soft);color:var(--accent)}
nav.toc li.hide{display:none}
main{padding:28px 28px 120px;min-width:0}
article{max-width:780px;margin:0 auto}
article h1{font:700 2.05rem/1.2 var(--serif);letter-spacing:-.01em;margin:.4em 0 .5em}
article h2{font:650 1.55rem/1.3 var(--serif);margin:2.4em 0 .6em;padding-top:.6em;border-top:1px solid var(--line)}
article h3{font:650 1.18rem/1.35 var(--sans);margin:1.9em 0 .4em}
article h2 a.anchor,article h3 a.anchor{opacity:0;margin-left:8px;color:var(--muted);text-decoration:none;font-size:.8em}
article h2:hover a.anchor,article h3:hover a.anchor{opacity:1}
article p{margin:.75em 0}
article a{color:var(--accent);text-decoration:none;border-bottom:1px solid color-mix(in srgb,var(--accent) 35%,transparent)}
article strong{font-weight:650}
article ul,article ol{padding-left:1.4em;margin:.6em 0}
article li{margin:.3em 0}
article hr{border:0;border-top:1px solid var(--line);margin:2.2em 0}
article code{font:0.88em var(--mono);background:var(--code);padding:.12em .38em;border-radius:6px}
article pre{background:var(--code);padding:14px 16px;border-radius:12px;overflow:auto}
article pre code{background:none;padding:0}
article blockquote{margin:1em 0;padding:.6em 1.1em;border-left:3px solid var(--accent);background:var(--panel);border-radius:0 10px 10px 0}
.table-wrap{overflow-x:auto;margin:1.1em 0;border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow)}
table{border-collapse:collapse;width:100%;font-size:.9em;line-height:1.5}
th,td{padding:9px 12px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}
th{background:var(--panel);font-weight:650;white-space:nowrap}
tr:last-child td{border-bottom:0}
td[align=right],th[align=right]{text-align:right;font-variant-numeric:tabular-nums}
figure{margin:1.6em 0;padding:12px;background:#fff;border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow)}
[data-theme="dark"] figure{background:#f7f5f1}
figure img{display:block;width:100%;height:auto;border-radius:8px;cursor:zoom-in}
figcaption{font-size:.86em;line-height:1.55;color:#5b574f;padding:10px 4px 2px}
.math.display{overflow-x:auto;overflow-y:hidden;margin:1.1em 0;padding:12px 14px;background:var(--panel);border-radius:12px}
.katex{font-size:1.06em}
.katex-display{margin:0}
#lightbox{position:fixed;inset:0;background:rgba(15,14,12,.88);display:none;align-items:center;justify-content:center;z-index:100;padding:20px;cursor:zoom-out}
#lightbox img{max-width:100%;max-height:100%;border-radius:10px;background:#fff}
#toTop{position:fixed;right:20px;bottom:20px;z-index:40;opacity:0;pointer-events:none;transition:opacity .2s}
#toTop.show{opacity:1;pointer-events:auto}
.scrim{display:none}
@media (max-width:980px){
  .layout{grid-template-columns:1fr}
  #menuBtn{display:inline-block}
  nav.toc{position:fixed;top:0;left:0;width:min(86vw,340px);height:100vh;z-index:80;background:var(--bg);transform:translateX(-102%);transition:transform .22s ease;box-shadow:var(--shadow);padding-top:20px}
  nav.toc.open{transform:none}
  .scrim.open{display:block;position:fixed;inset:0;background:rgba(0,0,0,.35);z-index:70}
  main{padding:18px 16px 100px}
  body{font-size:16.5px}
  article h1{font-size:1.65rem}
  article h2{font-size:1.32rem}
}
@media print{header.bar,nav.toc,#toTop,#progress{display:none}.layout{display:block}figure{break-inside:avoid}}
</style>
</head>
<body>
<div id="progress"></div>
<header class="bar">
  <button class="btn" id="menuBtn" aria-label="Contents">&#9776;</button>
  <div class="t">Study Guide<small>Arbitrage-Free Implied Volatility Surface Generation · Exact LFM</small></div>
  <button class="btn" id="themeBtn" aria-label="Toggle theme">&#9680; Theme</button>
</header>
<div class="layout">
  <nav class="toc" id="toc"><input class="search" id="tocSearch" placeholder="Filter sections..." aria-label="Filter sections">{{TOC}}</nav>
  <div class="scrim" id="scrim"></div>
  <main><article id="content">{{BODY}}</article></main>
</div>
<button class="btn" id="toTop" aria-label="Back to top">&#8593; Top</button>
<div id="lightbox"><img alt=""></div>
<script src="study_guide_assets/katex/katex.min.js"></script>
<script>
(function(){
  // formulas
  document.querySelectorAll('.math').forEach(function(el){
    var tex = el.textContent, disp = el.classList.contains('display');
    try { katex.render(tex, el, {displayMode: disp, throwOnError: false, strict: 'ignore'}); }
    catch(e){ el.textContent = tex; }
  });
  // re-scroll to the linked section once formulas have changed the layout
  if (location.hash) { var tgt = document.getElementById(decodeURIComponent(location.hash.slice(1))); if (tgt) tgt.scrollIntoView(); }
  // theme
  var root = document.documentElement, saved = localStorage.getItem('sg-theme');
  if (saved) root.setAttribute('data-theme', saved);
  else if (matchMedia('(prefers-color-scheme: dark)').matches) root.setAttribute('data-theme', 'dark');
  document.getElementById('themeBtn').onclick = function(){
    var t = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', t); localStorage.setItem('sg-theme', t);
  };
  // heading anchors
  document.querySelectorAll('article h2[id], article h3[id]').forEach(function(h){
    var a = document.createElement('a'); a.href = '#' + h.id; a.className = 'anchor'; a.textContent = '#'; h.appendChild(a);
  });
  // mobile drawer
  var toc = document.getElementById('toc'), scrim = document.getElementById('scrim');
  function close(){ toc.classList.remove('open'); scrim.classList.remove('open'); }
  document.getElementById('menuBtn').onclick = function(){ toc.classList.add('open'); scrim.classList.add('open'); };
  scrim.onclick = close;
  toc.addEventListener('click', function(e){ if (e.target.tagName === 'A') close(); });
  // filter
  document.getElementById('tocSearch').addEventListener('input', function(){
    var q = this.value.toLowerCase();
    toc.querySelectorAll('li').forEach(function(li){ li.classList.toggle('hide', q && li.textContent.toLowerCase().indexOf(q) < 0); });
  });
  // scrollspy, progress, back-to-top
  var links = Array.prototype.slice.call(toc.querySelectorAll('a[href^="#"]'));
  var heads = links.map(function(a){ return document.getElementById(decodeURIComponent(a.getAttribute('href').slice(1))); });
  var bar = document.getElementById('progress'), top = document.getElementById('toTop');
  function onScroll(){
    var y = window.scrollY, h = document.documentElement.scrollHeight - innerHeight;
    bar.style.width = (h > 0 ? 100 * y / h : 0) + '%';
    top.classList.toggle('show', y > 900);
    var cur = -1;
    heads.forEach(function(el, i){ if (el && el.getBoundingClientRect().top < 110) cur = i; });
    links.forEach(function(a, i){ a.classList.toggle('active', i === cur); });
    if (cur >= 0 && innerWidth > 980) {
      var a = links[cur], r = a.getBoundingClientRect(), tr = toc.getBoundingClientRect();
      if (r.top < tr.top + 40 || r.bottom > tr.bottom - 40) toc.scrollTop += r.top - tr.top - tr.height / 3;
    }
  }
  addEventListener('scroll', onScroll, {passive: true}); onScroll();
  top.onclick = function(){ scrollTo({top: 0, behavior: 'smooth'}); };
  // lightbox
  var lb = document.getElementById('lightbox'), lbi = lb.querySelector('img');
  document.querySelectorAll('figure img').forEach(function(img){
    img.onclick = function(){ lbi.src = img.src; lbi.alt = img.alt; lb.style.display = 'flex'; };
  });
  lb.onclick = function(){ lb.style.display = 'none'; };
  addEventListener('keydown', function(e){ if (e.key === 'Escape') { lb.style.display = 'none'; close(); } });
})();
</script>
</body>
</html>
'''

if __name__ == '__main__':
    build()
