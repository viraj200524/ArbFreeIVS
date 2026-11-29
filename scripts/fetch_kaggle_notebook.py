"""Download a finished Kaggle notebook run and store it in the repository as an executed notebook.

Kaggle's API returns a run's output files and its execution log, not the executed .ipynb. The log holds every
stdout/stderr line with a timestamp, so the executed notebook is rebuilt by placing each logged line into the code
cell that printed it: notebooks written by scripts/make_bp_notebooks.py print "<<CELL k>>" at the start of every code
cell; for older runs without markers the boundaries are recovered from each cell's known first output.

    python scripts/fetch_kaggle_notebook.py bp-calibrate [--results]    # --results also copies results_out/** into results/

Writes kaggle/notebooks/basepaper/<name>/<name>.executed.ipynb, <name>.log (raw Kaggle log) and outputs/ (the
run's small text outputs: chain logs, JSON summaries).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# first-output signatures of the code cells of unmarked runs (setup, run, logs, results, collect)
FALLBACK = [r"^dataset stage|^name,|^torch ", r"^\[(chain|stage) \d", r"^=+ chain ",
            r"^(market +family|==== (nifty|spy)|SPYtrain|springer_nature: |paper: |blackbook|nifty missing|spy missing)", r"^\d+ result files collected"]

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--user", default="viraj24092005")
ap.add_argument("--results", action="store_true", help="copy results_out/** into the repository's results/")
a = ap.parse_args()

dest = ROOT / "kaggle" / "notebooks" / "basepaper" / a.name
dl = dest / "_download"
shutil.rmtree(dl, ignore_errors=True)
dl.mkdir(parents=True)
env = dict(os.environ, PYTHONIOENCODING="utf-8")
# run the CLI through the interpreter: Windows application control may block the kaggle.exe launcher
subprocess.run([sys.executable, "-m", "kaggle", "kernels", "output", f"{a.user}/{a.name}", "-p", str(dl)], check=True, env=env,
               stdout=subprocess.DEVNULL)
log = json.loads((dl / f"{a.name}.log").read_text(encoding="utf-8"))
shutil.copy2(dl / f"{a.name}.log", dest / f"{a.name}.log")

nb = json.loads((dest / f"{a.name}.ipynb").read_text(encoding="utf-8"))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
marked = any("<<CELL" in e.get("data", "") for e in log)
cur, outs = -1, {i: [] for i in range(len(code))}
for e in log:
    data, stream = e.get("data", ""), e.get("stream_name", "stdout")
    if stream == "stderr" and re.search(r"Debugger warning|frozen modules|PYDEVD|MissingIDField|_validate\(|NbConvertApp|"
                                        r"mistune|filter_links|cells\[i\]|re\.sub\(", data):
        continue                                                   # kernel/infrastructure noise, not cell output
    m = re.match(r"<<CELL (\d+)>>", data)
    if m:
        cur = int(m.group(1)) - 1
        continue
    if not marked:
        for k, pat in enumerate(FALLBACK):
            if k > cur and k < len(code) and re.match(pat, data):
                cur = k
                break
    if cur >= 0:
        outs[cur].append((stream, data))
for i, c in enumerate(code):
    c["execution_count"] = i + 1
    c["outputs"] = []
    for stream in ("stdout", "stderr"):
        text = "".join(d for s, d in outs[i] if s == stream)
        if text:
            c["outputs"].append({"name": stream, "output_type": "stream", "text": text})
nb["metadata"]["kaggle_run"] = {"kernel": f"{a.user}/{a.name}", "reconstructed_from": f"{a.name}.log",
                                "note": "outputs rebuilt from the Kaggle execution log by scripts/fetch_kaggle_notebook.py"}
(dest / f"{a.name}.executed.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")

out_txt = dest / "outputs"
src = dl / "results_out"
if src.exists():
    for p in src.rglob("*"):
        if p.is_file() and p.suffix in (".txt", ".json", ".log") and p.stat().st_size < 5e6:
            q = out_txt / p.relative_to(src)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
    if a.results:
        for p in src.rglob("*"):
            if p.is_file() and not p.name.startswith("chain_"):
                q = ROOT / "results" / p.relative_to(src)
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, q)
print(f"executed notebook: {dest / (a.name + '.executed.ipynb')}  ({sum(len(v) for v in outs.values())} log lines placed)")
print("results_out files:", sum(1 for p in src.rglob('*') if p.is_file()) if src.exists() else 0)
