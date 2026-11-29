"""Stage the repository (code + the data/results that experiments read) as a private Kaggle dataset.

Layout inside the dataset mirrors the local workspace, so every script resolves paths exactly as it does
locally (ROOT = .../FYP, official baselines at ROOT.parent / "baselines_src"):
    repo_ds/FYP/{niftyvol, scripts, baselines, tests, reference, data/processed, data/external/...cube,
                 results/<inputs>}
    repo_ds/baselines_src/<official baseline repositories>
Writes FYP/stage_id.txt; set STAGE in a launcher to that id so it refuses to run on a stale dataset version.
Then:  cd kaggle/repo_ds && kaggle datasets version -p . -m "<msg>" --dir-mode zip
"""
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "kaggle" / "repo_ds"
IGN = shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".ipynb_checkpoints", "*.log")


def cp(src, rel=None):
    src = Path(src)
    if not src.exists():
        print("  (missing)", src)
        return
    dst = DST / (rel if rel is not None else Path("FYP") / src.relative_to(ROOT))
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=IGN)
    else:
        shutil.copy2(src, dst)


for d in ("niftyvol", "arbfreeivs", "protocols", "environment", "scripts", "baselines", "tests", "reference", "data/processed", "paper/research_paper", "paper/springer_nature",
          "paper/blackbook", "paper/survey/figs", "figures"):
    cp(ROOT / d)
for f in ("pyproject.toml", "requirements.txt", "README.md", "REPORT.md"):
    cp(ROOT / f)
cp(ROOT / "data/raw/index_close.parquet")
cp(ROOT / "data/external/vix")                       # public CBOE VIX history (base-paper CVAE protocol, SPY)
for f in list((ROOT / "data/external/spy_optionsdx/cube").glob("*.npz")) + list((ROOT / "data/external/spy_optionsdx/cube").glob("*.csv")):
    cp(f)
for pat in ("results/calibration/calib_*", "results/spy/*.npz", "results/spy/*.json", "results/spy/*.pt",
            "results/spy/bajalica_lfm/*", "results/spy/asd/asd_base.pt", "results/generation_v2/*.pt", "results/generation_v2/*.json",
            "results/generation/gen_results.json", "results/risk/risk_sigma.json", "results/risk/risk_results.json",
            "results/basepaper/*/exact_lfm/*.pt", "results/basepaper/*/models/*.pt"):
    for f in ROOT.glob(pat):
        cp(f)
for repo in ("ivs_path_generation", "VolGAN", "diffusion-paper-code", "volatility-surface-simulation"):
    cp(ROOT.parent / "baselines_src" / repo, Path("baselines_src") / repo)
(DST / "dataset-metadata.json").write_text(json.dumps(
    {"title": "niftyvol-repo", "id": "viraj24092005/niftyvol-repo", "licenses": [{"name": "other"}]}))
stage = time.strftime("%Y%m%d-%H%M%S")
(DST / "FYP" / "stage_id.txt").write_text(stage)          # launchers assert this (kaggle/*/run.py STAGE)
(ROOT / "kaggle" / ".stage_id").write_text(stage)
size = sum(p.stat().st_size for p in DST.rglob("*") if p.is_file()) / 1e6
print(f"staged {DST} ({size:.1f} MB), stage id {stage}")
