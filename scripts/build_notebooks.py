"""Generate the project notebooks (notebooks/*.ipynb) with nbformat.

    python scripts/build_notebooks.py            # write notebooks
    python scripts/build_notebooks.py --execute  # also execute them in place (needs ipykernel)

GPU cells are guarded by `HAS_TORCH`; on a machine without a working PyTorch they print a note and
the notebook still runs end to end on the stored results.
"""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
NB.mkdir(exist_ok=True)

SETUP = '''import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from niftyvol import eda
eda.style()
%matplotlib inline'''

TORCH = '''try:
    import torch
    HAS_TORCH = True
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    PRICE_DEV = "cpu"   # float64 COS pricer: consumer GPUs run FP64 at 1/64 rate (RTX 3050: 4-5x slower than CPU)
    print("PyTorch", torch.__version__, "| networks on", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "", "| pricer on", PRICE_DEV)
except Exception as e:           # e.g. Windows Smart App Control blocks the torch DLLs
    HAS_TORCH = False
    print("PyTorch unavailable here -> GPU cells are skipped; stored results are used instead.", repr(e)[:120])'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    return n


books = {}

# ------------------------------------------------------------------ 01 data pipeline
books["01_data_pipeline.ipynb"] = nb([
    ("md", "# 01 · Data pipeline: NSE bhavcopies → implied-volatility surfaces\n\n"
           "Official NSE F&O bhavcopies (legacy format until 5 Jul 2024, UDiFF afterwards) and daily index closes are "
           "downloaded by `scripts/download_nse.py`; `scripts/build_surfaces.py` turns them into cleaned OTM implied "
           "vols, per-expiry SVI slices and a fixed 6 × 9 grid (tenor × x = log(K/F)/√τ); `scripts/data_audit.py` "
           "computes the dataset statistics and the input static-arbitrage audit.\n\n"
           "The full download takes ~30 min and the surface build ~10 min on 8 CPU cores, so they are switched off by "
           "default — the processed files are already in `data/processed/`."),
    ("code", SETUP),
    ("code", 'RUN_DOWNLOAD = False   # set True to re-download 2019-01 .. 2026-09 from nsearchives.nseindia.com\n'
             'RUN_BUILD = False      # set True to rebuild data/processed from data/raw\n'
             'import subprocess\n'
             'if RUN_DOWNLOAD:\n'
             '    subprocess.run([sys.executable, str(ROOT/"scripts/download_nse.py"), "--start", "2019-01-01", "--end", "2026-09-25"], check=True)\n'
             'if RUN_BUILD:\n'
             '    subprocess.run([sys.executable, str(ROOT/"scripts/build_surfaces.py"), "--symbol", "NIFTY"], check=True)\n'
             '    subprocess.run([sys.executable, str(ROOT/"scripts/data_audit.py")], check=True)'),
    ("md", "## Raw bhavcopy rows (unified schema)"),
    ("code", 'raw = pd.read_parquet(ROOT/"data/raw/fo_NIFTY_2024.parquet")\n'
             'print(raw.shape); raw[(raw.instrument=="OPT") & (raw.contracts>0)].head(8)'),
    ("md", "## Cleaned OTM quotes with forward, discount factor and implied volatility"),
    ("code", 'q = pd.read_parquet(ROOT/"data/processed/quotes_NIFTY.parquet")\n'
             'print(f"{len(q):,} quotes on {q.date.nunique():,} days")\n'
             'q[["date","expiry","days","strike","opt_type","close","contracts","F","D","k","iv"]].sample(8, random_state=0)'),
    ("md", "## Per-expiry raw-SVI slices"),
    ("code", 'sl = pd.read_parquet(ROOT/"data/processed/slices_NIFTY.parquet")\n'
             'print(f"{len(sl):,} slices; median fit RMSE {sl.rmse.median()*100:.2f} vol pts")\nsl.head()'),
    ("md", "## The gridded surfaces"),
    ("code", 'z = np.load(ROOT/"data/processed/surfaces_NIFTY.npz", allow_pickle=True)\n'
             'iv, dates = z["iv"], pd.to_datetime(z["dates"])\n'
             'print("surfaces", iv.shape, "tenors (days)", z["tenor_days"], "x grid", z["x_grid"])\n'
             'print("complete days:", int(np.all(np.isfinite(iv),(1,2)).sum()))\n'
             'pd.DataFrame(iv[-1]*100, index=["1W","2W","1M","2M","3M","6M"], columns=[f"{v:+.2f}" for v in z["x_grid"]]).round(2)'),
    ("md", "## Input audit (dataset statistics and static-arbitrage violation rates)"),
    ("code", 'audit = json.load(open(ROOT/"data/processed/audit_NIFTY.json"))\n'
             'print(json.dumps({k: audit[k] for k in ["n_days","date_range","n_quotes","n_slices","days_complete_grid",'
             '"raw_slice_violation_rate","grid_battery_complete_days"]}, indent=1))'),
])

# ------------------------------------------------------------------ 02 EDA
eda_cells = [("md", "# 02 · Exploratory data analysis of NIFTY implied-volatility surfaces\n\n"
                    "All analyses come from `niftyvol/eda.py`, the same code that renders the figures in `REPORT.md`."),
             ("code", SETUP), ("code", 'd = eda.load(ROOT, raw=True)\nprint(len(d["dates"]), "days", d["dates"][0].date(), "->", d["dates"][-1].date())')]
for title, fn in [("Market activity: volume and the dominance of short expiries", "liquidity"),
                  ("Term structure of at-the-money volatility", "term_structure"),
                  ("Typical smiles by tenor", "smiles"), ("Put skew and India VIX", "skew_vs_vix"),
                  ("Principal components of daily surface changes", "pca_changes"),
                  ("Leverage effect and fat-tailed returns", "leverage_and_returns"),
                  ("Fit quality of the SVI slices and extrapolation on the grid", "fit_quality")]:
    eda_cells += [("md", f"## {title}"), ("code", f"fig, st = eda.{fn}(d); plt.show(); st")]
eda_cells += [("md", "## Level of the surface vs India VIX, calm vs crisis smiles, and the input audit by year"),
              ("code", 'from IPython.display import Image, display\n'
                       'display(Image(filename=str(ROOT/"figures/fig_data_overview.png"), width=1000))\n'
                       'display(Image(filename=str(ROOT/"figures/fig_input_audit.png"), width=600))')]
books["02_eda.ipynb"] = nb(eda_cells)

# ------------------------------------------------------------------ 03 pricer + calibration
books["03_pricer_and_calibration.ipynb"] = nb([
    ("md", "# 03 · Pricer validation, calendar-arbitrage search and panel calibration\n\n"
           "The COS pricer, the two model families (MRS-J, NJZB) and the panel calibrator run on GPU. On Kaggle they were "
           "launched with `kaggle/k_validate`, `kaggle/k_diag` and `kaggle/k_calibrate`; the outputs are stored in "
           "`results/`. The GPU cells below re-run small versions when PyTorch is available."),
    ("code", SETUP), ("code", TORCH),
    ("md", "## 1. Validation gate (stored Kaggle log)"),
    ("code", 'print(open(ROOT/"results/validation/pricer_validation.txt", encoding="utf-8").read()[-3500:])'),
    ("md", "## 2. Pricing a surface from parameters (GPU / CPU with PyTorch)"),
    ("code", 'if HAS_TORCH:\n'
             '    from niftyvol.models import MRSJ, NJZB, surface_iv, RDT\n'
             '    tenors = torch.tensor([7,14,30,60,91,182], dtype=RDT)/365\n'
             '    x = torch.tensor([-0.40,-0.30,-0.22,-0.15,-0.08,0.0,0.06,0.12,0.18], dtype=RDT)\n'
             '    k = (x[None]*torch.sqrt(tenors)[:,None]).to(PRICE_DEV)\n'
             '    cal = np.load(ROOT/"results/calibration/calib_MRSJ_g0.001.npz", allow_pickle=True)\n'
             '    u = torch.as_tensor(cal["U"][-1:], dtype=RDT, device=PRICE_DEV)\n'
             '    iv_model = surface_iv(MRSJ(tenors), u, k).cpu().numpy()[0]\n'
             '    print(np.round(iv_model*100, 2))\nelse:\n    print("skipped (no PyTorch)")'),
    ("md", "## 3. Adversarial search for calendar arbitrage (Proposition 2)"),
    ("code", 'adv = json.load(open(ROOT/"results/adversarial/adversarial_calendar.json"))\n'
             'pd.DataFrame({m: {k: v for k, v in r.items() if k in ("max_total_var_violation","frac_starts_violating","at_tenor_pair_days","at_k")} for m, r in adv.items()}).T'),
    ("md", "## 4. Panel calibration results (1,900 days)"),
    ("code", 'res = eda.load_results(ROOT)\n'
             'pd.DataFrame({m: {k: v for k, v in s.items() if isinstance(v, (int, float))} for m, s in res["cal_summary"].items()}).round(3)'),
    ("code", 'pd.DataFrame({m: s["rmse_by_tenor"] for m, s in res["cal_summary"].items()}).rename(index=dict(zip(["7","14","30","60","91","182"], eda.TEN))).round(3)'),
    ("code", 'fig, _ = eda.calibration_errors(res); plt.show()'),
    ("code", 'fig, _ = eda.fit_examples(res); plt.show()'),
    ("code", 'feat = pd.read_parquet(ROOT/"data/processed/features_NIFTY.parquet").set_index("date")\nfig, st = eda.regime_paths(res, feat); plt.show(); st'),
    ("md", "## 5. Re-running the calibration (GPU, ~2.5 h per family on a T4)\n\n"
           "`python scripts/run_calibration.py --models MRSJ --device cuda:0 --steps 200` — or a 120-day smoke test with `--quick`."),
])

# ------------------------------------------------------------------ 04 generative
books["04_generative_models.ipynb"] = nb([
    ("md", "# 04 · Generative models: flow matching in parameter space vs grid baselines\n\n"
           "Benchmark run: `kaggle/k_generative` (`scripts/run_generative.py`). Trained weights: `models/` "
           "(exported by `scripts/train_export_models.py`)."),
    ("code", SETUP), ("code", TORCH),
    ("md", "## Benchmark table (5 seeds × 5,000 samples, against 1,197 complete training surfaces)"),
    ("code", 'res = eda.load_results(ROOT)\n'
             'rows = {k: {m: round(v[0], 3) for m, v in r.items() if isinstance(v, list) and m in '
             '("W1","SWD","MMD","Q01","Q99","W1_level","W1_skew","W1_term","W1_curvature","arb_all","arb_calendar_iv_naive")} '
             'for k, r in res["gen"].items() if isinstance(r, dict) and "W1" in r}\npd.DataFrame(rows).T'),
    ("code", 'fig, st = eda.generation_summary(res); plt.show()'),
    ("code", 'train = res["cal"]["MRSJ"]["dates"] < np.datetime64("2024-07-01")\nmkt = res["cal"]["MRSJ"]["iv_mkt"][train]\n'
             'mkt = mkt[np.all(np.isfinite(mkt),(1,2))]\nfig, _ = eda.quantile_smiles(res, mkt); plt.show()'),
    ("code", 'from IPython.display import Image\nImage(filename=str(ROOT/"paper/research_paper/figs/fig_shapes.png"), width=1000)'),
    ("md", "## Sampling from the trained MRS-J flow-matching model\n\n"
           "Every sample is a parameter vector of a martingale model, so every priced surface is free of static arbitrage."),
    ("code", 'if HAS_TORCH and (ROOT/"models/theta_CFM_MRSJ.pt").exists():\n'
             '    from niftyvol.training import load_model\n'
             '    from niftyvol.models import MRSJ, surface_iv, RDT\n'
             '    from niftyvol import arbitrage\n'
             '    cfm, cfg, st = load_model(ROOT/"models/theta_CFM_MRSJ.pt", device=DEV)\n'
             '    torch.manual_seed(0)\n'
             '    u = st["u"].inv(cfm.sample(500, device=DEV, steps=cfg["sample_steps"])).double().to(PRICE_DEV)   # sampled on the GPU\n'
             '    tenors = torch.tensor(cfg["tenor_days"], dtype=RDT)/365\n'
             '    k = (torch.tensor(cfg["x_grid"], dtype=RDT)[None]*torch.sqrt(tenors)[:,None]).to(PRICE_DEV)\n'
             '    with torch.no_grad():\n'
             '        ivs = surface_iv(MRSJ(tenors), u, k).cpu().numpy()   # float64 pricing on CPU\n'
             '    chk = arbitrage.summarise(arbitrage.check(ivs, np.array(cfg["tenor_days"]), np.array(cfg["x_grid"])))\n'
             '    print("pass rates:", {k_: round(v*100, 2) for k_, v in chk.items()})\n'
             '    plt.plot(cfg["x_grid"], ivs[:40, 2].T*100, color=eda.BLUE, alpha=0.3); plt.title("40 generated 1M smiles"); plt.show()\n'
             'else:\n    print("skipped (needs PyTorch and models/theta_CFM_MRSJ.pt)")'),
])

# ------------------------------------------------------------------ 05 risk
books["05_risk_backtest.ipynb"] = nb([
    ("md", "# 05 · Downstream value: one-day VaR / ES backtests of NIFTY option books\n\n"
           "Run: `kaggle/k_risk` (`scripts/run_risk.py` in `--part` and `--merge` modes; condition-noise scales selected "
           "on the validation window and stored in `results/risk/risk_sigma.json`)."),
    ("code", SETUP),
    ("code", 'res = eda.load_results(ROOT)\nR = res["risk"]\n'
             'print("test days", R["n_test_days"], "| scenario validity: theta", round(R["valid_rate_theta"]*100,1), '
             '"% theta+residual", round(R["valid_rate_theta_resid"]*100,1), "% grid", round(R["valid_rate_grid"]*100,1), "%")'),
    ("md", "## Condition-noise selection (validation window)"),
    ("code", 'sig = json.load(open(ROOT/"results/risk/risk_sigma.json"))\n'
             'pd.DataFrame({(k, s): v for k in sig for s, v in sig[k]["scores"].items()}).T.round(3)'),
    ("md", "## Backtest table"),
    ("code", 'rows = []\nfor b, v in R["books"].items():\n    for m, r in v.items():\n'
             '        x, y = r["0.99"], r["0.975"]\n'
             '        rows.append(dict(book=b, generator=m, exc99=100*x["exceed_rate"], kupiec99=x["kupiec_LR_p"][1], '
             'christ99=x["christoffersen_LR_p"][1], QL99=x["quantile_loss"], VaR99=x["mean_VaR"], exc975=100*y["exceed_rate"], '
             'kupiec975=y["kupiec_LR_p"][1], QL975=y["quantile_loss"]))\npd.DataFrame(rows).round(3)'),
    ("code", 'fig, _ = eda.risk_summary(res); plt.show()'),
    ("code", 'from IPython.display import Image\nImage(filename=str(ROOT/"paper/research_paper/figs/fig_risk.png"), width=1000)'),
    ("md", "## Earlier runs kept for transparency\n\n`results/archive/risk_v1_collapsed_no_condition_noise` — conditional flows without "
           "condition noise collapsed to near-deterministic scenarios (99% VaR exceedances 30–58%).  \n"
           "`results/archive/risk_v2_residual_bias` — structural scenarios marked against the market surface, which injects the "
           "calibration residual as a spurious move."),
])

# ------------------------------------------------------------------ 06 paper artefacts
books["06_paper_tables_and_figures.ipynb"] = nb([
    ("md", "# 06 · Regenerate every table and figure of the paper and of REPORT.md"),
    ("code", SETUP),
    ("code", 'import subprocess\nfor s in ["make_results.py", "build_paper_refs.py", "check_tex.py", "make_report_figures.py"]:\n'
             '    r = subprocess.run([sys.executable, str(ROOT/"scripts"/s)], capture_output=True, text=True)\n'
             '    print(f"== {s} (exit {r.returncode})"); print(r.stdout[-1200:])'),
    ("code", 'print(open(ROOT/"paper/research_paper/tab_gen.tex").read())'),
])

ap = argparse.ArgumentParser()
ap.add_argument("--execute", action="store_true")
a = ap.parse_args()
for name, book in books.items():
    path = NB / name
    nbf.write(book, path)
    if a.execute:
        from nbclient import NotebookClient
        c = NotebookClient(book, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(NB)}})
        c.execute()
        nbf.write(book, path)
    print("wrote", path.name)
