# Arbitrage-Free Generative Modelling of NIFTY Implied Volatility Surfaces

**Final Year Project — Department of Computer Engineering, VJTI Mumbai**

This project builds a generator of **implied volatility surfaces (IVS) for NIFTY index options** whose every output is **free of static arbitrage by construction**. It extends *Ning, Jaimungal, Zhang & Bergeron (2023), "Arbitrage-Free Implied Volatility Surface Generation with Variational Autoencoders"* ([paper](https://arxiv.org/abs/2108.04941), [code](https://github.com/BrianNingUT/ArbFreeIV-VAE)) in five directions:

| # | Contribution | Where |
|---|---|---|
| 1 | First generative IVS dataset and study for **NSE NIFTY options** (1,909 days, 2019–2026, official bhavcopies) with an input static-arbitrage audit | `scripts/download_nse.py`, `niftyvol/surface.py`, `data/` |
| 2 | Proof and demonstration that the original model's per-maturity normalisation **admits calendar arbitrage**, and a new **true-martingale family, MRS-J** (Markov-modulated jump diffusion), that excludes all static arbitrage for every parameter vector | `niftyvol/models.py`, `tests/adversarial_calendar.py` |
| 3 | **Panel calibration** of the whole 1,900-day history in one GPU optimisation with a batched, differentiable **COS pricer** | `niftyvol/calibrate.py`, `scripts/run_calibration.py` |
| 4 | **Conditional flow matching in parameter space** instead of a VAE, benchmarked against VAE and three grid-based generators on one protocol | `niftyvol/generative.py`, `scripts/run_generative.py` |
| 5 | **Downstream VaR/ES backtests** of NIFTY option books: does exact validity change risk numbers? | `scripts/run_risk.py` |

A research paper draft (LaTeX) is in [`paper/research_paper/`](paper/research_paper/), the preceding survey in [`paper/survey/`](paper/survey/), and the full analysis with figures and metrics in **[REPORT.md](REPORT.md)**.

---

## Headline results

| | Result |
|---|---|
| Data | 1,909 trading days · 689,329 traded OTM quotes · 14,823 expiry slices · 1-month ATM IV vs India VIX correlation **0.986** |
| Input audit | **85%** of raw expiry slices and **6.6%** of smoothed market surfaces violate a discrete static no-arbitrage condition |
| Pricer | Matches Black–Scholes to 2e-16, Merton to 1.6e-6, 400k-path Monte Carlo within 1.7 s.e., the original repository's pricer to **5.5e-11** |
| Calibration (out of sample) | **MRS-J 0.68** vs NJZB (Ning et al.) 0.71 vol-pt RMSE, with 34 instead of 54 parameters; better at 1W/2W/1M |
| Calendar arbitrage | Found in NJZB by adversarial search (66% of starts) and on 2 real calibrated days; **never** in MRS-J |
| Regime variable | MRS-J stress-state probability correlates **0.87** with India VIX (not used in calibration) |
| Generation | MRS-J + flow matching: **100% arbitrage-free**, W1 0.28 / Q99 4.3 vol pts vs 0.99 / 17.9 for the VAE; best grid generator 0.10 / 2.7 but **2.6–5.4% invalid** |
| Risk (554 test days) | Structural generator gives the lowest 99% quantile loss for short-vol books; **discarding invalid grid scenarios fails the Kupiec test**; calendar-spread risk under-covered (known limitation) |

---

## Architecture

```mermaid
flowchart LR
    subgraph DATA["1 · Data (CPU, local)"]
        A["NSE archives<br/>F&O bhavcopy (legacy + UDiFF)<br/>index closes, India VIX"] -->|download_nse.py| B["data/raw<br/>unified parquet"]
        B -->|surface.py| C["OTM quotes → forward & discount<br/>→ Black-76 IV (bisection)"]
        C --> D["per-expiry raw-SVI<br/>(Durrleman penalty)"]
        D --> E["6 × 9 grid<br/>tenor × x = log(K/F)/√τ"]
        E -->|arbitrage.py| F["input audit"]
    end
    subgraph MODEL["2 · Structural models (GPU)"]
        G["θ ∈ ℝ^D (unconstrained)"] -->|unpack| H["MRS-J / NJZB parameters"]
        H -->|"char. function<br/>(matrix exponentials)"| I["COS pricer<br/>adaptive N"]
        I -->|"implicit-diff IV"| J["model IV surface"]
    end
    subgraph CAL["3 · Panel calibration"]
        E --> K["min Σ_t fit(θ_t) + γ Σ ||θ_t − θ_{t−1}||²<br/>all days jointly, Adam"]
        J --> K
        K --> L["θ history (1,900 × D)"]
    end
    subgraph GEN["4 · Density models"]
        L --> M["θ-VAE (Ning et al.)"]
        L --> N["θ-CFM (flow matching)"]
        E --> O["grid baselines:<br/>penalised VAE, latent FM, grid FM"]
    end
    subgraph EVAL["5 · Evaluation"]
        N -->|price every sample| P["metrics: W1, SWD, MMD,<br/>quantiles, shape factors"]
        M --> P
        O --> P
        P --> Q["static-arbitrage battery"]
        L --> R["conditional θ-CFM → next-day scenarios"]
        R --> S["VaR/ES backtests<br/>Kupiec, Christoffersen"]
    end
```

**Why it is arbitrage-free.** The generator never outputs a surface; it outputs the parameters of a model in which the discounted price is a true martingale. Every state of MRS-J has a compensated Lévy exponent (ψ(−i) = 0), so E[e^{X_T} | regime] = 1 and call prices are expectations of convex payoffs under a martingale measure — convex in strike, bounded, and non-decreasing in maturity (Proposition 1 in the paper). Any vector in ℝ^D maps to admissible parameters (softmax, exponentials, ordered cumulative sums), so a density model on ℝ^D cannot leave the valid set.

### Repository map

```
FYP/
├── README.md                  ← you are here
├── REPORT.md                  ← EDA, figures and all result metrics
├── requirements.txt
├── niftyvol/                  ← Python package
│   ├── black.py               Black-76 prices and robust (bisection) implied vols, numpy
│   ├── surface.py             quotes → forwards → IV → SVI slices → fixed grid
│   ├── arbitrage.py           discrete static no-arbitrage battery (+ literature variants)
│   ├── models.py              MRS-J and NJZB characteristic functions, batched COS pricer, torch IV
│   ├── calibrate.py           multistart initialisation and panel calibration
│   ├── generative.py          VAE, (conditional) flow matching, differentiable arbitrage penalties
│   ├── training.py            training loops, model save / load
│   ├── metrics.py             W1, sliced W, MMD, quantile surfaces, shape factors
│   └── eda.py                 EDA and result figures (used by notebooks and REPORT.md)
├── scripts/
│   ├── download_nse.py        NSE archives → data/raw            (local, ~30 min)
│   ├── build_surfaces.py      data/raw → data/processed           (local, ~10 min, 8 processes)
│   ├── data_audit.py          statistics, input audit, conditioning features
│   ├── run_calibration.py     GPU: calibrate MRS-J and NJZB      (Kaggle, ~2.5 h / family / T4)
│   ├── run_generative.py      GPU: unconditional benchmark        (Kaggle, ~1 h)
│   ├── run_risk.py            GPU: conditional scenarios + VaR    (Kaggle, ~1 h on 2 × T4)
│   ├── train_export_models.py GPU: retrain and export all density models → models/
│   ├── verify_models.py       load every exported model, sample it, re-check fidelity and validity
│   ├── make_results.py        paper tables + figures from results/
│   ├── make_report_figures.py REPORT.md figures + results/report_stats.json
│   ├── figures_data.py        dataset figures
│   ├── build_notebooks.py     (re)generate and execute notebooks/
│   ├── build_paper_refs.py    bibliography of the paper from the survey's
│   ├── check_tex.py           static consistency check of the LaTeX sources
│   └── stage_code.py          stage the package as a Kaggle dataset
├── tests/
│   ├── validate_pricer.py     hard validation gate for the COS engine
│   ├── diag_grad.py           autograd vs finite differences, block by block
│   └── adversarial_calendar.py  gradient search for calendar arbitrage in each family
├── notebooks/                 executed notebooks 01–06 (data, EDA, calibration, generation, risk, paper)
├── kaggle/                    kernel launchers + metadata used for every GPU run
├── data/
│   ├── raw/                   NIFTY option/future rows per year (unified schema) + index closes
│   ├── processed/             quotes, forwards, SVI slices, grid surfaces, features, audit
│   └── logs/
├── models/                    exported weights (.pt) + manifest.json
├── results/                   every experiment output (json / npz / logs), incl. archived failed runs
├── figures/                   dataset figures and figures/report/ for REPORT.md
├── paper/
│   ├── research_paper/        LaTeX of the research paper (IJCSE two-column template)
│   └── survey/                LaTeX of the survey paper
├── reference/                 unmodified pricer of the original repository (used as a test oracle) + its licence
└── docs/                      project document, reference list
```

---

## Models

| Name | What it is | Parameters |
|---|---|---|
| **MRS-J** (proposed) | 3-state Markov-modulated Merton jump diffusion; birth–death generator; ordered state vols per tenor segment; state jump intensities × segment multipliers; common Gaussian jump; every state compensated → true martingale | 34 |
| **NJZB** (baseline, Ning et al.) | 3-state regime-switching diffusion with state drifts, circulant generator, per-maturity normalisation (as in the original code) | 54 |
| θ-VAE | MLP β-VAE on standardised θ (Ning et al.'s density model) | latent 8 / 15, 0.29 M weights |
| **θ-CFM** (proposed) | flow matching on standardised θ, residual MLP velocity field (256 × 4), EMA, 64 Heun steps | 0.88 M weights |
| Grid VAE + penalty | VAE on the 54-node grid with butterfly / calendar / call-spread penalties | latent 6 |
| Latent FM | flow matching on the latent of the penalised VAE (Bajalica et al. 2026) | — |
| Grid FM | flow matching directly on the grid, no penalty | — |
| Conditional θ-CFM / grid-CFM | next-day (return, Δθ) or (return, Δsurface) given today's state and (return, RV5, RV22, VIX); condition noise chosen on a validation window | — |

Exported weights live in [`models/`](models/) with a `manifest.json`. Load and sample:

```python
import torch, numpy as np
from niftyvol.training import load_model
from niftyvol.models import MRSJ, surface_iv, RDT

dev = "cuda" if torch.cuda.is_available() else "cpu"
cfm, cfg, st = load_model("models/theta_CFM_MRSJ.pt", device=dev)          # network on the GPU
with torch.no_grad():
    u = st["u"].inv(cfm.sample(1000, steps=cfg["sample_steps"], device=dev)).double().cpu()
    tenors = torch.tensor(cfg["tenor_days"], dtype=RDT) / 365
    k = torch.tensor(cfg["x_grid"], dtype=RDT)[None] * torch.sqrt(tenors)[:, None]
    iv = surface_iv(MRSJ(tenors), u, k)       # (1000, 6, 9) implied vols, all arbitrage-free
```

**Where to run what.** The neural networks run on the GPU. The COS pricer works in complex128, and
consumer GPUs execute FP64 at 1/64 of their FP32 rate: on the development laptop (RTX 3050 6 GB)
pricing 2,000 surfaces took 94 s on the GPU versus 25 s on the CPU, so the pricer is run on the CPU there.
On data-centre GPUs with full-rate FP64 (Kaggle P100, A100, H100) run both on the GPU; the calibration
in `results/` ran on Kaggle Tesla T4s.

---

## Reproducing the project

### 1. Environment
```bash
python -m venv venv && venv\Scripts\activate        # Windows (source venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```
On the development machine Windows Smart App Control blocked unsigned DLLs of pandas 3.x (hence `pandas<3`), which is worth knowing if an import fails with *"An Application Control policy has blocked this file"*.

### 2. Data (CPU)
```bash
python scripts/download_nse.py --start 2019-01-01 --end 2026-09-25   # official NSE archives
python scripts/build_surfaces.py --symbol NIFTY
python scripts/data_audit.py
```
The processed data are already committed, so this step is optional.

### 3. GPU experiments
All GPU work was run on **Kaggle** (2 × Tesla T4) with the launchers in [`kaggle/`](kaggle/):

| Step | Launcher | Script | Time |
|---|---|---|---|
| Pricer validation | `kaggle/k_validate` | `tests/validate_pricer.py` | 5 min |
| Gradient check / adversarial search | `kaggle/k_diag` | `tests/diag_grad.py`, `tests/adversarial_calendar.py` | 5–10 min |
| Panel calibration | `kaggle/k_calibrate` | `scripts/run_calibration.py` (one family per GPU) | 2.5 h |
| Unconditional benchmark | `kaggle/k_generative` | `scripts/run_generative.py` | 1 h |
| Risk backtest | `kaggle/k_risk` | `scripts/run_risk.py` (`--select`, 2 × `--part`, `--merge`) | 1 h |
| Export trained models | `kaggle/k_export` | `scripts/train_export_models.py` | 20 min |

```bash
python scripts/stage_code.py                                   # package → kaggle/code_ds
cd kaggle/code_ds && kaggle datasets version -p . -m "update" --dir-mode zip && cd ../..
kaggle kernels push -p kaggle/k_calibrate                      # then k_generative, k_risk, k_export
```
Each script also runs on any CUDA machine: `python scripts/run_calibration.py --models MRSJ --device cuda:0 --steps 200` (paths are discovered with a glob, so adapt `find()` if your data are not under `/kaggle/input`).

### 4. Tables, figures, notebooks, report
```bash
python scripts/make_results.py            # paper tables + figures
python scripts/make_report_figures.py     # REPORT.md figures + results/report_stats.json
python scripts/build_notebooks.py --execute
python scripts/check_tex.py               # LaTeX consistency (refs, figures, citations)
```
Compile `paper/research_paper/main.tex` with pdfLaTeX (e.g. upload the folder to Overleaf).

---

## Conventions

* τ in calendar days / 365; NIFTY options are European, cash-settled, expire at 15:30 IST.
* Only contracts that traded on the day are used (bhavcopy closes of untraded contracts are stale).
* Forward per expiry: weighted median of K + (C − P)/D over near-ATM pairs. Discount factor from a money-market proxy — regressing C − P on K is biased on NSE closes (non-synchronous trades imply r ≈ 9% ± 3%).
* Grid: tenors 7, 14, 30, 60, 91, 182 days; x = log(K/F)/√τ ∈ {−0.40, −0.30, −0.22, −0.15, −0.08, 0, 0.06, 0.12, 0.18}.
* Train 2019-01-01 → 2024-06-30; test 2024-07-01 → 2026-09-25 (chronological). Hyperparameters that needed tuning (condition noise) were chosen on the last 20% of the training period.

## Data licence

The raw data are published by the National Stock Exchange of India. Check NSE's terms of use before redistributing `data/raw` or `data/processed` publicly; everything else in this repository is original work, except `reference/ctmc.py`, which is reproduced unmodified from the original ArbFreeIV-VAE repository under its licence (`reference/LICENSE_ArbFreeIV-VAE`).

## Citation of the base work

```
B. X. Ning, S. Jaimungal, X. Zhang, M. Bergeron. Arbitrage-free implied volatility surface generation
with variational autoencoders. SIAM Journal on Financial Mathematics 14(4):1004–1027, 2023.
```
