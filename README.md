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

The research paper (LaTeX + compiled [`main.pdf`](paper/research_paper/main.pdf), rewritten for Phase 2–3 with Exact Latent Flow Matching as the headline) is in [`paper/research_paper/`](paper/research_paper/), the preceding survey in [`paper/survey/`](paper/survey/), and the full analysis with figures and metrics in **[REPORT.md](REPORT.md)**.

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

## Phase 2 — exact decoders, Exact Latent Flow Matching, SPY benchmark (in progress)

Plan, decisions and full progress log: [`docs/IMPROVEMENT_PLAN.md`](docs/IMPROVEMENT_PLAN.md).

**New method — Exact Latent Flow Matching.** A VAE trained in surface space whose decoder is
MLP → parameters of a **mixture of global eSSVI surfaces** (Mingone 2022) → surface. Each eSSVI component is
free of static arbitrage for every parameter vector, and so is any convex mixture of their call-price surfaces
(a mixture of martingales). Every generated surface is therefore exactly arbitrage-free, with no penalty and
no rejection step. Flow matching (512 × 6 MLP) runs on the 6-dimensional latent.

| Exact decoder, calibration RMSE (vol pts) | NIFTY (test) | SPY (all days) |
|---|---|---|
| MRS-J (Phase 1) | 0.68 | — |
| global eSSVI | 0.49 | 1.22 |
| eSSVI × 2 mixture | **0.32** | 0.54 |
| eSSVI × 3 mixture | 0.32 (3rd component unused on the 6 × 9 grid) | **0.38** |

**SPY head-to-head against the official code of the survey's baselines** (free OptionsDX SPY 2020–2023,
1,008 days, cube built with the official Bajalica et al. constructor, 16 tenors × 32 K/S, identical metric
code in [`niftyvol/protocol.py`](niftyvol/protocol.py); 5 sampling seeds × 5,000 surfaces, vol points):

| SPY | W1 | SWD | Q99 | level | term | skew | curvature | discrete-valid |
|---|---|---|---|---|---|---|---|---|
| **Exact LFM, eSSVI × 3 (ours, unconditional)** | 0.095 | **0.153** | 2.23 | **0.168** | **0.254** | **0.063** | **0.085** | **100%** |
| Exact LFM, eSSVI × 2 (ours) | 0.151 | 0.357 | 1.48 | 0.36 | 0.76 | 0.26 | 0.25 | 100% |
| Bajalica et al. latent FM (official, unconditional) | 0.546 | 0.924 | 7.07 | 0.60 | 1.37 | 0.41 | 0.26 | 0% |
| Jin–Agarwal DDPM (official, conditioned on each real day) | **0.082** | 0.167 | **1.09** | 0.22 | 0.49 | 0.12 | 0.21 | 0% |
| Han et al. ASD (official, conditioned on 21 real days) | 0.331 | 0.486 | 5.01 | 0.65 | 0.66 | 0.32 | 0.18 | 0% |
| Han et al. ASD + LoRA arbitrage fine-tuning (17 of their 200 updates) | 0.405 | 0.548 | 6.77 | 0.70 | 0.89 | 0.32 | 0.16 | 0% |
| VolGAN raw (official, conditioned on the previous day) | 0.303 | 0.382 | 2.39 | 0.28 | 0.88 | 0.32 | 0.17 | 0% |
| VolGAN re-weighted by arbitrage penalty (official) | 0.624 | 0.592 | 5.89 | 0.72 | 1.35 | 0.42 | 0.17 | 0% |
| noise floor (perfect resampler) | 0.080 | 0.094 | 1.47 ± 1.27 | 0.13 | 0.13 | 0.06 | 0.04 | 16.6% (real cube) |

No baseline produces a single surface that passes the discrete static-arbitrage test. LoRA fine-tuning halves
ASD's arbitrage penalty (reward −0.69 → −0.39) but costs fidelity and still leaves every sample with butterfly
violations. Re-weighting VolGAN's samples by its own penalty also lowers fidelity without making any sample valid.

Reading these numbers correctly ([`scripts/spy_reference_eval.py`](scripts/spy_reference_eval.py), equal n = 2,000):

| SPY, n = 2,000 | W1 vs real | SWD vs real | SWD vs arbitrage-free reference | valid |
|---|---|---|---|---|
| **Exact LFM × 3 (ours)** | **0.154** | 0.200 | **0.252** | **100%** |
| persistence (real day t as the sample for t+1) | 0.201 | **0.199** | 0.298 | 15% |
| Jin–Agarwal DDPM | 0.187 | 0.235 | 0.305 | 0% |
| Han et al. ASD | 0.336 | 0.458 | 0.499 | 0% |
| Han et al. ASD + LoRA | 0.391 | 0.508 | 0.549 | 0% |

* **Only 16.6% of the real SPY cube is itself free of static arbitrage** (official constructor). 65% of the
  eSSVI × 2 projection error sits on slices that violate it, so an exact generator cannot, and should not,
  reproduce the real cube. The arbitrage-free reference is the eSSVI × 3 panel fit of the same history.
* **Conditional one-step generators score like copying yesterday's surface.** The unconditional exact model
  matches persistence against the real cube and beats every baseline against the arbitrage-free reference.
* **Q99 is at its noise floor for every method** (perfect resampler: NIFTY 3.94 ± 2.53, SPY 1.47 ± 1.27,
  [`results/noise_floors.json`](results/noise_floors.json)).

**NIFTY generation** (5 seeds × 5,000 surfaces):

| | W1 | SWD | level | term | skew | curvature | Q01 | arbitrage-free |
|---|---|---|---|---|---|---|---|---|
| **Exact LFM, eSSVI × 3 (ours)** | 0.128 | 0.174 | 0.152 | **0.165** | **0.050** | **0.038** | **0.183** | **100%** |
| Exact LFM, eSSVI × 2 (ours) | 0.148 | 0.188 | 0.166 | 0.208 | 0.048 | 0.040 | 0.196 | 100% |
| grid latent FM (best Phase 1 grid model) | **0.105** | **0.173** | **0.147** | 0.168 | 0.078 | 0.040 | 0.237 | 94.6–97.4% |
| MRS-J + flow matching (Phase 1) | 0.282 | 0.428 | 0.308 | 0.555 | 0.274 | 0.199 | 0.473 | 100% |
| noise floor | 0.103 | 0.114 | 0.128 | 0.097 | 0.024 | 0.012 | 0.038 | — |

**Robustness over training seeds** (3 independent trainings × 5 sampling seeds; mean ± s.d. over trainings):
NIFTY × 3 — W1 0.134 ± 0.005, SWD 0.178 ± 0.004, level 0.154, term 0.177, skew 0.049, curvature 0.036;
SPY × 3 — W1 0.103 ± 0.036, SWD 0.159 ± 0.024, level 0.182, term 0.234, skew 0.066, curvature 0.091; 100%
valid in every run. On SPY the SWD advantage over the DDPM (0.167, one training) is within training noise;
the term-structure, skew and curvature advantages (about 2×) are not.

**Ablation: mixture size M and latent size z** (one training, 5 sampling seeds; z = 6 is the main configuration,
fixed before these runs):

| | SPY recon | SPY W1 | SPY SWD | SPY term | SPY curvature | NIFTY W1 | NIFTY SWD | NIFTY curvature |
|---|---|---|---|---|---|---|---|---|
| M = 1, z = 6 | 1.31 | 0.339 | 0.948 | 1.315 | 0.844 | 0.163 | 0.261 | 0.186 |
| M = 2, z = 6 | 0.56 | 0.157 | 0.355 | 0.773 | 0.242 | 0.148 | 0.188 | 0.040 |
| M = 3, z = 4 | 0.35 | 0.081 | 0.144 | 0.177 | 0.083 | 0.107 | 0.166 | 0.038 |
| **M = 3, z = 6** | 0.30 | 0.095 | 0.153 | 0.254 | 0.085 | 0.128 | 0.174 | 0.038 |
| M = 3, z = 8 | 0.27 | 0.056 | 0.127 | 0.180 | 0.089 | 0.128 | 0.171 | 0.033 |

The mixture of martingales is what makes the decoder expressive: one eSSVI component cannot represent SPY
(SWD 0.95) and misses NIFTY curvature; two fix NIFTY; three fix SPY. The latent size matters far less;
differences between z = 4, 6, 8 are within the training-seed spread (SPY SWD ± 0.024).

## Phase 3 — risk backtest of NIFTY option books (results/risk_v2/)

One-day 99% / 97.5% VaR and ES of four option books on the 554 out-of-sample days of Phase 1
([`scripts/run_risk_v2.py`](scripts/run_risk_v2.py)). Every exact method's scenarios are 100% arbitrage-free.
Tests: Kupiec, Christoffersen, quantile loss, joint VaR/ES FZ0 loss, Diebold–Mariano, Model Confidence Set.

| 99% VaR exceedances (Kupiec p) | short 1M straddle | 1W risk reversal | 3M/1M calendar | tail-put seller | valid scenarios |
|---|---|---|---|---|---|
| Exact LFM (VAE latent state) | 0.72% (0.49) | 1.62% (0.18) | **0.00% (0.001)** | 1.62% (0.18) | 100% |
| eSSVI × 2 parameter state | **2.17% (0.02)** | 1.62% (0.18) | 1.44% (0.32) | **2.53% (0.002)** | 100% |
| equal-weight pool of the two (post hoc) | 1.26% (0.55) | 1.44% (0.32) | **0.18% (0.02)** | **2.17% (0.02)** | 100% |
| MRS-J θ-CFM (Phase 1) | 1.81% (0.09) | 1.44% (0.32) | **3.79% (0.000)** | 1.62% (0.18) | 100% |
| grid CFM, invalid scenarios kept (Phase 1) | 1.81% (0.09) | 1.62% (0.18) | 0.54% (0.23) | 1.44% (0.32) | 94.6–97.4% |
| filtered historical simulation | 0.90% (0.81) | 1.08% (0.85) | 0.36% (0.08) | 1.26% (0.55) | — |

* **No significant loss differences:** the 90% Model Confidence Set on FZ0 contains every method on every book,
  and Diebold–Mariano finds no significant difference between the exact pool and any Phase 1 method. Exactness
  costs nothing in VaR accuracy, but it does not improve it on its own.
* **The 3M/1M calendar spread is the hard book.** Decoding the realised daily VAE-latent moves gives a calendar
  P&L with s.d. 33 vs 20 in the market (correlation 0.29), so the latent state over-disperses it. The calibrated
  eSSVI path (s.d. 24, correlation 0.54) and MRS-J under-disperse it.
* Three runs are reported (run 1: latent-unit noise selection; run 2: surface-CRPS selection; run 3: wider
  noise grid + pool), archived in `results/risk_v2/run*` and `kaggle/notebooks/phase3_risk/`.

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
│   ├── eda.py                 EDA and result figures (used by notebooks and REPORT.md)
│   ├── protocol.py            Phase 2: Bajalica et al. protocol metrics, both arbitrage batteries, noise floors
│   ├── essvi.py               Phase 2: global eSSVI decoder (arbitrage-free for every parameter vector)
│   ├── mixture.py             Phase 2: mixture of martingales (convex mix of call-price surfaces)
│   └── exact_lfm.py           Phase 2: VAE with an exact eSSVI-mixture decoder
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
│   ├── stage_code.py          stage the package as a Kaggle dataset (Phase 1)
│   ├── stage_kaggle_repo.py   Phase 2: stage code + data + official baselines as one Kaggle dataset (+ stage id)
│   ├── calibrate_essvi.py     Phase 2: panel calibration of eSSVI / eSSVI mixtures (NIFTY or SPY)
│   ├── run_exact_lfm.py       Phase 2: Exact Latent Flow Matching (train, sample, evaluate)
│   ├── ablate_latent_fm.py    Phase 2: latent-sampler ablation on a frozen exact VAE
│   ├── run_generative_v2.py   Phase 2: CFM / VAE on decoder parameters
│   ├── spy_to_optionsdx_txt.py  SPY parquet → OptionsDX text files for the official cube constructor
│   ├── spy_reference_eval.py  SPY metrics vs the real cube and vs its arbitrage-free projection
│   ├── noise_floors.py        bootstrap noise floor of every metric
│   └── run_risk_v2.py         Phase 3: exact-latent risk scenarios, FZ0 / Diebold–Mariano / MCS tests
├── baselines/                 Phase 2: official baseline code run on the same SPY cube
│   ├── run_bajalica_lfm.py    Bajalica et al. IVS_AE + latent flow matching
│   ├── run_diffusion.py       Jin & Agarwal conditional DDPM
│   ├── run_asd.py             Han et al. Adapted Sequential Diffusion (+ LoRA arbitrage fine-tuning)
│   └── run_volgan.py          Vuletić & Cont VolGAN
├── tests/
│   ├── validate_pricer.py     hard validation gate for the COS engine
│   ├── diag_grad.py           autograd vs finite differences, block by block
│   └── adversarial_calendar.py  gradient search for calendar arbitrage in each family
├── notebooks/                 executed notebooks 01–06 (data, EDA, calibration, generation, risk, paper)
├── kaggle/                    kernel launchers + metadata used for every GPU run
│   ├── k_job/, k_job2/        Phase 2 generic GPU launchers (JOBS chains, one per T4)
│   ├── k_cpu/                 CPU + internet launcher for smoke tests
│   └── notebooks/<milestone>/ the exact Kaggle kernel versions behind each pushed milestone, with run logs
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
**Phase 2 workflow.** One private dataset mirrors the workspace, and the generic launchers run command chains:
```bash
python scripts/stage_kaggle_repo.py                       # → kaggle/repo_ds, prints a stage id
cd kaggle/repo_ds && kaggle datasets version -p . -m "stage <id>" --dir-mode zip && cd ../..
# wait until `kaggle datasets list --mine` shows the new lastUpdated, then set STAGE = "<id>" and
# JOBS = [[...chain on GPU 0...], [...chain on GPU 1...]] in kaggle/k_job/run.py
kaggle kernels push -p kaggle/k_job
kaggle kernels output viraj24092005/niftyvol-job -p kaggle/out_job    # results_out/ mirrors results/
```
The launcher aborts if the mounted dataset is not the staged one. Kaggle reports a new version as ready
before it can be mounted, and this lost two runs. The kernel versions and logs behind each milestone are
archived in [`kaggle/notebooks/`](kaggle/notebooks/):

| Milestone | Kernel | What ran |
|---|---|---|
| phase2b_baselines | `niftyvol-job_exactlfm-complete_ddpm` | Exact LFM NIFTY (complete days, flow 512×6); Exact LFM SPY (flow 512×6); Jin–Agarwal DDPM |
| phase2b_baselines | `niftyvol-job2_volgan` | VolGAN launcher (that version mounted a stale dataset and did not run; rerun queued) |
| phase2b_baselines | `niftyvol-cpu_asd-smoke` | CPU smoke test of the Han et al. ASD wrapper |
| phase2b_baselines | `niftyvol-job2_asd-base` | Han et al. ASD base (both chains); VolGAN (failed: SciPy API), ASD LoRA (out of memory) |
| phase2c_essvix3 | `niftyvol-job_essvix3` | eSSVI × 3 calibration + Exact LFM, SPY and NIFTY |
| phase2c_essvix3 | `niftyvol-job_trainseeds` | Exact LFM × 3, training seeds 1 and 2, SPY and NIFTY |
| phase2c_essvix3 | `niftyvol-job2_volgan-lora-oom` | VolGAN and ASD LoRA out of memory (fixed: diagnostics leak, KL chunking) |
| phase3_risk | `niftyvol-job2_risk-run1_volgan_asd-lora` | Phase 3 risk run 1 (latent state, latent-CRPS noise selection); VolGAN; ASD + LoRA |
| phase3_risk | `niftyvol-job2_risk-run2` | Phase 3 risk run 2 (latent and eSSVI θ states, surface-CRPS selection, noise grid 0–1) |
| phase3_ablations | `niftyvol-job_ablations` | Exact LFM ablations M ∈ {1, 3}, z ∈ {4, 8}, SPY and NIFTY |
| phase3_risk | `niftyvol-job2_risk-run3` | Phase 3 risk run 3 (noise grid 0–3, pooled exact generator) |
| paper_v2 | `niftyvol-cpu_latex` | compile of the rewritten paper (TeX Live on a Kaggle CPU kernel; LaTeX log included) |
| phase3_risk | `niftyvol-cpu_risk-v2-smoke` | CPU smoke test of the Phase 3 risk script |

Each script also runs on any CUDA machine: `python scripts/run_calibration.py --models MRSJ --device cuda:0 --steps 200` (paths are discovered with a glob, so adapt `find()` if your data are not under `/kaggle/input`).

### 4. Tables, figures, notebooks, report
```bash
python scripts/make_results.py            # Phase 1 paper figures (calibration)
python scripts/make_results_v2.py         # Phase 2-3 paper tables + figures (SPY, NIFTY, ablation, risk)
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
