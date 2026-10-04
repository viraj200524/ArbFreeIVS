# Improvement Plan — from "valid but behind on fidelity" to state of the art

*Prepared 4 Oct 2026 after a literature and technology review (sources at the end). The goal is a
paper whose central claim survives review: **an exactly arbitrage-free generator that matches or
beats the published baselines on their own protocol, and beats them downstream.***

---

## 0. Executive summary

**Where we are.** Exact validity (100%), the calendar flaw in Ning et al., and flow matching ≫ VAE are
solid. We are behind the best grid generator on distributional fidelity (SWD 0.43 vs 0.17 vol pts,
MMD 5.7 vs 0.3 ×10⁻³), the calibration error is 0.68 vol pts (1.5–2× the input SVI error), the model
under-covers calendar-spread risk, and no result carries a significance test. Every reported baseline
is our re-implementation on NIFTY, so no number is comparable to a published one.

**Diagnosis.** One root cause explains most of the gap: the **projection floor** — the 3-regime MRS-J
family cannot represent the market surfaces closely enough (calibrated MRS-J surfaces already have
SWD 0.29 before any generative model is involved), and its single regime process couples all tenors.
A better density model cannot fix this; a more expressive *exact* decoder can.

**Plan in one line.** Raise the projection floor with three exact-by-construction decoders (MRS-J v2,
a mixture-of-martingales layer, and a globally parameterised eSSVI surface), upgrade the generator
(OT-coupled, history-conditioned flow matching), and re-run everything on **the published protocol
of Bajalica et al. on SPX with their own code**, in addition to NIFTY, with significance tests.

**Headline targets.**

| | Best published baseline | Target |
|---|---|---|
| Static-arbitrage compliance (SPX, Bajalica protocol) | 90.8% (latent FM) | **100%**, by theorem |
| Global W1 / SWD / Q99 (same protocol) | 0.00283 / 0.00697 / 1.56 pp (latent FM) | ≤ 0.0028 / ≤ 0.0070 / ≤ 1.56 pp, CI overlapping or better |
| NIFTY calibration RMSE (test) | 0.71 vol pts (Ning et al. family, ours) | ≤ 0.45 vol pts |
| NIFTY fidelity vs best grid generator | SWD 0.17 | within the bootstrap noise floor |
| 99% VaR backtest, 4 NIFTY books | grid / FHS pass 3–4 books | **4/4 pass Kupiec + Christoffersen**, lower FZ0/quantile loss (DM p < 0.05) on ≥ 3 |
| Hedging (VolGAN / Han et al. protocol) | AD-Seq-Vol std 10.55, 1% VaR 21.33 (SPX, their split) | beat their code run on our split |

---

## 1. Gap analysis (current numbers)

| Gap | Evidence | Root cause | Fixed by |
|---|---|---|---|
| Fidelity below grid models | SWD 0.43 vs 0.17; MMD 5.7 vs 0.3 (×10⁻³) | projection floor (calibrated MRS-J SWD 0.29) | WS1, WS3 |
| Curvature bias | W1 curvature 0.20 vs 0.04 | 3 Gaussian-jump regimes give too little convexity at the wings | WS1 |
| Calibration error 0.68 | 1.5–2× SVI error; crisis days up to 2.5 | expressiveness + 200 Adam steps (still decreasing) | WS1, WS2 |
| Calendar-spread risk under-covered (3.8%) | Kupiec p < 0.001 | one regime/jump process drives all tenors; one-day conditioning | WS1 (tenor-specific factors), WS3 (history conditioning) |
| No significance tests | W1 noise floor 0.108 ± 0.067 | — | WS5 |
| Numbers not comparable with literature | different market, grid, test | — | WS4 (SPX replication with official code) |
| Raw-data contamination 85% | asynchronous closes | data source | WS6 (synchronous snapshots) |
| 0–2-day expiries excluded | 56–81% of volume | grid design | WS6 (extension) |

---

## 2. What the literature offers (Sep–Oct 2026 review)

| Finding | Source | How we use it |
|---|---|---|
| Newest SOTA on fidelity: latent FM, 90.8% compliance, W1 0.00283, SWD 0.00697, Q99 1.56 pp on SPX 2020–23 (OptionsDX), 32 × 16 grid | Bajalica et al., arXiv:2608.00616 | primary benchmark; **official code** `DusBaja/ivs_path_generation` (expects OptionsDX SPX) |
| Temporal latent FM and Schrödinger-bridge path generators | same repository | path-generation baseline for WS3 |
| Diffusion with post-training arbitrage penalties ("nearly zero" violations) and a hedging benchmark: AD-Seq-Vol std 10.55, 1% VaR 21.33 vs VolGAN 32.98 / 50.79 | Han, Zhang, Torres, Acero, Xu, arXiv:2609.13402; code `yinbinhan/volatility-surface-simulation` | downstream hedging protocol and baseline (WS5) |
| Multi-step latent diffusion of surface trajectories | Buchegger & Gonon, arXiv:2608.22478 | multi-step forecasting comparison (optional) |
| Admissible latent sets via zero-margin level sets | Wang, Liu & Vuik, arXiv:2609.00332 | related work: still M1/M2, certifies latent regions, not exact by construction |
| VolGAN official code | `milenavuletic/VolGAN` | baseline (WS4) |
| Conditional DDPM with SNR-weighted penalty, official code | Jin & Agarwal, `Austinjinc/diffusion-paper-code` | baseline (WS4) |
| **Global arbitrage-free eSSVI parameterisation** (every parameter vector valid, butterfly + calendar) | Mingone, arXiv:2204.00312; Hendriks & Martini (eSSVI); Corbetta et al. | new exact decoder (WS1-c) |
| Mixtures of densities preserve no-arbitrage (used for *interpolation*) | arXiv:2606.12717 (Jun 2026); Brigo–Mercurio | our mixture-of-martingales *generator* (WS1-b) is new — no generative use found |
| Lifted Heston: multi-factor Markovian rough-vol, affine, CF via Riccati ODE, 20× faster than rough Heston | Abi Jaber (2019) | regime-switching SV extension (WS1-d, stretch) |
| Minibatch-OT couplings straighten flows, reduce variance; GP / data-dependent priors for time series | Pooladian et al. (ICML 2023); TSFlow (Kollovieh et al., ICLR 2025) | OT-CFM and history-conditioned CFM (WS3) |
| Synchronous NIFTY option-chain data (6.8 GB, Oct 2024 – Mar 2026, OHLC/OI/Greeks) | Kaggle `pariminikhil/nifty-option-chain-3-oct-24-to-24-mar-26` | quantify and reduce asynchronicity contamination (WS6) |
| SPX/SPY OptionsDX-derived EOD chains | Kaggle `shubhamcodez/s-and-p-500-daily-options-data-2010-2023` (228 MB, OptionsDX-like 32 columns — coverage to be verified), `dudesurfin/spy-options-eod-volatility-surface-2010-2023` | SPX replication (WS4); fallback: OptionsDX purchase |

No published work combines (i) exact validity by construction, (ii) a modern density model, (iii)
same-protocol parity with the latent-FM state of the art, and (iv) a downstream study. That is the
contribution to aim for.

---

## 3. Workstreams

### WS1 — Expressive *exact* decoders (the main lever)

All three decoders keep the guarantee: every parameter vector maps to a surface free of static
arbitrage on the continuum, not just on the grid.

**WS1-a · MRS-J v2** (`niftyvol/models.py`)
* 4 regimes (calm / normal / stressed / crash) with a birth–death generator and a per-segment rate scale.
* State-specific jump distributions (two jump sizes: frequent small and rare crash jumps).
* Per-segment jump-mean shift and intensity multiplier → tenor-specific skew, which decouples the tenors
  (targets the calendar-spread failure).
* Still compensated per state → Proposition 1 holds unchanged. ≈ 50 parameters.

**WS1-b · Mixture of martingales (MoM)** — new, small and provable.
* Surface = Σ_m w_m C_m(K,T) with w on the simplex and each C_m an MRS-J v2 surface with the same forward.
* *Proposition 3.* Bounds, call-spread, butterfly and calendar conditions are linear inequalities in C;
  convex combinations preserve them, and Σ w_m C_m is the price under the mixture of martingale laws.
  So MoM is exact for every (w, θ_1…θ_M).
* M = 2–3 components; mixture weights move day to day (a "regime of regimes"). Dimension ≈ 100–150,
  which is easy for flow matching.
* Expected effect: lower projection floor, especially curvature and term-structure shape.

**WS1-c · Exact eSSVI decoder** (`niftyvol/essvi.py`)
* Globally parameterised eSSVI (Mingone 2022): unconstrained u ↦ (θ_i, ρ_i, ψ_i) per tenor satisfying
  Hendriks–Martini calendar conditions and Gatheral–Jacquier butterfly conditions on the continuum.
* ~3 parameters per tenor (18 on our grid, 48 on the SPX 16-tenor grid); pricing in closed form, so no
  COS cost.
* Role: the high-fidelity exact decoder (descriptive, not dynamic). MRS-J/MoM stays the interpretable,
  dynamic decoder. Report both: this turns the paper into "exact generation: dynamic vs descriptive decoders".
* Caveat to state: our NIFTY grid is SVI-built, which flatters SVI-family decoders, so also calibrate and
  score against **raw traded quotes** (WS2).

**WS1-d · Regime-switching lifted-Heston / Bates (stretch).** Stochastic volatility inside each regime,
with the CF from a coupled matrix Riccati ODE (RK4 in torch, differentiable). Better skew term-structure
decay. Only if WS1-a/b leave a short-tenor gap.

*Success criteria:* NIFTY test RMSE ≤ 0.45 vol pts (MRS-J v2 or MoM), ≤ 0.35 (eSSVI); calibrated
projection-floor SWD ≤ 0.15; curvature W1 ≤ 0.08.

### WS2 — Calibration

* **Quote-level objective**: vega- and liquidity-weighted error on the traded quotes of each expiry, not
  only on the SVI grid. This removes extrapolation artefacts and gives an honest fit number.
* 400 Adam steps + L-BFGS polish; γ ablation {1e-4, 1e-3, 1e-2}; multistart per component for MoM.
* **Amortised calibration (survey D2)**: encoder surface → u trained on synthetic pairs, then fine-tuned
  through the differentiable pricer; used as initialisation and as a millisecond calibrator. Report speed
  and accuracy against the panel optimiser.
* Identifiability diagnostics: parameter-path roughness and bootstrap re-calibration spread.

### WS3 — Generative model upgrades

* **OT-CFM** (minibatch optimal-transport coupling): straighter paths, lower-variance loss, better tails.
* **PCA-whitened parameter space**, larger velocity field (4–6 residual blocks, width 384), EMA,
  64–128 Heun steps, sampling-temperature study for Q01/Q99.
* **History-conditioned CFM** for scenarios: condition on the last 21 days of (u, return, RV, VIX) through
  a small temporal encoder (GRU/Transformer), following AD-Seq-Vol and temporal latent FM; keep the
  validation-selected condition noise.
* **Dynamics on Θ (survey D8)**: 30-step trajectories generated autoregressively in parameter space —
  every trajectory is arbitrage-free at every date. Compare with Buchegger & Gonon and temporal LFM.

*Success:* NIFTY SWD and MMD within the bootstrap noise band of the best grid model; Q99 ≤ 2.7 vol pts;
calendar-spread book passes the backtest.

### WS4 — Same-protocol benchmarks with official code

1. **SPX replication (gate G1).** Build the Bajalica cube exactly (32 × 16, K/S ∈ [0.8, 1.2], 7–365 days,
   SVI per date, total-variance interpolation, cumulative-max calendar correction) from OptionsDX SPX
   2020–2023 using their preprocessing code; run their latent-FM code and reproduce their table within
   ± 2 s.d. before scoring anything of ours.
2. Run **official** VolGAN, Jin–Agarwal diffusion and Han et al. AD-Seq-Vol code on SPX and NIFTY.
3. Score our decoders + OT-CFM on both markets with their metric code **and** ours (both batteries:
   their IV-calendar test and the correct total-variance test).

### WS5 — Evaluation rigour and downstream value

* Bootstrap confidence intervals for every metric; report the perfect-generator noise floor.
* VaR/ES: joint **FZ0 loss** (Fissler–Ziegel; Patton, Ziegel & Chen 2019), Diebold–Mariano tests,
  **Model Confidence Set** (Hansen et al. 2011), Acerbi–Székely ES backtest; plus Kupiec and Christoffersen.
* **Hedging benchmark** (VolGAN / Han et al.): scenario-based minimum-variance delta-vega hedge of a 1M
  ATM option; compare tracking-error s.d. and 5/2.5/1% VaR with their code on the same split.
* Stress-scenario study (unique to exact decoders): push the stress-regime probability or jump intensity
  beyond the historical range and show every surface stays valid and interpretable.

### WS6 — Data upgrades (NIFTY)

* **Synchronous snapshots** from the minute-level chain dataset (Oct 2024 – Mar 2026): rebuild those
  surfaces at 15:25 IST, measure the drop in raw contamination (85% → ?), and test sensitivity of all
  results on that window.
* **Ultra-short tenors**: add 2- and 4-day nodes as an extension experiment (jump-dominated, where MRS-J
  should beat diffusions), addressing the 0DTE gap the survey highlights.
* Effective-spread proxy from intraday high–low to express calibration error in spread units.

### WS7 — Ablations (what reviewers will ask)

Regimes K ∈ {2, 3, 4, 5}; mixture size M ∈ {1, 2, 3}; γ; calibration steps; CFM vs OT-CFM vs VAE;
condition noise; history length; COS N; NJZB vs MRS-J at equal parameter count.

---

## 4. Phased schedule with gates

| Phase | Content | Output | Gate |
|---|---|---|---|
| **P0** (days 1–4) | Acquire and inspect SPX data; build SPX cube; run Bajalica code; set up official baselines | reproduced published table | **G1:** our reproduction within ± 2 s.d. of their numbers — otherwise fix preprocessing before going on |
| **P1** (days 3–10) | WS1-a/b/c implementation + pricer validation (BS/Merton/MC/martingale/mixture proposition tests) + quote-level calibration on NIFTY and SPX | calibration tables | **G2:** NIFTY test RMSE ≤ 0.45 for at least one exact decoder |
| **P2** (days 8–14) | WS3 generators on all decoders; full metric suite with CIs on both markets | generation tables | **G3:** 100% valid and fidelity within the noise band of the best grid model on SPX |
| **P3** (days 12–18) | WS3 history conditioning, WS5 risk + hedging, stress scenarios | downstream tables | **G4:** 4/4 books pass; DM-significant QL/FZ0 gains |
| **P4** (days 16–22) | WS6 data upgrades, WS7 ablations, amortised calibration | ablation tables | — |
| **P5** (days 20–28) | Paper rewrite, reproducibility package, arXiv | submission | — |

If **G2 fails** for MRS-J v2/MoM, the eSSVI decoder still carries the fidelity claim, and MRS-J remains the
interpretable/dynamic contribution. If **G3 fails** on fidelity, the paper's claim becomes "exact
validity at small, quantified fidelity cost, with downstream gains" — still publishable, stated honestly.

---

## 5. Compute plan

| Job | Precision | Where |
|---|---|---|
| Training and sampling all networks (VAE, CFM, encoders, baselines) | FP32 | **Kaggle 2 × T4** (user decision 4 Oct: no training on the local GPU) |
| COS pricing of samples | complex128 | Kaggle T4 |
| Panel calibrations (MRS-J v2, eSSVI mixtures; sweeps) | FP64 | Kaggle T4 (two in parallel) |
| Official baselines (LFM, VolGAN, Jin–Agarwal DDPM, Han et al. ASD) | FP32 | Kaggle T4 (`kaggle/k_job`, `k_job2`) |
| Smoke tests of new code | — | Kaggle CPU kernel (`kaggle/k_cpu`, internet on) |
| Evaluation of saved samples, tests, tables, figures | numpy | local CPU (venv `viraj`) |

---

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| SPX data on Kaggle incomplete or not OptionsDX | inspect first; fallback SPY (American exercise, OTM only) or buy OptionsDX SPX EOD 2020–23 |
| Official code does not reproduce published numbers | gate G1; contact authors; report our reproduction as the baseline |
| MoM calibration non-identifiable (component swapping) | order components by total variance, warm start from 1-component fit, smoothness penalty on weights |
| Lower fidelity than LFM persists on SPX | eSSVI decoder; WS1-d; honest framing (Section 4) |
| eSSVI advantage partly from SVI-built grid | quote-level evaluation (WS2) |
| 6 GB VRAM limits | batch sizes ≤ 512; pricing on CPU; gradient checkpointing |
| Novelty overlap with new preprints | re-check arXiv q-fin.CP weekly; the exact-generator + same-protocol + downstream combination is the claim |

---

## 7. Decisions (taken 4 Oct 2026)

1. **SPX data**: free Kaggle OptionsDX-derived sets first; ask before any purchase.
2. **FP64 calibration runs**: Kaggle T4 (two in parallel). All neural networks run on the local RTX 3050.
3. **Scope**: all three exact decoders — MRS-J v2, mixture of martingales, eSSVI.

---

## 8. Progress log

**4 Oct 2026 — Phase 0 / Phase 1 (started)**
* SPX: the free Kaggle "SPX 2010–2023" file is truncated at Excel's row limit (covers only 2010-01 →
  2013-08). Decision: use free OptionsDX **SPY** EOD 2020–2023 (1,008 days, ~34 expiries/day, bid/ask) and
  run every method, including the official baselines, on it.
* Official code cloned (`../baselines_src/`): Bajalica et al. `ivs_path_generation` (cube constructor,
  `IVS_AE`, trigonometric FM), VolGAN, Jin–Agarwal diffusion, Han et al. AD-Seq-Vol. Their official
  constructor (`--input-format spx-txt`) builds the 32 × 16 SPY cube from OptionsDX text files
  (`scripts/spy_to_optionsdx_txt.py`).
* Their published "% arbitrage-free" battery checks IV monotonicity in maturity, which is a shape
  condition; the AE is penalised for it. `niftyvol/protocol.py` reports their battery and the discrete
  price-space battery side by side.
* **Finite-difference Durrleman test produces false positives**: on 20,000 random global-eSSVI surfaces
  (provably arbitrage-free, analytic g ≥ 0.75) it flags 30%; all pass the discrete price-space battery.
* **WS1-c eSSVI decoder** (`niftyvol/essvi.py`): 60,000 random surfaces, 100% pass. NIFTY panel calibration
  on the RTX 3050 in ~1 min: test RMSE 0.63 (γ = 1e-3), 0.51 (1e-4), 0.49 (3e-5), 0.46 (γ = 0, rough paths).
* **WS1-b mixture of martingales** (`niftyvol/mixture.py`): 5,000 random 3-component mixtures, 100% pass.
  **2-component eSSVI mixture: NIFTY test RMSE 0.32 vol pts** (median day 0.18, 1W 0.21), 100% arbitrage-free,
  roughness 0.046 — gate **G2 passed** (target ≤ 0.45; MRS-J was 0.68).
* Projection floor of the eSSVI×2 decoder on NIFTY: W1 0.018, SWD 0.072, MMD 0.10×10⁻³ — below the
  *generated* samples of latent FM (0.105 / 0.173 / 0.32). The decoder is no longer the bottleneck.
* Flow matching on raw eSSVI×2 parameters: skew and curvature errors fall 3× vs MRS-J, but level and tails
  are unstable (Q99 1.7–5.6 across seeds).
* **New method — Exact Latent Flow Matching** (`niftyvol/exact_lfm.py`): VAE trained in surface space whose
  decoder is MLP → eSSVI×2 parameters → exact surface; flow matching on the latent. First run (z = 6,
  1,200 epochs): W1 0.267, SWD 0.333, MMD 2.58, Q01 0.22, **Q99 2.01 (latent FM 2.68)**, **skew 0.066
  (latent FM 0.078)**, 100% valid. Still under-trained (reconstruction falling at the last epoch).

**Gate G1 (SPY, official code)** — not reproduced, and the reasons are findings in themselves:
* Official latent FM on the SPY cube built with the official constructor: W1 0.55 ± 0.02, SWD 0.92, Q99
  7.07 pp (paper on SPX: 0.28 / 0.70 / 1.56); **0% pass their own stated battery**.
* The real SPY surfaces also pass their battery 0%: on a fixed K/S grid short-dated wing IVs always exceed
  long-dated ones, so "IV non-decreasing in maturity" fails on every real surface.
* Under the discrete price-space battery only **16.6% of the real SPY cube is arbitrage-free**: genuine
  convexity / call-spread violations at 7–26-day tenors (44–48% of short slices), produced by the SVI
  soft-penalty + nearest-fill construction. The published protocol trains on heavily contaminated data.
* Consequence: the same-data comparison (all methods on this SPY cube) is the benchmark; published SPX
  numbers are quoted as indicative only.
* eSSVI on SPY (16 × 32 grid): single 1.22 vol pts, **mixture ×2 0.54 vol pts**; projection floor W1 0.124,
  SWD 0.30, MMD 0.007, Q99 0.29, 100% discrete-valid.

**Head-to-head on SPY (same cube, same metric code, 5 seeds × 5,000) — Exact Latent FM (eSSVI×2, z = 6,
1,200 epochs) vs official latent FM:**

| | Exact LFM (ours) | Official LFM |
|---|---|---|
| W1 | **0.151 ± 0.022** | 0.546 ± 0.017 |
| SWD | **0.357** | 0.924 |
| MMD | **0.008** | 0.033 |
| Q50 / Q95 / Q99 | **0.27 / 0.39 / 1.48** | 0.68 / 1.28 / 7.07 |
| W1 level / term / skew / curvature | **0.36 / 0.76 / 0.26 / 0.25** | 0.60 / 1.37 / 0.41 / 0.26 |
| discrete static-arbitrage-free | **100%** | 0% |
| Durrleman (their butterfly test) | **100%** | 0% |

Noise floor (bootstrap of the real cube): W1 0.089 ± 0.054, SWD 0.105 ± 0.036. Against the published SPX
numbers (indicative, different underlying): W1 0.151 vs 0.283, SWD 0.357 vs 0.697, Q99 1.48 vs 1.56.

**4 Oct 2026 — Phase 2b: NIFTY gap closed, conditional baselines, reference-aware evaluation**
* Latent-flow ablation (frozen exact VAE, Kaggle): bootstrap of training codes W1 0.242, Bajalica trig recipe
  0.429, CFM 256×4 0.252, **CFM 512×6 0.215 / Q99 0.69** → the NIFTY gap came from training the exact VAE
  on 148 incomplete days the evaluation (and the grid baselines) exclude, not from the flow.
* **Exact LFM, NIFTY, complete days only + flow 512×6** (`--complete_only`): W1 **0.148 ± 0.074** (median
  seed 0.109; was 0.267), SWD **0.188** (0.333), MMD 0.53×10⁻³ (2.58), level 0.166, term 0.208, **skew 0.048**,
  **curvature 0.040**, Q01 0.196, 100% arbitrage-free. Best grid generator (latent FM, 2.6–5.4% invalid):
  0.105 / 0.173 / 0.32 / 0.147 / 0.168 / 0.078 / 0.040 / Q01 0.237. Parity within noise on W1 / SWD / level,
  better on skew and Q01, worse on MMD and term — while every sample is exactly arbitrage-free.
* **Noise floors of every metric** (`scripts/noise_floors.py` → `results/noise_floors.json`, perfect resampler,
  n = 5,000, 20 reps). NIFTY: W1 0.103 ± 0.056, SWD 0.114 ± 0.042, **Q99 3.94 ± 2.53**, level 0.128, term
  0.097, skew 0.024, curvature 0.012. SPY: W1 0.080, SWD 0.094, **Q99 1.47 ± 1.27**. Q99 cannot rank methods:
  on NIFTY the 99% quantile rests on ~12 crash days (Mar–Jun 2020, 60–120 vol); generated tail mass is
  calibrated (P(1W put-wing > 60.7) 1.20% vs 1.00% real; > 40: 3.90% vs 3.84%) yet Q99 moves by ±2.5.
* SPY with the larger flow: W1 0.157, SWD 0.355 — unchanged. On SPY the decoder is the ceiling.
* **Jin–Agarwal DDPM (official code, `baselines/run_diffusion.py`)** on the SPY cube, conditioned on every real
  day: W1 0.082, SWD 0.167, Q99 1.09 — **0% arbitrage-free** (butterfly 0%, calendar 44%, call spread 25%).
* **Reference-aware evaluation** (`scripts/spy_reference_eval.py`, equal n = 2,000, 5 reference draws):

  | SPY | SWD vs real | SWD vs AF projection | discrete-valid |
  |---|---|---|---|
  | persistence (real day t as sample for t+1) | 0.199 | 0.411 | 15% |
  | Jin–Agarwal DDPM (conditional) | 0.235 | 0.406 | 0% |
  | eSSVI×2 projection (its own floor) | 0.409 | 0.193 | 100% |
  | **Exact LFM (ours)** | 0.40 | **0.313** | **100%** |
  | Bajalica LFM (official) | 0.947 | 1.019 | 0% |

  Conditional one-step generators score like copying yesterday's surface; their fidelity is inherited from
  the conditioning, not learned. Against the real cube Exact LFM sits at the projection limit (0.40 vs 0.409).
* **Why an exact generator cannot reach the real SPY cube:** 65% of the eSSVI×2 projection error comes from
  slices that themselves violate static arbitrage (per-slice RMSE 0.92 vol pts on violating slices vs 0.36 on
  valid ones; 30–50% of 7–15-day slices violate). The remaining lever is expressivity on valid short slices
  (0.5–0.8 vol pts) → eSSVI×3 queued on Kaggle for both markets.
* Kaggle hygiene: two runs were lost because a kernel pushed right after `datasets version` mounted the
  previous dataset version. `stage_kaggle_repo.py` now writes `stage_id.txt`; launchers abort on mismatch.
* Running: Han et al. ASD (official, base + reduced LoRA 50 × 16; their 200 × 32 takes many hours on a T4
  for this grid) and VolGAN (official) on `niftyvol-job2`.

**4 Oct 2026 — Phase 2c: eSSVI × 3 mixture, ASD baseline**
* eSSVI × 3 calibration: **SPY 0.376 vol pts** (× 2: 0.539; p50 / p90 / p99 day 0.34 / 0.50 / 0.65); NIFTY
  unchanged (test 0.320 vs 0.318) — the third component is unused on the 6 × 9 NIFTY grid.
* **Exact LFM, eSSVI × 3, SPY:** W1 0.095 ± 0.042, **SWD 0.153 ± 0.025** (× 2: 0.357), MMD 0.001, level 0.168,
  term 0.254, skew 0.063, curvature 0.085, Q99 2.23 (floor 1.47 ± 1.27), 100% discrete-valid. Beats the
  history-conditioned Jin–Agarwal DDPM on SWD and on all four shape factors (0.22 / 0.49 / 0.12 / 0.21);
  DDPM keeps a lower global W1 (0.082, floor 0.080) and is 0% valid.
* NIFTY, eSSVI × 3: W1 0.128, SWD 0.174, term 0.165, skew 0.050, curvature 0.038, Q01 0.183, 100% valid —
  within noise of the best grid generator on W1 / SWD / level, better on term, skew, curvature and Q01.
* **Han et al. ASD (official, base):** W1 0.331, SWD 0.486, Q99 5.0, 0% valid (18,000 steps, 16 min).
  LoRA fine-tuning at batch 16 ran out of memory on a T4; rerun at 8 × 2 accumulation, 25 updates, 150-min cap.
  VolGAN failed on `from scipy import arange` (removed from SciPy); shimmed and rerun.
* Reference-aware evaluation with the eSSVI × 3 fit as the arbitrage-free reference (n = 2,000): Exact LFM × 3
  W1 0.154 / SWD 0.200 vs real (persistence 0.201 / 0.199, DDPM 0.187 / 0.235, ASD 0.336 / 0.458) and
  **SWD 0.252 vs the reference** (persistence 0.298, DDPM 0.305, ASD 0.499).
* Running: training-seed repeats (seeds 1, 2) of Exact LFM × 3 on both markets; Phase 3 risk
  (`scripts/run_risk_v2.py`, smoke-tested: 100% valid scenarios); VolGAN; ASD + LoRA.

**Training-seed robustness (Exact LFM × 3, 3 trainings × 5 sampling seeds):** NIFTY W1 0.134 ± 0.005,
SWD 0.178 ± 0.004, term 0.177, skew 0.049, curvature 0.036; SPY W1 0.103 ± 0.036, SWD 0.159 ± 0.024,
level 0.182, term 0.234, skew 0.066, curvature 0.091; 100% valid throughout. SPY SWD vs DDPM (0.167) is a tie
within training noise; term / skew / curvature (DDPM 0.485 / 0.123 / 0.211) are clear wins.
VolGAN OOM: their TrainLoopNoVal keeps per-batch GPU views of whole tensors (~15 GB on 512 nodes by epoch
3,600) — diagnostics copied to CPU. ASD LoRA OOM in the KL pass (transition_chunk_size 0 = all 4,400
transitions at once) — chunked at 256 (their option; identical gradients). Queued: ablations M ∈ {1, 3},
z ∈ {4, 6, 8} on both markets.

**All four official SPY baselines complete.** VolGAN raw W1 0.303 / SWD 0.382 / term 0.88 (re-weighted
0.624 / 0.592); ASD + LoRA (17 updates in the 150-min cap, effective batch 16; their reference 200 × 32) W1 0.405
/ SWD 0.548 — the penalty halves (reward −0.69 → −0.39) but every sample still violates butterfly; 0% valid for
every baseline. VolGAN's saved sample file was the first 2,000 of a day-major array (2020–21 only) and is
excluded from the reference evaluation; `run_volgan.py` now saves a random subset.

**Phase 3 risk, run 1 (VAE latent state; noise chosen by latent CRPS → 1.0):** 99% VaR exceedances straddle
1.08% (Kupiec p 0.85), risk reversal 1.44% (0.33), tail-put 1.62% (0.18) — pass; **calendar 3M/1M 0.00%
(p 0.001) — fails by over-coverage** (mean VaR 155 vs realised 1% quantile −56; MRS-J failed by under-coverage,
3.8%). Diagnosis: decoding the realised daily latent moves gives a calendar P&L with s.d. 33 vs 20 in the market
(corr 0.29) — the VAE's 0.6-vol-pt reconstruction error wanders day to day and the 3M−1M spread amplifies it;
the calibrated eSSVI × 2 path gives s.d. 24 (corr 0.54), MRS-J 22 (corr 0.24). The latent-CRPS selection also
chose the edge of the noise grid. Run 2 (queued): adds an eSSVI × 2 parameter-space generator (exact, the
analogue of MRS-J θ-CFM) and selects noise by decoded-surface + return CRPS; run 1 archived in
`results/risk_v2/run1_latent_crps/`.

**Ablations (WS7; one training each, z = 6 fixed beforehand as the main configuration).** SPY recon / W1 / SWD /
term / curvature: M = 1 1.31 / 0.339 / 0.948 / 1.315 / 0.844; M = 2 0.56 / 0.157 / 0.355 / 0.773 / 0.242;
M = 3, z = 4 0.35 / 0.081 / 0.144 / 0.177 / 0.083; z = 6 0.30 / 0.095 / 0.153 / 0.254 / 0.085; z = 8
0.27 / 0.056 / 0.127 / 0.180 / 0.089. NIFTY W1 / SWD / curvature: M = 1 0.163 / 0.261 / 0.186; M = 2
0.148 / 0.188 / 0.040; M = 3 z = 4 / 6 / 8: 0.107 / 0.166 / 0.038, 0.128 / 0.174 / 0.038, 0.128 / 0.171 / 0.033.
Mixture size is the dominant factor; latent size is within training noise. Not re-selecting z on these
numbers (they are test metrics).

**Phase 3 risk, run 2 (latent + eSSVI θ states, surface-CRPS noise selection on 0–1):** both states select
noise 1.0 (grid edge; zero noise collapses the conditional model: return 98%-band coverage 29–33%).
99% VaR exceedances (Kupiec p): exact_LFM straddle 0.72% (0.49), RR 1.62% (0.18), calendar 0.00% (0.001 ✗),
tail-put 1.62% (0.18); essvi_theta_CFM 2.17% (0.02 ✗), 1.62% (0.18), **1.44% (0.32) ✓**, 2.53% (0.002 ✗).
The two exact states fail in opposite directions. MCS (90%, FZ0) keeps all ten methods on every book: no
significant loss differences over 554 days. Run 3 (queued): noise grid extended to 3 (grid-edge correction)
and an equal-weight pool of the two exact generators (post hoc, labelled as such). Runs 1–2 archived.

**Phase 3 risk, run 3 (final; noise grid 0–3, + equal-weight pool):** both states again select noise 1.0, now an
interior optimum (score rises at 1.5–3.0), so run 2's selection stands. Pooled exact generator, 99% VaR
exceedances (Kupiec p): straddle 1.26% (0.55) ✓, RR 1.44% (0.32) ✓, calendar 0.18% (0.02) ✗, tail-put 2.17%
(0.02) ✗. Christoffersen independence passes for every exact method on every book. Diebold–Mariano (FZ0, 97.5%):
no significant difference between the pool and any Phase 1 method on any book (smallest p 0.06); MCS (90%)
keeps all eleven methods everywhere. Lowest tail-put FZ0 of all methods: exact_LFM (6.23).
**Gate G4 not met.** No exact generator passes all four books; the 3M/1M calendar spread is the hard case (the
VAE-latent state over-disperses it, the eSSVI θ state and MRS-J under-disperse it). Stopping here — further
variants would be a specification search. Paper claim: exactness costs nothing in VaR accuracy (FZ0
statistically indistinguishable from grid and FHS), it does not by itself improve it; calendar-spread risk needs
richer term-structure dynamics than a single latent / parameter state with condition noise (future work:
history-conditioned generator, WS3).

## Sources

* Bajalica, Brooks, Ben Tahar, Liu — Latent Flow Matching for Arbitrage-Aware IVS Generation, [arXiv:2608.00616](https://arxiv.org/abs/2608.00616); code [DusBaja/ivs_path_generation](https://github.com/DusBaja/ivs_path_generation)
* Han, Zhang, Torres, Acero, Xu — Diffusion models for dynamic volatility surface generation and data-driven hedging, [arXiv:2609.13402](https://arxiv.org/abs/2609.13402)
* Buchegger & Gonon — Arbitrage-Aware Multi-Step Forecasting of IVS, [arXiv:2608.22478](https://arxiv.org/abs/2608.22478)
* Wang, Liu & Vuik — Latent-Space No-Arbitrage Geometry, [arXiv:2609.00332](https://arxiv.org/abs/2609.00332)
* Vuletić & Cont — VolGAN, [paper](https://www.tandfonline.com/doi/full/10.1080/1350486X.2025.2471317), [code](https://github.com/milenavuletic/VolGAN)
* Jin & Agarwal — Forecasting IVS with generative diffusion models, [arXiv:2511.07571](https://arxiv.org/abs/2511.07571)
* Mingone — No arbitrage global parametrization for the eSSVI volatility surface, [arXiv:2204.00312](https://arxiv.org/abs/2204.00312); Hendriks & Martini — [The extended SSVI volatility surface](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2971502); Corbetta et al. — [arXiv:1804.04924](https://arxiv.org/abs/1804.04924)
* Mixture-preserving arbitrage-free interpolation, [arXiv:2606.12717](https://arxiv.org/abs/2606.12717)
* Abi Jaber — Lifting the Heston model, [arXiv:1810.04868](https://arxiv.org/abs/1810.04868)
* Pooladian et al. — Multisample flow matching (minibatch couplings), [ICML 2023](https://proceedings.mlr.press/v202/pooladian23a/pooladian23a.pdf); Kollovieh et al. — TSFlow, [arXiv:2410.03024](https://arxiv.org/abs/2410.03024)
* Data: [OptionsDX SPX](https://www.optionsdx.com/product/spx-option-chain/), Kaggle [SPX 2010–23](https://www.kaggle.com/datasets/shubhamcodez/s-and-p-500-daily-options-data-2010-2023), [SPY 2010–23](https://www.kaggle.com/datasets/dudesurfin/spy-options-eod-volatility-surface-2010-2023), [NIFTY option chain Oct 2024–Mar 2026](https://www.kaggle.com/datasets/pariminikhil/nifty-option-chain-3-oct-24-to-24-mar-26)
