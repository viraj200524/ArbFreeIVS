# Arbitrage-Free Implied Volatility Surface Generation

**B.Tech Computer Engineering Final Year Project · VJTI, Mumbai**

**Exact Latent Flow Matching with global eSSVI price mixtures · NIFTY and SPY**

This project generates realistic option implied volatility surfaces (IVS) while enforcing static no-arbitrage through the decoder architecture. Its principal model, **Exact LFM**, combines a surface-trained variational autoencoder, a convex mixture of globally constrained eSSVI call-price surfaces, and flow matching in a low-dimensional latent space. The repository includes structural and neural baselines, data pipelines, numerical pricing, option-book risk experiments, notebooks and a research manuscript.

The strongest supported result is **competitive generation fidelity with an exact static construction**: recorded three-training SWD is **0.178 ± 0.004 volatility points on NIFTY** and **0.159 ± 0.024 on SPY**. These are the unconditional ×3 model's results. They are not results of the later 21-day history checkpoints.

**Current research status:** the history encoder, trained weights and Kaggle training are real. The claim that history-conditioned Exact LFM passes all four risk books is contradicted by raw logs and independent reruns. The remediation release corrects the paper, report, executable notebook and dashboard, and adds a causal risk pipeline with artifact-derived results. The exact static decoder remains a substantial project contribution.

| Established result | Qualification |
|---|---|
| Shared-weight mixtures preserve static constraints | Mathematical result for admissible component prices on a common convention; Proposition 2 |
| Three components improve SPY decoder fit | Panel RMSE 1.22 → 0.38 vol points versus one component |
| Beats every model of the base paper (Ning et al. 2023) on its own held-out protocol, conditionally | VIX-conditioned Exact LFM vs the base paper's best model (CTMC-CVAE, best of 16 test-selected settings): SPY W1 37.67 vs 65.49, 95% CI of the gap [−29.8, −23.0]; NIFTY 7.75 vs 8.00, a statistical tie. Unconditionally no model, theirs or ours, transfers to the regime-shifted test periods ([details](#comparison-with-the-base-paper-ning-et-al-2023)) |
| Decoder fits real surfaces more closely than every base-paper family | eSSVI×3 RMSE 0.45 (NIFTY) / 0.38 (SPY) vol pts vs 0.57–0.79 / 0.72–2.62 for CTMC, DE-JD, GM-JD, CGMY |
| Competitive generation benchmarks | Recorded JSON and generation tables agree; stored sample batteries independently recomputed |
| Both history ×2 models trained on Kaggle | 1,200 VAE epochs and 40k flow steps; evaluation subsequently crashed |
| History passes all four risk books | **Unsupported**; original worker counts are 14, 24, 6, 23 exceptions |
| Package and reproduction notebook | Working installed CLIs, isolated wheel import, executable Notebook 07, and artifact-backed dashboard; research prototype |

See [independent arbitration and remediation report](docs/independent_audit/ARBITRATION_REPORT.md) for source evidence, live logs, paper edits and limitations. Distinguish **recorded aggregates**, **recomputed stored forecasts**, and **fresh simulations** throughout this manual.

## Contents

- [Financial problem, literature and research gaps](#financial-problem-literature-and-research-gaps)
- [Project evolution](#project-evolution)
- [Architecture and mathematics](#architecture-and-mathematics)
- [Data and evaluation protocol](#data-and-evaluation-protocol)
- [Metrics and financial meanings](#metrics-and-financial-meanings)
- [Generation benchmarks](#generation-benchmarks)
- [Comparison with the base paper (Ning et al. 2023)](#comparison-with-the-base-paper-ning-et-al-2023)
- [Four-book risk study](#four-book-risk-study)
- [Repository and artifact guide](#repository-and-artifact-guide)
- [Environment and installation](#environment-and-installation)
- [Local execution and reproduction](#local-execution-and-reproduction)
- [Kaggle GPU workflow](#kaggle-gpu-workflow)
- [Defensible claims and research priorities](#defensible-claims-and-research-priorities)

## Financial problem, literature and research gaps

An option's implied volatility is the constant volatility that reproduces its price in the chosen Black formula. An IVS collects these values over strike and maturity, encoding skew, curvature, term structure and crash sensitivity. A generator supplies synthetic surfaces or conditional next-day scenarios for stress tests, risk research and synthetic data. A plausible-looking grid may nevertheless imply negative butterfly prices or incompatible maturity slices, so financial validity must be checked separately from statistical realism.

| Literature | Established contribution | Relationship to this project |
|---|---|---|
| [Gatheral–Jacquier SSVI](https://arxiv.org/abs/1204.0646) | Static no-arbitrage conditions and constrained SVI surfaces | Prior mathematical foundation |
| Hendriks–Martini eSSVI; [Mingone 2022](https://arxiv.org/abs/2204.00312) | Maturity-dependent correlation; global admissible parameterization | Implemented in `ESSVI`; not invented here |
| [Ning et al. 2023](https://arxiv.org/abs/2108.04941) | VAE/CVAE over calibrated regime-switching and Lévy parameters | Foundational structural-generation approach; Phase 1 adaptation |
| [Cohen–Reisinger–Wang](https://arxiv.org/abs/2105.11053), [risk study](https://arxiv.org/abs/2202.07148) | Constrained neural-SDE price dynamics and option-book VaR | Hard constraints and downstream risk validation predate this project |
| [VolGAN](https://github.com/milenavuletic/VolGAN) | Conditional joint return/surface generation; arbitrage-sensitive reweighting | Adapted public-code SPY baseline |
| [Jin–Agarwal DDPM](https://arxiv.org/abs/2511.07571) | History conditioning and SNR-weighted arbitrage penalties | Adapted SPY baseline; soft control, different task from unconditional generation |
| [Bajalica et al. LFM](https://arxiv.org/html/2608.00616v2) | Penalised VAE followed by latent FM; published 90.8% validity under their tests/data | Closest latent-generation comparator; our SPY rerun is not their SPX result |
| Han et al., adapted sequential diffusion | Transformer diffusion with LoRA arbitrage refinement | Implemented wrapper; LoRA experiment has reduced training budget |
| [Zhang–Li–Zhang](https://arxiv.org/abs/2106.07177) | Predict features and reconstruct constrained IVS | Antecedent to latent features plus constrained reconstruction |
| [Mixture dynamics](https://arxiv.org/abs/0812.4052) | Arbitrage-free models using mixtures | Convexity of admissible prices and mixture-law arguments are established |

Our research opportunity is to integrate an expressive exact decoder with modern density learning, audit noisy market inputs, and examine how invalid-scenario filtering affects risk. The identified practical gaps are restricted expressiveness in some structural families, incomplete exact cross-maturity control in grid generators, heterogeneous benchmark tests, conditional metrics that can reward persistence, and limited emerging-market evidence. None establishes that every previous method uses penalties or that a measured 90.8% rate is a universal penalty-method ceiling.

The original proposal, bibliography and 18-page survey live in `../ArbFreeIVS_Survey_Overleaf/`. Their roadmap motivates structural generation, calibration efficiency, NIFTY data and downstream evaluation. Phrases such as “nobody is doing it” should be treated as hypotheses, especially given their own discussion of Cohen et al.

## Project evolution

| Phase | Main work | What the evidence says |
|---|---|---|
| 1: initial exploration, 29 September–early October | NIFTY ingestion, SVI grids, NJZB, compensated MRS-J, differentiable COS pricing, parameter VAE/CFM and grid baselines | Strong structural validity and interpretable parameters; restricted fidelity and calendar-risk limitations |
| 2: exact expressive decoder, through `c5a5ee1` on 5 October | Global eSSVI mixtures, surface VAE + latent FM, SPY public-code comparisons, ablations, formal risk tests | Better fidelity; memoryless exact risk passes three books and over-disperses calendar |
| 3: temporal and engineering work, 16 October, `441868e`–`8819006` | 21-day GRU, Kaggle scaling, conditional risk refits, tests, package metadata, Notebook 07, dashboard | Genuine architecture/checkpoints; one-book improvement was overstated as universal success |
| Independent audit, 20 October | Commit-era forecast recomputation, full-horizon GPU simulations, original worker replay, literature/artifact/paper review | Preserves contributions, corrects result provenance, identifies shared causality problems |

The progression is not one steadily improving score. A better static family improves surface representation; it need not improve the dynamics of a spread. The history model changes dispersion and passes the calendar book while under-covering other exposures. The unconditional six-dimensional latent flow, conditional seven-dimensional return/increment flow, encoder-refit flow and saved large history flow are different models.

## Architecture and mathematics

### Static constraints and coordinates

Let $F_T$ be the forward, $D_T$ the discount factor, $\kappa=K/F_T$, $k=\log\kappa$, and $w(k,T)=T\sigma(k,T)^2$. Define normalized call prices $c=C(K,T)/(D_TF_T)$. Under a consistent normalized-martingale convention,

$$ (1-\kappa)^+\le c\le1,\qquad -1\le\partial_\kappa c\le0,\qquad
\partial_{\kappa\kappa}c\ge0,\qquad c(\kappa,T_2)\ge c(\kappa,T_1),\quad T_2>T_1.$$

These express bounds, call spreads, butterflies and calendars. Boundary behaviour and integrability are additionally needed for a complete martingale-existence statement. Calendar comparisons use fixed **forward moneyness**, not unrestricted raw fixed-strike prices under arbitrary rates/dividends.

For smooth total variance, the Durrleman butterfly condition is

$$g(k)=\left(1-\frac{kw'}{2w}\right)^2-\frac{(w')^2}{4}\left(\frac1w+\frac14\right)+\frac{w''}{2}\ge0.$$

The square on $w'$ matters. Finite differences on sparse grids can misclassify exact smiles. Nondecreasing IV in maturity is sufficient but unnecessarily restrictive; the relevant calendar condition is nondecreasing **total variance** at fixed $k$.

### Global eSSVI

An eSSVI slice has

$$w(k)=\frac12\left[\theta+\rho\psi k+\sqrt{(\psi k+\theta\rho)^2+\theta^2(1-\rho^2)}\right],\qquad\psi=\theta\varphi.$$

For $N$ tenors, `ESSVI` maps $3N$ unconstrained inputs into admissible parameters using Mingone's global constraints. The implementation uses $\rho=0.999\tanh(u)$, clamped exponentials for positive variances/increments and an interior sigmoid. Successive-tenor constraints include

$$
p_i=\max\left\lbrace\frac{1+\rho_{i-1}}{1+\rho_i},\frac{1-\rho_{i-1}}{1-\rho_i}\right\rbrace,\quad
\theta_i=p_i\theta_{i-1}+a_i,\quad
f_i=\min\left\lbrace\frac4{1+|\rho_i|},\sqrt{\frac{4\theta_i}{1+|\rho_i|}}\right\rbrace.
$$

`ESSVI.unpack` computes backward-propagated butterfly upper bounds and the admissible interval for each $\psi_i$. The construction guarantees admissibility across strikes at the **listed maturities**. Numerical clamps and implied-volatility inversion have additional limits.

### Global price mixture: Proposition 2

For components on the same forward/discount convention,

$$\omega_m\ge0,\quad\sum_m\omega_m=1,\qquad c(\kappa,T)=\sum_m\omega_mc_m(\kappa,T).$$

**Proposition 2:** if every component is statically arbitrage-free and the weights are independent of strike and maturity, the mixture is statically arbitrage-free. The bounds, slope bounds, convexity and calendar inequalities are preserved under nonnegative weighted sums. Equivalently, draw a component once and follow its martingale law. This is a standard convexity argument applied to this generative architecture, not a newly discovered general theorem.

`Mixture.surface_iv` calculates component Black OTM prices, mixes them and inverts to IV. It does **not** average IV or total variance. Weights can differ between generated scenarios but are shared over strikes/tenors within each surface. Component short-tenor levels are ordered with positive increments. Parameter dimension is $3MN+M-1$: NIFTY ×2 **37**, NIFTY ×3 **56**, SPY ×2 **97**, SPY ×3 **146**.

Interpolation of normalized **prices** can preserve the linear constraints. Arbitrary IV or total-variance interpolation does not automatically preserve butterflies. The risk script's interpolation therefore needs independent validation. Static validity at each forecast date also does not prove dynamically arbitrage-free paths across calendar time.

The live adversarial oracle passed normal, 3-sigma and 5-sigma NIFTY latent batches. At 10-sigma latent scale, **2 of 200** surfaces failed the discrete calendar check (99% compliance), with IV inversion saturation around **18.30** in decimal units. Mathematical admissibility of the component prices is distinct from numerical inversion/grid interpolation; an unconditional “software returns 100% valid for every finite input” claim is false.

### Exact VAE and unconditional flow

```mermaid
flowchart LR
    A[Observed IV grid] --> B[Standardise and encode]
    B --> C[Gaussian latent z]
    C --> D[MLP to mixture parameters]
    D --> E[Global eSSVI components]
    E --> F[Black prices]
    F --> G[Shared softmax price mixture]
    G --> H[Invert to IV]
    I[Gaussian noise] --> J[Latent flow ODE]
    J --> C
```

The encoder has widths 256, 128, 64 and a Gaussian posterior. The decoder uses $\widehat\sigma=\Sigma(\bar u+s_u\odot D_\vartheta(z))$, where calibration statistics scale unconstrained parameters. Its last MLP layer starts at zero, producing the mean calibrated surface initially. Missing inputs are filled for encoding and masked in reconstruction.

The VAE objective sums squared standardized IV errors on observed nodes, adds a KL penalty, and optionally anchors decoded parameters to calibration. Main runs use latent size 6, 1,200 epochs, batch 64, a 200-epoch KL warm-up and final $\beta=0.01$. NIFTY uses anchor weight 0.01; SPY uses zero.

Posterior means form the latent training set. At flow time $s$,

$$x_s=(1-s)x_0+sx_1,\quad x_0\sim N(0,I),\qquad
\mathcal L_{FM}=E\|v_\xi(x_s,s)-(x_1-x_0)\|^2.$$

The code adds small bridge noise. Main unconditional runs use a residual MLP of width 512/depth 6, 40,000 steps, learning rate $3\times10^{-4}$, EMA, and 128 Heun sampling steps. CLI defaults are smaller; use explicit flags. The exact pricing map supplies validity independently of density-estimation fit, subject to finite-precision limits.

### Temporal conditioning and risk generation

The conditional target is **seven-dimensional**:

$$
Y_{t+1}=\left(r_{t+1}/0.01,\mathrm{Std}(z_{t+1}-z_t)\right).
$$

Its static condition concatenates standardized $z_t$ and `(ret, rv5, rv22, vix)` into 10 values. The implemented window is **$t-20,\ldots,t$**, including the current close:

$$H_t=[(z_s,r_s,rv5_s,rv22_s,vix_s)]_{s=t-20}^{t}\in\mathbb R^{21\times10}.$$

A two-layer unidirectional GRU, hidden size 64, LayerNorm, nonlinear projection and residual projection gives $h_t\in\mathbb R^{64}$. The flow receives $[c_t,h_t]\in\mathbb R^{74}$, plus a 32-dimensional flow-time embedding. The first embedding layer's 106 inputs are not 106 market factors.

```text
21 latent/factor states --> GRU --> 64 history features
today's 10 latent/factor values --> concatenate (74)
Gaussian 7-vector --> conditional flow --> return + latent increment
today's z + inverse-standardized increment --> exact decoder --> next IVS
return + next IVS --> fixed-strike repricing --> P&L scenarios --> VaR/ES
```

Day $t$ information is causal for a next-close forecast. A zero gradient to omitted future inputs establishes encoder input dependence only; it cannot establish causal calibration, time availability, independent hyperparameter selection or full-pipeline absence of leakage.

**Separate history pipelines:** legacy `run_exact_lfm.py --cond_history` trains a 512×6 history flow without condition noise. Its old risk script loaded only the encoder and refitted another flow. That script is archived under audit evidence. Current `run_risk_v2.py train` explicitly trains a new 256×3 risk flow and encoder; `evaluate --checkpoint ...` strictly restores its saved model, scalers and grid. New causal bundles are deliberately incompatible with legacy exploratory risk inputs.

### MRS-J structural model

MRS-J is a three-regime Markov-modulated Merton jump model with maturity segments and compensated exponent

$$\psi_{s,j}(u)=-\tfrac12\sigma_{s,j}^2(u^2+iu)+\lambda_j\kappa_s
\left(e^{ium_J-\frac12s_J^2u^2}-1-iu\bar\kappa\right),\quad
\bar\kappa=e^{m_J+s_J^2/2}-1.$$

Since $\psi_{s,j}(-i)=0$, the normalized underlying has unit conditional exponential moment. Regime matrix exponentials supply the characteristic function; the batched differentiable COS engine prices it. This is meaningful implementation and model-design work using established compensated jump/regime-switching principles, not proof of a new general process family.

NJZB's per-maturity normalization can supply unit-mean marginals without a common martingale. The repository contains a counterexample and adversarial searches. Scope criticism to this implemented regime-switching normalization branch, not every model in Ning et al. or their separate Lévy additive construction.

## Data and evaluation protocol

| Item | NIFTY | SPY |
|---|---|---|
| Source | NSE bhavcopies, index closes, India VIX | Local OptionsDX-derived chains, 2020–2023 |
| Surface history | 1,909 dates; 1,752 complete grids | 1,008 dates |
| Retained calibration panel | 1,900 dates, at least 45 observed nodes | 1,008 |
| Grid | 6 tenors ×9 nodes | 16 tenors ×32 nodes |
| Tenors | 7, 14, 30, 60, 91, 182 days | Log-spaced 7–365 days |
| Moneyness | $x=\log(K/F)/\sqrt T$, −0.40 to +0.18 | $K/S\in[0.8,1.2]$ |
| Generation benchmark | Complete training surfaces before 1 July 2024 | Entire cube; descriptive historical-distribution comparison |
| Risk benchmark | 554 eligible test-origin pairs from 1 July 2024 | No corresponding four-book SPY study established |
| Real complete-grid validity | Approximately 93.4% | 16.5675% under current whole-surface battery |

NIFTY preprocessing estimates forwards by put–call parity, inverts traded OTM closing prices, fits volume-weighted SVI slices and grids the results. Asynchronous closes matter: 85.1% of raw expiry slices violate a discrete condition. The 689,329 OTM quotes and 14,823 expiry slices describe the original dataset; calibrated and complete-grid populations have different denominators.

SPY uses the local public cube constructor. SPY ETF options have American exercise/dividend considerations absent from European NIFTY index options. European Black pricing and treating $K/S$ as forward moneyness in the main zero-carry battery are benchmark approximations, requiring care before financial deployment.

Main generation results use five sampling seeds of approximately 5,000 draws. Three independent trainings exist for the main exact ×3 configuration; most baselines have one training. Saved `.npz` samples normally retain 2,000 first-seed draws. Rechecking those arrays verifies the saved subset, not every original sample. Sampling variation is not training variation.

**Historical causal limitation:** symmetric panel calibration can make an earlier fitted state depend on future observations. Historical risk experiments retain this limitation. The new risk pipeline calibrates fitting dates independently, freezes representation/scalers before validation, fills from fitting means, and purges crossing target dates. The legacy history trainer now also excludes targets crossing July 2024 and removes SPY backward filling; its panel inputs remain explicitly retrospective.

## Metrics and financial meanings

| Metric | Definition | Financial interpretation / caveat |
|---|---|---|
| Calibration RMSE | $100\sqrt{\mathrm{mean}(\sigma_{fit}-\sigma_{market})^2}$ | Parametric family's fit error; excludes generator error |
| VAE reconstruction RMSE | Same error after encode/decode | Compression/decoder cost; different from calibration and generation |
| W1 | Pooled-node IV Wasserstein-1, ×100 | Volatility-level distribution; loses much surface dependence |
| SWD | Mean W1 of unit projections of flattened surfaces, ×100, normally 300 projections | Joint geometry; comparisons need identical grid and reference |
| MMD | RBF two-sample discrepancy with median bandwidth | Distributional distance; tables multiply by 1,000; JSON scales vary |
| Q01/Q99 | Mean absolute node-quantile error, ×100 | Calm/crash regimes; extreme quantiles are noisy on short histories |
| Shape W1 | Distance of level, term, skew, curvature distributions | ATM level, long-minus-short ATM, put-minus-call wings and curvature |
| Whole-surface validity | Fraction passing every tested inequality | One local failure rejects a surface; 0% passing does not mean every price is invalid |
| Pointwise violations | Fraction of tested locations/inequalities failing | Different denominator; report magnitudes and tolerances too |
| 99% VaR | $-Q_{0.01}(\text{PnL})$ | Loss threshold expected to be exceeded ~1% of days |
| ES | Negative mean P&L below the quantile | Severity beyond VaR; only ~10 tail scenarios at n=1,000 and 99% |
| Kupiec POF | Two-sided LR test of exception probability | Rejects too many or too few hits; non-rejection is not proof of correctness |
| Christoffersen | Here: exception-independence LR test | Detects clustering; not full conditional-coverage testing alone |
| FZ0 | Joint VaR–ES score below | Lower is better on common dates under a valid score domain |

One volatility point is one percentage point of annualized IV: 20% →21%. With exception count $k$, sample $n$, nominal tail probability $p=1-\alpha$, and $\widehat p=k/n$,

$$LR=-2\log\frac{(1-p)^{n-k}p^k}{(1-\widehat p)^{n-k}\widehat p^k},\qquad
p_{value}=\Pr(\chi_1^2\ge LR).$$

Use limiting values for zero/all exceptions. At n=554, 99% VaR expects 5.54 hits; its asymptotic 5% acceptance region is **2–10**. Zero hits can indicate excessive conservatism. A large p-value is neither economic optimality nor evidence against every alternative model.

For P&L $y$, quantile $q=-VaR$, ES $e=-ES<0$ and tail probability $p$,

$$S(y,q,e)=-\frac{\mathbf1_{y\le q}(q-y)}{pe}+\frac qe+\log(-e)-1.$$

The historical implementation clipped nonnegative $q,e$ to small negative constants, producing misleading huge values. The current scorer preserves the forecasts, reports nonpositive loss-ES domain failures, and returns an undefined aggregate instead. Historical DM/MCS claims are withdrawn until a valid common-date score comparison is available; non-exclusion would not establish equivalence.

## Generation benchmarks

These are **recorded aggregates**, checked against JSON and generation tables; stored sample validity was freshly recomputed. The audit did not retrain every baseline or regenerate all 25,000 draws.

### Calibration and reconstruction

| Decoder | NIFTY RMSE on labelled test dates | SPY panel RMSE |
|---|---:|---:|
| MRS-J, 34 parameters | 0.68 | — |
| NJZB, 54 parameters | 0.71 | — |
| Global eSSVI | 0.49 | 1.22 |
| eSSVI ×2 | 0.32 | 0.54 |
| eSSVI ×3 | 0.32 | 0.38 |

The “test” label describes dates inside a jointly smoothed panel, not a held-out causal calibration. VAE ×3 reconstruction is 0.55 vol points on NIFTY and 0.30 on SPY, a different quantity from panel fit error.

### NIFTY generation

| Model | W1 | SWD | MMD ×1,000 | Q01 | Level | Term | Skew | Curvature | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact LFM ×3, 3 trainings | 0.134±0.005 | 0.178±0.004 | 0.42 | 0.17 | 0.15 | 0.18 | 0.05 | 0.04 | 100% |
| Exact LFM ×2 | 0.148 | 0.188 | 0.53 | 0.20 | 0.17 | 0.21 | 0.05 | 0.04 | 100% |
| MRS-J + CFM, Phase 1 | 0.282 | 0.428 | 5.66 | 0.47 | 0.31 | 0.56 | 0.27 | 0.20 | 100% |
| MRS-J + VAE, Phase 1 | 0.994 | 1.066 | 15.90 | 0.65 | 1.11 | 1.26 | 0.34 | 0.22 | 100% |
| NJZB + VAE, local adaptation | 0.837 | 0.895 | 10.59 | 0.71 | 0.84 | 0.97 | 0.32 | 0.10 | 100% grid; not continuum calendar guarantee |
| NJZB + CFM, local adaptation | 0.392 | 0.475 | 6.58 | 0.60 | 0.38 | 0.44 | 0.23 | 0.04 | 100% grid; not continuum calendar guarantee |
| eSSVI ×2 direct parameter CFM | 0.331 | 0.367 | 2.01 | 0.17 | 0.41 | 0.31 | 0.07 | 0.07 | 100% |
| Local penalised latent FM | 0.105 | 0.173 | 0.32 | 0.24 | 0.15 | 0.17 | 0.08 | 0.04 | 97.4% |
| Grid FM, no penalty | 0.163 | 0.187 | 0.32 | 0.07 | 0.20 | 0.18 | 0.05 | 0.02 | 94.6% |
| Grid VAE + penalty | 1.268 | 1.194 | 20.85 | 0.44 | 1.36 | 0.88 | 0.16 | 0.13 | 97.3% |
| Empirical resampler | 0.103 | 0.114 | 0.28 | 0.04 | 0.13 | 0.10 | 0.02 | 0.01 | 93.4% real-data validity |

The NIFTY latent-FM model is a **local simplified implementation**, not the official-code SPY model. Exact ×3 improves Phase 1 MRS-J SWD by ~58%; it does not beat the best grid model on every fidelity metric.

### SPY generation

| Model | Task | W1 | SWD | MMD ×1,000 | Q99 | Level | Term | Skew | Curvature | Valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact LFM ×3, 3 trainings | Unconditional | 0.103±0.036 | 0.159±0.024 | 0.57 | 2.19 | 0.18 | 0.23 | 0.07 | 0.09 | 100% |
| Exact LFM ×2 | Unconditional | 0.157 | 0.355 | 7.38 | 1.49 | 0.34 | 0.77 | 0.26 | 0.24 | 100% |
| Adapted official latent FM | Unconditional | 0.546 | 0.924 | 33.08 | 7.07 | 0.60 | 1.37 | 0.41 | 0.26 | 0% |
| Adapted DDPM | Conditional | 0.082 | 0.167 | 0.39 | 1.09 | 0.22 | 0.48 | 0.12 | 0.21 | 0% |
| ASD | Conditional | 0.331 | 0.486 | 4.10 | 5.01 | 0.65 | 0.66 | 0.32 | 0.18 | 0% |
| ASD + limited LoRA | Conditional | 0.405 | 0.548 | 4.58 | 6.77 | 0.70 | 0.89 | 0.32 | 0.16 | 0% |
| VolGAN raw | Conditional | 0.303 | 0.382 | 4.39 | 2.39 | 0.28 | 0.88 | 0.31 | 0.16 | 0% |
| VolGAN reweighted | Conditional | 0.624 | 0.592 | 6.33 | 5.89 | 0.72 | 1.35 | 0.42 | 0.17 | 0% |
| Empirical resampler | — | 0.080 | 0.094 | 0.26 | 1.47 | 0.13 | 0.13 | 0.06 | 0.04 | 16.6% real-data validity |

**0% means no sampled whole surface passes this $10^{-7}$ battery on this 512-node SPY cube.** Fresh checks confirm it on each stored baseline subset. It does not imply all node prices violate, all markets fail, or the original authors reported 0%. Exact ×3 versus DDPM SWD differs by less than exact-model training variability; significant superiority is not established.

The SPY three-training MMD above is corrected to the JSON aggregate (0.572148 after ×1,000); the paper table generator now also uses that three-training value rather than the old first-training 0.64. Unreported model/market combinations are not inferred: there are no validated history-generation aggregate rows or corresponding NIFTY VolGAN/DDPM/ASD rows in this benchmark.

### Ablation and references

| Configuration | SPY reconstruction | SPY SWD | NIFTY reconstruction | NIFTY SWD |
|---|---:|---:|---:|---:|
| M=1, z=6 | 1.31 | 0.948 | 0.61 | 0.261 |
| M=2, z=6 | 0.56 | 0.355 | 0.57 | 0.188 |
| M=3, z=4 | 0.35 | 0.144 | 0.57 | 0.166 |
| M=3, z=6 | 0.30 | 0.153 | 0.55 | 0.174 |
| M=3, z=8 | 0.27 | 0.127 | 0.54 | 0.171 |

Ablations use single trainings, explaining 0.153 versus three-training 0.159 on SPY and 0.174 versus 0.178 on NIFTY. Mixture capacity appears the larger bottleneck here; these runs do not prove latent dimension is irrelevant.

An additional equal-n=2,000 comparison reports SWD against real / fitted reference: Exact ×3 **0.200/0.252**, persistence **0.199/0.298**, DDPM **0.235/0.305**, ASD **0.458/0.499**. The reference is a locally optimized eSSVI ×3 projection, not a model-independent “closest” arbitrage-free surface. It favours our decoder family and should be a sensitivity analysis alongside the raw reference. Persistence and resampler controls diagnose descriptive benchmark limitations, not out-of-sample forecasting skill. Q99 resampling variability is large: NIFTY 3.94±2.53 vol points; SPY 1.47±1.27.

## Comparison with the base paper (Ning et al. 2023)

The professor's review asked for a comparison with **every model of the base paper**, Ning, Jaimungal, Zhang & Bergeron, *Arbitrage-free implied volatility surface generation with variational autoencoders* (SIAM J. Financial Math. 2023, [arXiv:2108.04941](https://arxiv.org/abs/2108.04941)), made on that paper's own protocol. Earlier versions of this repository re-implemented only its CTMC + VAE (`NJZB`). The comparison now covers the full model set on both markets:

| Base-paper component | Re-implementation here |
|---|---|
| CTMC regime-switching model (3 regimes, per-maturity normalisation) | `NJZB` in `niftyvol/models.py`, validated to 5.5e-11 against the authors' pricer |
| Lévy additive families: double-exponential JD, Gaussian-mixture JD (2 normals), CGMY/KoBoL | `DEJD`, `GMJD`, `CGMY` in `niftyvol/models.py`; compensated per segment (exp(X) is a martingale), COS prices within 2e-5 of a Lewis integral (`tests/test_levy_additive.py`); CGMY restricted to Y<1 |
| β-VAE over each family's parameters, β ∈ {0.01, 0.1, 1, 10} × latent ∈ {3, 5, 10, 15}, hidden 64-128-256-512, AdamW 1e-3, batch 200, 2,000 epochs, posterior sampling | `niftyvol/basepaper.py` (`BetaVAE`, `posterior_sample`) |
| CTMC-CVAE conditioned on the VIX close | same, conditioned on India VIX (NIFTY) / CBOE VIX (SPY) |
| Benchmarks: IV-VAE, PCA + KDE, empirical training distribution | `VAE_IV_*`, `PCAKDE` (20-fold CV bandwidth), `Empirical` |
| Metric: 1-Wasserstein between multivariate grid-IV distributions of generated and **held-out test** surfaces | `w1_exact` (exact optimal assignment), 5 generated sets, bootstrap CIs |

Protocol: NIFTY train before 1 July 2024 / test after; SPY split 50/50 as in the base paper (2020-2021 / 2022-2023), with Exact LFM retrained on the training half. Calibration uses one panel objective for every family (the base paper uses a Wasserstein density penalty; documented deviation); SPY is calibrated as separate train and test panels. Ours adds **Exact LFM + VIX**: the exact VAE is frozen and the latent flow is conditioned on log VIX, for a conditional-vs-conditional comparison with the CTMC-CVAE. Both VIX indices are computed from the same index options (1M ATM IV vs India VIX correlation 0.986), so VIX conditioning nearly reveals the surface level; both conditional models receive exactly this information.

Runs: three Kaggle 2×T4 notebooks, stored executed in `kaggle/notebooks/basepaper/`: `bp-calibrate` (SPY calibration of all five families), `bp-gen-nifty` (NIFTY Lévy calibration, the full NIFTY grid and evaluation; its second GPU retrained Exact LFM on the SPY training half) and `bp-gen-spy` (the SPY grid and evaluation); plus the CPU notebook `bp-latex` that compiles the paper and the report. Executed notebooks are rebuilt from Kaggle's execution log by `scripts/fetch_kaggle_notebook.py`. Scripts: `scripts/run_calibration.py`, `scripts/run_basepaper_protocol.py`; tables, figures, findings and the markdown below by `scripts/make_results_basepaper.py`.

<!-- BP-FINDINGS:BEGIN -->
### Findings

- **NIFTY – conditional (the base paper's best model class).** Exact LFM + VIX: **7.75** ± 0.04 (one configuration fixed in advance). CTMC-CVAE: 8.29–8.39 averaged over β, 8.00 for the best of 16 settings (β=1, z=10, chosen on the test set). W1 gap to that best: -0.02 [-0.57, +0.55]; SWD 0.56 vs 0.64, MMD×10³ 33 vs 59.
- **NIFTY – unconditional.** Empirical training set 28.34; β-averaged base-paper models 26.46–30.34; Exact LFM 29.35 ± 0.46. Best single base setting 21.99 (GM-JD-VAE, β=10, selected on the test set); interval of Exact LFM minus it: [-0.56, +13.24].
- **SPY – conditional (the base paper's best model class).** Exact LFM + VIX: **37.67** ± 0.21 (one configuration fixed in advance). CTMC-CVAE: 67.41–68.18 averaged over β, 65.49 for the best of 16 settings (β=10, z=15, chosen on the test set). W1 gap to that best: -27.03 [-29.81, -22.95]; SWD 1.09 vs 2.15, MMD×10³ 58 vs 274.
- **SPY – unconditional.** Empirical training set 64.84; β-averaged base-paper models 65.58–95.24; Exact LFM 62.51 ± 3.11. Best single base setting 62.63 (GM-JD-VAE, β=10, selected on the test set); interval of Exact LFM minus it: [-18.76, +8.08].
- **Calibration.** eSSVI×3: 0.45 (NIFTY), 0.38 (SPY) vol pts; base-paper families NIFTY CTMC 0.79, DE-JD 0.66, GM-JD 0.57, CGMY 0.71; SPY CTMC 2.62, DE-JD 0.90, GM-JD 0.72, CGMY 1.12.
- **Reading.** The held-out periods are different volatility regimes from the training periods, so no unconditional model, ours or theirs, beats the empirical training set meaningfully; the base paper's best single settings are heavily regularised VAEs selected on the test set. Conditioned on VIX, Exact LFM matches or beats the base paper's best model with no grid search, while being exactly arbitrage-free through a decoder that fits real surfaces more closely than any of the base paper's families. The CTMC normalisation also admits calendar arbitrage (continuum test on calibrated days), which the other families, MRS-J and eSSVI exclude by construction.

<!-- BP-FINDINGS:END -->

<!-- BP-TABLES:BEGIN (generated by scripts/make_results_basepaper.py) -->
**Calibration of every projection family (vol points, all calibrated days).**

| Family | NIFTY dim | NIFTY RMSE | NIFTY p50 | SPY dim | SPY RMSE | SPY p50 | Calendar-free |
|---|---:|---:|---:|---:|---:|---:|---|
| CTMC regime switching | 54 | 0.79 | 0.54 | 144 | 2.62 | 2.62 | no (normalisation) |
| Double-exponential JD (Kou) | 30 | 0.66 | 0.41 | 80 | 0.90 | 0.71 | yes |
| Gaussian-mixture JD | 42 | 0.57 | 0.32 | 112 | 0.72 | 0.54 | yes |
| CGMY / KoBoL | 30 | 0.71 | 0.43 | 80 | 1.12 | 0.97 | yes |
| MRS-J (ours) | 34 | 0.81 | 0.55 | 74 | 1.53 | 1.31 | yes |
| global eSSVI | 18 | 0.54 | 0.29 | 48 | 1.22 | 1.17 | yes |
| eSSVI×2 mixture (ours) | 37 | 0.45 | 0.18 | 97 | 0.54 | 0.50 | yes |
| eSSVI×3 mixture (ours) | 56 | 0.45 | 0.18 | 146 | 0.38 | 0.34 | yes |

**NIFTY: base paper's held-out protocol** (multivariate W1 to the test set, vol points; 1197 train / 555 test surfaces; real test valid 91.4%).

| Model | z=3 | z=5 | z=10 | z=15 | Best | SWD (best) | Valid % | Calendar % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CTMC-CVAE (VIX) | 8.38 | 8.36 | 8.29 | 8.39 | 8.00 | 0.64 | 100.0 | 100.0 |
| CTMC-VAE | 27.62 | 28.25 | 27.19 | 27.90 | 22.90 | 2.39 | 100.0 | 100.0 |
| DE-JD-VAE | 26.71 | 27.43 | 26.72 | 26.97 | 22.21 | 2.35 | 100.0 | 100.0 |
| GM-JD-VAE | 26.77 | 26.96 | 26.49 | 26.46 | 21.99 | 2.31 | 100.0 | 100.0 |
| CGMY/KoBoL-VAE | 28.17 | 27.39 | 27.19 | 27.13 | 23.27 | 2.48 | 100.0 | 100.0 |
| IV-VAE | 29.27 | 30.02 | 30.08 | 30.34 | 27.68 | 2.95 | 99.7 | 100.0 |
| PCA+KDE (CTMC) | 28.06 | 27.04 | 29.03 | 28.88 | 27.04 | 2.81 | 100.0 | 100.0 |
| Empirical (training set) | | | | | 28.34 | 2.96 | 94.7 | 96.7 |
| **MRS-J + CFM (ours)** | | | | | 30.62 | 3.26 | 100.0 | 100.0 |
| **Exact LFM eSSVIx3 (ours)** | | | | | 29.35 ± 0.46 | 3.08 | 100.0 | 100.0 |
| **Exact LFM eSSVIx2 (ours)** | | | | | 29.16 | 3.06 | 100.0 | 100.0 |
| **Exact LFM eSSVIx3 + VIX (ours)** | | | | | 7.75 ± 0.04 | 0.56 | 100.0 | 100.0 |
| **Exact LFM eSSVIx2 + VIX (ours)** | | | | | 7.84 | 0.58 | 100.0 | 100.0 |

Bootstrap 95% intervals of W1(ours) − W1(base model), best setting of each base model:

- Exact LFM eSSVIx3 vs Empirical (Empirical): +1.58 [-4.99, +8.83]
- Exact LFM eSSVIx3 vs CTMC-VAE (VAE_NJZB_b10_z3_posterior): +5.49 [-1.12, +11.82]
- Exact LFM eSSVIx3 vs CTMC-CVAE (CVAE_NJZB_b1_z10_posterior): +21.52 [+16.67, +26.18]
- Exact LFM eSSVIx3 vs DE-JD-VAE (VAE_DEJD_b10_z3_posterior): +6.25 [+0.25, +13.41]
- Exact LFM eSSVIx3 vs GM-JD-VAE (VAE_GMJD_b10_z10_posterior): +6.68 [-0.56, +13.24]
- Exact LFM eSSVIx3 vs CGMY/KoBoL-VAE (VAE_CGMY_b10_z15_posterior): +5.38 [-1.02, +11.18]
- Exact LFM eSSVIx3 vs IV-VAE (VAE_IV_b10_z3_posterior): +2.03 [-4.69, +8.05]
- Exact LFM eSSVIx3 vs PCA+KDE (PCA_NJZB_k5): +2.50 [-2.59, +9.22]
- Exact LFM eSSVIx3 + VIX vs Empirical (Empirical): -20.04 [-23.89, -15.79]
- Exact LFM eSSVIx3 + VIX vs CTMC-VAE (VAE_NJZB_b10_z3_posterior): -15.99 [-20.18, -11.77]
- Exact LFM eSSVIx3 + VIX vs CTMC-CVAE (CVAE_NJZB_b1_z10_posterior): -0.02 [-0.57, +0.55]
- Exact LFM eSSVIx3 + VIX vs DE-JD-VAE (VAE_DEJD_b10_z3_posterior): -15.15 [-19.23, -11.57]
- Exact LFM eSSVIx3 + VIX vs GM-JD-VAE (VAE_GMJD_b10_z10_posterior): -15.61 [-21.08, -10.81]
- Exact LFM eSSVIx3 + VIX vs CGMY/KoBoL-VAE (VAE_CGMY_b10_z15_posterior): -16.40 [-20.41, -12.19]
- Exact LFM eSSVIx3 + VIX vs IV-VAE (VAE_IV_b10_z3_posterior): -20.00 [-25.19, -15.43]
- Exact LFM eSSVIx3 + VIX vs PCA+KDE (PCA_NJZB_k5): -18.99 [-23.13, -14.42]

**SPY: base paper's held-out protocol** (multivariate W1 to the test set, vol points; 502 train / 506 test surfaces; real test valid 17.8%).

| Model | z=3 | z=5 | z=10 | z=15 | Best | SWD (best) | Valid % | Calendar % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CTMC-CVAE (VIX) | 68.18 | 68.06 | 67.41 | 67.61 | 65.49 | 2.15 | 98.8 | 98.8 |
| CTMC-VAE | 91.39 | 93.10 | 93.78 | 95.24 | 89.29 | 3.00 | 100.0 | 100.0 |
| DE-JD-VAE | 66.26 | 67.02 | 68.55 | 66.68 | 63.63 | 2.02 | 100.0 | 100.0 |
| GM-JD-VAE | 66.43 | 67.72 | 65.58 | 65.78 | 62.63 | 2.01 | 100.0 | 100.0 |
| CGMY/KoBoL-VAE | 67.32 | 70.70 | 70.83 | 67.90 | 63.99 | 2.09 | 100.0 | 100.0 |
| IV-VAE | 67.60 | 66.41 | 67.50 | 67.84 | 65.50 | 2.13 | 4.8 | 89.1 |
| PCA+KDE (CTMC) | 87.22 | 89.68 | 90.29 | 87.57 | 87.22 | 2.92 | 100.0 | 100.0 |
| Empirical (training set) | | | | | 64.84 | 2.07 | 15.0 | 100.0 |
| **MRS-J + CFM (ours)** | | | | | 68.06 | 2.31 | 100.0 | 100.0 |
| **Exact LFM eSSVIx3 (ours)** | | | | | 62.51 ± 3.11 | 2.00 | 100.0 | 100.0 |
| **Exact LFM eSSVIx2 (ours)** | | | | | 62.87 | 1.98 | 100.0 | 100.0 |
| **Exact LFM eSSVIx3 + VIX (ours)** | | | | | 37.67 ± 0.21 | 1.08 | 100.0 | 100.0 |
| **Exact LFM eSSVIx2 + VIX (ours)** | | | | | 39.88 | 1.14 | 100.0 | 100.0 |

Bootstrap 95% intervals of W1(ours) − W1(base model), best setting of each base model:

- Exact LFM eSSVIx3 vs Empirical (Empirical): -8.98 [-20.30, +5.49]
- Exact LFM eSSVIx3 vs CTMC-VAE (VAE_NJZB_b10_z3_posterior): -29.44 [-42.52, -16.27]
- Exact LFM eSSVIx3 vs CTMC-CVAE (CVAE_NJZB_b10_z15_posterior): -7.67 [-15.87, +3.47]
- Exact LFM eSSVIx3 vs DE-JD-VAE (VAE_DEJD_b10_z3_posterior): -3.03 [-15.04, +7.86]
- Exact LFM eSSVIx3 vs GM-JD-VAE (VAE_GMJD_b10_z15_posterior): -4.58 [-18.76, +8.08]
- Exact LFM eSSVIx3 vs CGMY/KoBoL-VAE (VAE_CGMY_b10_z15_posterior): -3.84 [-15.31, +7.94]
- Exact LFM eSSVIx3 vs IV-VAE (VAE_IV_b1_z5_posterior): -6.49 [-21.09, +7.63]
- Exact LFM eSSVIx3 vs PCA+KDE (PCA_NJZB_k3): -28.71 [-40.82, -17.92]
- Exact LFM eSSVIx3 + VIX vs Empirical (Empirical): -28.84 [-39.27, -18.73]
- Exact LFM eSSVIx3 + VIX vs CTMC-VAE (VAE_NJZB_b10_z3_posterior): -48.44 [-61.74, -38.88]
- Exact LFM eSSVIx3 + VIX vs CTMC-CVAE (CVAE_NJZB_b10_z15_posterior): -27.03 [-29.81, -22.95]
- Exact LFM eSSVIx3 + VIX vs DE-JD-VAE (VAE_DEJD_b10_z3_posterior): -22.98 [-33.10, -14.59]
- Exact LFM eSSVIx3 + VIX vs GM-JD-VAE (VAE_GMJD_b10_z15_posterior): -23.72 [-36.31, -13.71]
- Exact LFM eSSVIx3 + VIX vs CGMY/KoBoL-VAE (VAE_CGMY_b10_z15_posterior): -22.89 [-33.36, -14.78]
- Exact LFM eSSVIx3 + VIX vs IV-VAE (VAE_IV_b1_z5_posterior): -25.62 [-36.91, -14.68]
- Exact LFM eSSVIx3 + VIX vs PCA+KDE (PCA_NJZB_k3): -47.43 [-56.40, -37.47]

<!-- BP-TABLES:END -->

## Four-book risk study

<!-- VERIFIED_REMEDIATION_START -->
### Remediation release: causal risk protocol and verified artifacts

The five remediation areas are implemented: empirical reporting, checkpoint provenance, causal forecasting, engineering interfaces, and paper/financial interpretation. The unchanged historical failed runs remain available. A code repair does not turn the previously inspected 554-day period into an independent test.

The new route uses independently calibrated dates and a VAE fitted strictly before **9 June 2023**, with **1,087 representation dates**. It uses **1,027 fit pairs**, **257 validation pairs**, **1,285 refit pairs**, and **554 test-origin pairs**. Pairs crossing either boundary are purged. Missing nodes use fitting-prefix means; scalers use fitting origins; there is no future backfill or smoothed test-panel fill. Memoryless and history models share the same representation. The 21-day window ends at day t, and forecasts t+1 after the close.

Noise is selected only on pre-test validation from **0.5, 1.0, 1.5**, minimising decoded surface CRPS in vol points plus return CRPS in percent. Every candidate has 6,000 flow steps; the selected setting is refitted for 6,000 steps. The representation uses 1,500 calibration steps and 1,200 VAE epochs with no calibration-anchor loss. Forecasting uses 1,000 scenarios/day, seed 100, day batches of 8, and 32 Heun steps. Representation VAE optimisation uses the CPU after timing-only profiling showed substantially faster small-kernel pricing inversion; calibration, flow fitting and risk evaluation use CUDA. The earlier incomplete GPU VAE attempt is retained as an interrupted log and produced no validation/test outputs. Architecture, epochs, splits and selection grid were unchanged before test forecasting. This local protocol is separate from the older 40k-step Kaggle flow.

Every result below is regenerated by `python scripts/update_verified_docs.py` from the named forecast arrays. The causal runs are **retrospective reused-holdout evaluations**. FZ0 is not clipped: a nonpositive loss-ES forecast makes this aggregate undefined and its count is reported. Historical and causal rows differ in representation/preprocessing and are not a matched independent ranking.

| Artifact / VaR level | Straddle k/n (p) | Reversal k/n (p) | Calendar k/n (p) | Tail k/n (p) |
|---|---:|---:|---:|---:|
| Historical memoryless / 99.0% | 4/554 (0.489) | 9/554 (0.1754) | 0/554 (0.0008468) | 9/554 (0.1754) |
| Historical memoryless / 97.5% | 9/554 (0.1589) | 15/554 (0.7574) | 1/554 (5.242e-06) | 16/554 (0.5679) |
| Historical history refit / 99.0% | 14/554 (0.002462) | 23/554 (2.422e-08) | 5/554 (0.8146) | 23/554 (2.422e-08) |
| Historical history refit / 97.5% | 25/554 (0.006304) | 34/554 (3.483e-06) | 13/554 (0.8152) | 35/554 (1.293e-06) |
| Historical saved 40k flow / 99.0% | 281/554 (0) | 265/554 (0) | 306/554 (0) | 249/554 (0) |
| Historical saved 40k flow / 97.5% | 284/554 (1.196e-293) | 269/554 (8.686e-270) | 313/554 (0) | 252/554 (1.344e-243) |
| Historical parameter CFM / 99.0% | 12/554 (0.0169) | 9/554 (0.1754) | 8/554 (0.3246) | 14/554 (0.002462) |
| Historical parameter CFM / 97.5% | 19/554 (0.1842) | 15/554 (0.7574) | 22/554 (0.04079) | 23/554 (0.02275) |
| Historical MRS-J CFM / 99.0% | 10/554 (0.08705) | 8/554 (0.3246) | 21/554 (4.456e-07) | 9/554 (0.1754) |
| Historical MRS-J CFM / 97.5% | 19/554 (0.1842) | 13/554 (0.8152) | 36/554 (4.664e-07) | 25/554 (0.006304) |
| Historical grid keep / 99.0% | 10/554 (0.08705) | 9/554 (0.1754) | 3/554 (0.2348) | 8/554 (0.3246) |
| Historical grid keep / 97.5% | 18/554 (0.28) | 15/554 (0.7574) | 8/554 (0.08421) | 15/554 (0.7574) |
| Historical grid discard / 99.0% | 12/525 (0.01123) | 10/525 (0.064) | 6/525 (0.7477) | 11/525 (0.02786) |
| Historical grid discard / 97.5% | 20/525 (0.07403) | 16/525 (0.4369) | 11/525 (0.5413) | 23/525 (0.01244) |
| Historical FHS / 99.0% | 5/554 (0.8146) | 6/554 (0.8463) | 2/554 (0.08187) | 7/554 (0.5492) |
| Historical FHS / 97.5% | 15/554 (0.7574) | 13/554 (0.8152) | 5/554 (0.005659) | 20/554 (0.1162) |
| Causal memoryless / 99.0% | 7/554 (0.5492) | 10/554 (0.08705) | 4/554 (0.489) | 11/554 (0.03985) |
| Causal memoryless / 97.5% | 13/554 (0.8152) | 17/554 (0.4075) | 8/554 (0.08421) | 15/554 (0.7574) |
| Causal history / 99.0% | 252/554 (0) | 187/554 (4.292e-224) | 271/554 (0) | 244/554 (0) |
| Causal history / 97.5% | 263/554 (1.931e-260) | 197/554 (3.346e-165) | 279/554 (1.288e-285) | 253/554 (4.102e-245) |

| Artifact / VaR level | Straddle FZ0 | Reversal FZ0 | Calendar FZ0 | Tail FZ0 |
|---|---:|---:|---:|---:|
| Historical memoryless / 99.0% | 5.6536 | 5.1011 | 5.0417 | 6.2303 |
| Historical memoryless / 97.5% | 5.3621 | 4.4345 | 4.6253 | 5.7938 |
| Historical history refit / 99.0% | 6.0204 | 6.8291 | Undefined (1 domain failures) | Undefined (1 domain failures) |
| Historical history refit / 97.5% | 5.7201 | 5.4932 | Undefined (1 domain failures) | Undefined (1 domain failures) |
| Historical saved 40k flow / 99.0% | Undefined (362 domain failures) | Undefined (325 domain failures) | Undefined (357 domain failures) | Undefined (378 domain failures) |
| Historical saved 40k flow / 97.5% | Undefined (368 domain failures) | Undefined (327 domain failures) | Undefined (364 domain failures) | Undefined (380 domain failures) |
| Historical parameter CFM / 99.0% | 5.9157 | 5.1358 | 4.7028 | 7.1967 |
| Historical parameter CFM / 97.5% | 5.4840 | 4.4480 | 4.4375 | 6.1954 |
| Historical MRS-J CFM / 99.0% | 5.4853 | 4.8921 | 5.4934 | 6.4183 |
| Historical MRS-J CFM / 97.5% | 5.2206 | 4.3686 | 4.9650 | 5.7616 |
| Historical grid keep / 99.0% | 5.8315 | 4.8395 | 4.5673 | Undefined (1 domain failures) |
| Historical grid keep / 97.5% | 5.4050 | 4.2773 | 4.2199 | Undefined (1 domain failures) |
| Historical grid discard / 99.0% | 6.0330 | 5.1767 | 4.5267 | 7.3582 |
| Historical grid discard / 97.5% | 5.5855 | 4.4777 | 4.2061 | 6.3153 |
| Historical FHS / 99.0% | 5.7898 | 4.8992 | 4.6333 | 7.0191 |
| Historical FHS / 97.5% | 5.4418 | 4.4214 | 4.2896 | 6.2484 |
| Causal memoryless / 99.0% | 5.6594 | 4.7927 | 5.1206 | Undefined (1 domain failures) |
| Causal memoryless / 97.5% | 5.3553 | 4.2637 | 4.8250 | Undefined (2 domain failures) |
| Causal history / 99.0% | Undefined (266 domain failures) | Undefined (178 domain failures) | Undefined (316 domain failures) | Undefined (313 domain failures) |
| Causal history / 97.5% | Undefined (283 domain failures) | Undefined (200 domain failures) | Undefined (331 domain failures) | Undefined (330 domain failures) |

| Causal refit | Selected noise | Validation surface / return CRPS | Numerical static validity | Test origins |
|---|---:|---:|---:|---:|
| Memoryless | 1 | 0.5517 / 0.4052 | 99.9989% | 554 |
| History | 1.5 | 0.7524 / 0.6178 | 100.0000% | 554 |

Current bundles and forecasts live under `results/verified/memoryless_seed0/` and `results/verified/history_seed0/`. Each run contains `checkpoint.pt`, `selection.json`, `forecasts.npz`, `risk_results.json`, and `manifest.json`. The memoryless run also contains the shared `representation.pt`. Manifests record checkpoint/data/source hashes, versions, arguments and the retrospective status. Output directories must be new. Old checkpoints are rejected by the new saved-bundle evaluation CLI because their causal metadata and transform contracts differ.

```powershell
# Run from the repository root, after activating viraj.
# Use NEW directory names when reproducing: existing runs are immutable.
arbfreeivs-risk train --out results/verified/reproduce_memoryless --device cuda
arbfreeivs-risk train --out results/verified/reproduce_history --device cuda --cond-history --representation results/verified/reproduce_memoryless/representation.pt
arbfreeivs-risk evaluate --checkpoint results/verified/reproduce_history/checkpoint.pt --out results/verified/reproduce_saved_evaluation --device cuda
arbfreeivs-eval --forecast results/verified/reproduce_saved_evaluation/forecasts.npz --out results/verified/reproduce_saved_scores.json
```

Equivalent source entry point: `python scripts/run_risk_v2.py train ...` or `evaluate ...`. `train` explicitly fits a new risk model; `evaluate` strictly restores the saved model/scalers without training. There is no implicit encoder-only refit. Use `--max-days 8` only for a clearly labelled smoke evaluation; full assessment uses all eligible dates. `protocols/causal_risk_v1.json` records the protocol frozen before the new test outputs were inspected.

Verification logs are in `docs/independent_audit/evidence/remediation_*.txt`. The full pytest suite, executable notebook, dashboard app test, installed CLIs, isolated wheel import, saved-model replay and paper build are reported in [remediation notes](docs/REMEDIATION.md). No additional training configuration is selected after inspecting the new test counts.

<!-- VERIFIED_REMEDIATION_END -->







### Actual positions and exposures

Each book opens fixed strikes at a close, ages maturities and reprices under joint return/surface scenarios. P&L is in index-point units; multipliers, costs, margin and liquidity are omitted. Repricing uses a 5% carry proxy. The code does not dynamically solve delta-based strikes.

| Book | Implemented position | Economic risk |
|---|---|---|
| Short 1M ATM straddle | Sell one call and put at tenor index 2, x index 5 | Short gamma/vega; large moves and volatility jumps hurt |
| 1W risk reversal | Buy x=−0.30 put, sell x=+0.18 call | Skew and directional asymmetry; **not solved 25-delta** |
| 3M/1M calendar | Buy 3M straddle, sell 1M straddle | Relative term dynamics; gamma/vega do not cancel exactly |
| Tail-put seller | Sell x=−0.30 puts at **all six tenors** | Left-tail, skew and maturity risk; **not 1M-only 10-delta** |

### Historical memoryless comparison, independently recomputed

The following is from `c5a5ee1`'s stored `VE`/`REAL` forecasts. Each cell is **k/n (Kupiec p)** at 99%; the retrospective-calibration qualification still applies.

| Method | Straddle | Reversal | Calendar | Tail puts |
|---|---:|---:|---:|---:|
| Exact LFM, memoryless latent | 4/554 (.489) | 9/554 (.175) | 0/554 (~.00085) | 9/554 (.175) |
| eSSVI ×2 parameter CFM | 12/554 (.017) | 9/554 (.175) | 8/554 (.325) | 14/554 (.00246) |
| Exact pool, post hoc | 7/554 (.549) | 8/554 (.325) | 1/554 (.017) | 12/554 (.017) |
| MRS-J parameter CFM | 10/554 (.087) | 8/554 (.325) | 21/554 (<.000001) | 9/554 (.175) |
| Grid CFM, keep invalid | 10/554 (.087) | 9/554 (.175) | 3/554 (.235) | 8/554 (.325) |
| Grid CFM, discard invalid | 12/525 (.011) | 10/525 (.064) | 6/525 (.748) | 11/525 (.028) |
| Filtered historical simulation | 5/554 (.815) | 6/554 (.846) | 2/554 (.082) | 7/554 (.549) |

Risk-scenario grid validity is **85.015%**, different from unconditional grid generation. Discarding also reduces usable dates from 554 to 525. It worsens straddle/tail coverage and improves calendar coverage; selection of dates and scenarios are confounded. Use common dates and controlled resampling before describing this as a clean causal tail-bias estimate.

| Historical FZ0 at 99% | Straddle | Reversal | Calendar | Tail |
|---|---:|---:|---:|---:|
| Memoryless Exact | 5.65 | 5.10 | 5.04 | 6.23 |
| Parameter CFM | 5.92 | 5.14 | 4.70 | 7.20 |
| Pool | 5.64 | 5.14 | 4.77 | 6.48 |
| MRS-J | 5.49 | 4.89 | 5.49 | 6.42 |
| Grid keep | 5.83 | 4.84 | 4.57 | 6.35 |
| Grid discard | 6.03 | 5.18 | 4.53 | 7.36 |
| FHS | 5.79 | 4.90 | 4.63 | 7.02 |

At 97.5%, historical memoryless Exact counts are **9,15,1,16**; FHS counts are **15,13,5,20**. Their calendars fail at that confidence level. Historical MCS non-exclusions do not establish equivalence and cannot be transferred to a different history model.

### History results and independent live runs

Worker `task-620` swept noise **0.25,0.50,0.75,1.00** directly on all 554 test outcomes, yielding calendar counts **151,72,18,6**. `task-713` then reported **14,24,6,23** with 500 scenarios/day: only calendar passes. That p=.846318 is a genuine exploratory statistic, not independent untouched-test validation.

The preserved historical `results/risk_v2/risk_results.json` reflects a different collapsed flow evaluation: exact-LFM counts **291,294,305,255**, all p-values numerically zero. The removed passing history rows could not be reconstructed from this JSON. Audit forecasts are kept separately rather than relabelling the existing run.

Fresh audit runs, **1,000 scenarios/day, n=554**. Cells show **k (Kupiec p)**; all three runs have 100% static scenario validity under the discrete battery.

| Run / confidence | Straddle | Reversal | Calendar | Tail |
|---|---:|---:|---:|---:|
| Fresh memoryless, 6k refit / 99% | 5 (0.814638) | 9 (0.175419) | 1 (0.017028) | 8 (0.32463) |
| Fresh memoryless, 6k refit / 97.5% | 12 (0.606541) | 15 (0.757422) | 1 (5.2421e-06) | 16 (0.567857) |
| Fresh history encoder + 6k refit / 99% | 14 (0.00246158) | 23 (2.42208e-08) | 5 (0.814638) | 23 (2.42208e-08) |
| Fresh history encoder + 6k refit / 97.5% | 25 (0.00630397) | 34 (3.48277e-06) | 13 (0.815237) | 35 (1.29302e-06) |
| Saved 40k history flow / 99% | 281 (0) | 265 (0) | 306 (0) | 249 (0) |
| Saved 40k history flow / 97.5% | 284 (1.19632e-293) | 269 (8.68579e-270) | 313 (0) | 252 (1.34384e-243) |

Fresh **99% FZ0** values from the same runs (the code's clipping convention):

| Run | Straddle | Reversal | Calendar | Tail |
|---|---:|---:|---:|---:|
| Fresh memoryless, 6k refit | 5.692 | 5.10024 | 5.02795 | 6.45951 |
| Fresh history encoder + 6k refit | 6.0204 | 6.82908 | 4.66232 | 9.59857 |
| Saved 40k history flow | 1.14852e+11 | 5.40758e+10 | 3.91162e+10 | 1.43736e+11 |

FZ0 domain diagnostics: 99% nonpositive-ES forecast counts, ordered straddle/reversal/calendar/tail, are **memoryless: [0, 0, 0, 0]**; **history-refit: [0, 0, 1, 1]**; **saved-history: [362, 325, 357, 378]**. Saved-history's enormous clipped scores are not ordinary valid-domain tail-score comparisons. These runs are diagnostic on an already inspected test period, not a fresh holdout.

Reproduce with `python docs/independent_audit/reproduce_risk.py MODE --n-scen 1000`. Per-day forecasts are saved as `evidence/MODE_forecast.npz`; full logs and score JSONs are retained beside them.

The saved large flow and refitted small flow are different evaluations. Scenario count, seed resets, batching, random-stream consumption and library/GPU versions can move a few exceptions. No audited exact configuration establishes an independent simultaneous four-book pass; this finite audit cannot exclude some other configuration's existence.

To establish a defensible next result: freeze forecasting origin, causal state calibration and score definitions; select noise inside chronological validation folds using proper scores across all books; refit transformations per fold; purge cutoff-crossing targets; lock checkpoint/scalers/sampler; then evaluate a new untouched period. Preserve per-day forecasts and all data/source/checkpoint hashes. A pass found by searching the already inspected 554 days remains exploratory.

## Repository and artifact guide

```text
FYP/                              # git repository and command working directory
├── niftyvol/                     # substantive implementation
│   ├── surface.py, black.py      # surface construction and Black formulas
│   ├── models.py, calibrate.py   # MRS-J/NJZB, COS, panel fitting
│   ├── essvi.py, mixture.py      # global constraints and shared price mixtures
│   ├── generative.py            # VAE, CFM, GRU, scalers, penalties
│   ├── exact_lfm.py, training.py # exact surface VAE and training/export
│   ├── causal.py, risk.py        # independent daily fitting, splits, pricing/scores
│   ├── checkpoints.py           # matching model/transform restoration
│   ├── risk_pipeline.py         # explicit causal train/evaluate backend
│   ├── publication.py           # actual-forecast risk tables and figures
│   └── arbitrage.py, protocol.py, metrics.py, eda.py
├── arbfreeivs/                   # public alias and packaged CLI entry functions
├── scripts/                     # data, experiment, export and publication commands
├── baselines/                   # public-code adaptation wrappers
├── data/{raw,processed,external}/# raw quotes, derived grids/features, SPY cube
├── models/                      # exported Phase 1 models and history ×2 models
├── results/
│   ├── calibration/             # fitted U, IV grids, summaries and dates
│   ├── generation/              # Phase 1 comparisons
│   ├── generation_v2/           # exact unconditional models/ablations
│   ├── spy/                     # exact models and baseline-specific subfolders
│   ├── risk/                    # Phase 1 forecasts and realized P&L
│   ├── risk_v2/                 # preserved historical Phase 3 results
│   ├── verified/                # new causal bundles, forecasts and hash manifests
│   ├── archive/                 # earlier collapsed/failed risk runs
│   └── logs/                    # historical experiment logs
├── tests/                       # unittest suites and standalone numerical scripts
├── notebooks/                   # 01–07; 07 executes actual decoder and risk scoring
├── kaggle/{k_job,k_job2,k_cpu}/  # launchers and kernel metadata
├── kaggle/notebooks/            # historical source/metadata/log snapshots
├── kaggle/out_job/              # October 16 outputs and evaluation-crash logs
├── kaggle/repo_ds/              # generated staging mirror
├── paper/{survey,research_paper}/# sources, figures, tables and PDF
├── docs/audit_and_roadmap/       # earlier agent reports, requiring verification
├── docs/independent_audit/       # audit report, harnesses and evidence
├── reference/                   # reference/pricer support
├── figures/                     # report/dashboard figures
├── protocols/                   # pre-test frozen experimental configuration
├── environment/                 # verified versions and baseline source revisions
├── app.py, pyproject.toml, requirements.txt, README.md, REPORT.md
../baselines_src/                # sibling public repositories required by wrappers
../ArbFreeIV-VAE/                 # reference source checkout
../ArbFreeIVS_Survey_Overleaf/     # foundational docs and paper mirror
../viraj/                        # existing Python environment
```

[repository_inventory.tsv](docs/independent_audit/repository_inventory.tsv) lists 510 non-staging/non-cache files and sizes. [checkpoints.json](docs/independent_audit/evidence/checkpoints.json) records primary checkpoint hashes/configs/shapes; [all_checkpoint_inventory.json](docs/independent_audit/evidence/all_checkpoint_inventory.json) recursively inspects **45 checkpoint files**, including baseline and Kaggle-output copies. Load success and weights do not independently certify a training history; configs must be paired with logs.

### Scripts

| Files | Purpose |
|---|---|
| `download_nse.py`, `build_surfaces.py`, `data_audit.py` | Fetch NSE inputs; construct grids; audit and compute features |
| `spy_to_optionsdx_txt.py` | Convert local SPY parquet files; does not acquire the dataset |
| `run_calibration.py`, `calibrate_essvi.py` | Structural COS and eSSVI/mixture fitting |
| `run_generative.py`, `run_generative_v2.py` | Phase 1 comparisons and exact parameter-density experiments |
| `run_exact_lfm.py`, `ablate_latent_fm.py` | Exact VAE/latent-flow training and ablation |
| `run_risk.py`, `run_risk_v2.py` | Conditional risk forecasts, aggregation and statistical tests |
| `train_export_models.py`, `verify_models.py` | Phase 1 checkpoint export and verification |
| `make_results.py`, `make_results_v2.py`, `make_report_figures.py`, `figures_data.py` | Regenerate publication tables/figures; mutate artifacts |
| `noise_floors.py`, `spy_reference_eval.py` | Resampler and persistence/fitted-reference controls |
| `build_notebooks.py`, `build_exact_lfm_notebook.py` | Notebook generators; 07 computes actual decoder/risk results |
| `build_paper_refs.py`, `check_tex.py` | Bibliography support and static LaTeX checks |
| `stage_code.py`, `stage_kaggle_repo.py` | Kaggle staging |
| `monitor_job.py`, `poll_ds.py` | Remote polling; credentials/network required |
| `baselines/run_{bajalica_lfm,diffusion,volgan,asd}.py` | Adapted public neural baselines |
| `scripts/risk_sigma.json` | Historical config; distinct from per-run selection files |

### Checkpoint and result identities

Phase 1 exports: `theta_{VAE,CFM}_{MRSJ,NJZB}.pt`, `grid_VAE_penalty.pt`, `grid_latentFM.pt`, `grid_CFM.pt`, `cond_theta_CFM_MRSJ.pt`, `cond_grid_CFM.pt`. They use `kind`, `state_dict`, `config`, `standardisers`. Exact files normally use `vae`, `fm`, `latent_std`, `config`, `y_stats`.

| History checkpoint | Verified identity |
|---|---|
| `models/ExactLFM_ESSVIx2_z6_hist21_complete_fm512.pt` | Kaggle NIFTY ×2; 21,289,268 bytes |
| `models/SPY_ExactLFM_ESSVIx2_z6_hist21_fm512.pt` | Kaggle SPY ×2; 21,824,207 bytes |
| Same NIFTY filename under `results/generation_v2/` | Different local weights; not the exported Kaggle model |
| `models/manifest.json` | Hash inventory of the 11 existing exported checkpoints; no nonexistent ×3-history entry |

History files include `encoder`, equal `cfm`/`fm` flow aliases, `Sz`, `dSz`, `F_std`, `hist_len`, `ret_scale`, `config`. Each has **52,160 encoder** and **5,060,103 flow** parameters. The NIFTY VAE is tensor-identical to the old ×2 VAE, consistent with same-seed retraining; the history flow is different. Checkpoints lack complete optimizer/scheduler/random-state resume histories. ASD's intentional −infinity causal-mask buffers are the only nonfinite tensors found by recursive inspection; they are not corrupted weights.

Calibration NPZ schema: `U`, `iv_fit`, `iv_mkt`, dates and axes. Generation NPZ: usually `iv`, a saved subset. Risk NPZ: `days`, `VE`, `REAL`, `VALID`, sometimes `methods`; `VE` axes are date ×book ×method ×`[VaR99,ES99,VaR97.5,ES97.5]`. JSON stores statistics by book/level/method. Date counts and coordinate systems must be read from the file, not guessed from names.

Notebooks are `01_data_pipeline.ipynb`, `02_eda.ipynb`, `03_pricer_and_calibration.ipynb`, `04_generative_models.ipynb`, `05_risk_backtest.ipynb`, `06_paper_tables_and_figures.ipynb` and `07_exact_latent_flow_matching.ipynb`. Notebook 07 now loads `config`, restores a matching decoder, actually decodes 100 latent samples, runs the numerical battery, and derives both risk levels from real forecast arrays. Its five code cells were executed in `viraj`; it does not print inserted passing counts.

Tests: `test_e2e_suite.py` (20 unittest cases), `test_causal_encoder_stress.py` (10), `test_empirical_challenger.py` (6), `test_temporal_conditioning.py` (four script-invoked function checks). `test_adversarial_oracle.py` and `test_adversarial_deep_dive.py` are additional diagnostics. `validate_pricer.py`, `adversarial_calendar.py`, `diag_grad.py` cover pricing, counterexamples and gradients. Fixed-count Kupiec tests validate the formula, not actual model hits.

Paper: `main.tex` assembles `sec_intro`, `sec_related`, `sec_data`, `sec_method`, `sec_setup`, `sec_results`, `sec_risk`, `sec_discussion`; `preamble.tex` formats; `refs.tex` cites. Tables are `tab_decoders`, `tab_nifty`, `tab_spy`, `tab_spyref`, `tab_ablation`, `tab_noise`, `tab_risk`. Figures cover inputs, calibration, shapes and risk. The separate Overleaf research folder duplicates the audited main/method/risk/table/PDF files; it is not independent evidence.

## Environment and installation

Audit hardware: Windows, Python 3.13, PyTorch **2.14.0+cu130**, **RTX 3050 6GB Laptop GPU**, CUDA available. Earlier notebooks use Python 3.12 on Kaggle. GPU training/calibration is recommended; CPU supports small checks and archived statistics. Batched full-horizon risk runs fit this 6GB GPU; SPY diffusion requires more memory or chunking.

```powershell
Set-Location D:\VIRAJ\VJTI\FYP\FYP
& ..\viraj\Scripts\Activate.ps1
python -c "import sys,torch; print(sys.executable); print(torch.__version__,torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
python -m pip install streamlit plotly
```

Without activation, replace `python` by `..\viraj\Scripts\python.exe`. On a new machine, create `..\viraj` with `py -3.13 -m venv ..\viraj` only if absent, then install a driver-compatible CUDA PyTorch build. Do not replace a working environment. A venv does not install NVIDIA drivers.

Requirements provide compatibility bounds. The verified environment and sibling baseline source revisions are recorded in `environment/verified-2026-10-20.json`; they describe this machine, not a cross-platform CUDA lock. Third-party baselines require their own source checkouts/dependencies; ASD needs `ema-pytorch`. Install `python -m pip install -e ".[dev,dashboard]"` to get the tested CLIs, notebook/test dependencies and dashboard. Both console commands have import-safe `main` functions inside the distributed package; the wheel was checked outside the source checkout.

### Pinned baseline source checkouts

On a fresh workspace, create the sibling source folders with the public repositories and revisions actually observed in this audit. Run these commands from the FYP repository root. Existing modified checkouts should be preserved; use separate clones for reproduction.

```powershell
git clone https://github.com/DusBaja/ivs_path_generation.git ../baselines_src/ivs_path_generation
git -C ../baselines_src/ivs_path_generation checkout d4f5f4e4f9b173aa8e554bf184eb795d414e9923
git clone https://github.com/milenavuletic/VolGAN.git ../baselines_src/VolGAN
git -C ../baselines_src/VolGAN checkout a93f63362f2540954743ceded4f11ca1f14a9e6b
git clone https://github.com/Austinjinc/diffusion-paper-code.git ../baselines_src/diffusion-paper-code
git -C ../baselines_src/diffusion-paper-code checkout f6e5c78df5004b03300d2f50dd92cb54efad0115
git clone https://github.com/yinbinhan/volatility-surface-simulation.git ../baselines_src/volatility-surface-simulation
git -C ../baselines_src/volatility-surface-simulation checkout 9ba265ecbf32979d970b9beab7dfde3585163509
```

The wrappers under `baselines/` describe additional dependencies and changes to each original algorithm. These pinned source revisions plus the stored input cube and wrapper code identify this experiment; they do not imply identical results to the papers' different datasets. `python scripts/refresh_checkpoint_manifest.py` rebuilds the exported-checkpoint hash inventory after intentional model exports.

## Local execution and reproduction

Commands are grounded in current parsers and file layout. The audit ran the risk harness, standalone tests, saved-sample batteries and LaTeX build; it did **not** repeat all preprocessing or long baseline trainings. Several original scripts overwrite outputs. Use separate tags/checkouts and preserve historical results.

### Data preparation

```powershell
python scripts/download_nse.py --start 2019-01-01 --end 2026-09-25 --workers 6
python scripts/build_surfaces.py --symbol NIFTY --procs 4
python scripts/data_audit.py
```

Downloads need working NSE endpoints; existing raw parquet files can be reused. The audit script writes `features_NIFTY.parquet` and `audit_NIFTY.json`.

Place legitimately obtained `spy_eod_2020.parquet`–`spy_eod_2023.parquet` under `data/external/spy_optionsdx/`. Preserve/create aligned `cube/spy_underlying.csv` with `QUOTE_DATE` and `close`; the converter does not create that price file.

```powershell
python scripts/spy_to_optionsdx_txt.py --years 2020 2021 2022 2023
python ../baselines_src/ivs_path_generation/src/constructor_surface_cube.py --input-format spx-txt --data-dir data/external/spy_optionsdx/txt --out data/external/spy_optionsdx/cube/vol_surface_spy_bajalica.npz --nm 32 --nt 16 --t-min 7 --t-max 365
```

`spx-txt` names the input format; our underlying is SPY. Exact historical cube reconstruction additionally requires the archived constructor revision and fit settings; numerical versions can affect optimization.

### Calibrate and train

```powershell
python scripts/calibrate_essvi.py --market nifty --mix 1 --gamma 3e-5 --steps 3000
python scripts/calibrate_essvi.py --market nifty --mix 2 --gamma 3e-5 --steps 3000 --init_from results/calibration/calib_NIFTY_ESSVI_g3e-05.npz
python scripts/calibrate_essvi.py --market nifty --mix 3 --gamma 3e-5 --steps 3000 --init_from results/calibration/calib_NIFTY_ESSVI_g3e-05.npz
python scripts/calibrate_essvi.py --market spy --mix 1 --gamma 3e-5 --steps 3000
python scripts/calibrate_essvi.py --market spy --mix 2 --gamma 3e-5 --steps 3000 --init_from results/spy/calib_SPY_ESSVI_g3e-05.npz
python scripts/calibrate_essvi.py --market spy --mix 3 --gamma 3e-5 --steps 3000 --init_from results/spy/calib_SPY_ESSVI_g3e-05.npz
python scripts/run_exact_lfm.py --market nifty --calib results/calibration/calib_NIFTY_ESSVIx3_g3e-05.npz --mix 3 --latent 6 --complete_only --epochs 1200 --fm_hidden 512 --fm_depth 6 --fm_steps 40000 --fm_lr 3e-4 --tag ExactLFM_ESSVIx3_z6_reproduction
python scripts/run_exact_lfm.py --market spy --calib results/spy/calib_SPY_ESSVIx3_g3e-05.npz --mix 3 --latent 6 --anchor 0 --epochs 1200 --fm_hidden 512 --fm_depth 6 --fm_steps 40000 --fm_lr 3e-4 --tag SPY_ExactLFM_ESSVIx3_z6_reproduction
python scripts/run_generative_v2.py --calib results/calibration/calib_NIFTY_ESSVIx2_g3e-05.npz --mix 2 --density cfm --steps 20000 --tag ESSVIx2_CFM_reproduction
```

These reproduce retrospective calibration objectives, not repaired causal forecasting. Use explicit `--train_seed`, latent/component choices and unique tags for ablations. The training script has no generic evaluation-only CLI; avoid accidentally retraining under a saved checkpoint name.

History training example:

```powershell
python scripts/run_exact_lfm.py --market nifty --calib results/calibration/calib_NIFTY_ESSVIx2_g3e-05.npz --mix 2 --latent 6 --complete_only --epochs 1200 --fm_hidden 512 --fm_depth 6 --fm_steps 40000 --fm_lr 3e-4 --cond_history --hist_len 21 --hist_hidden 64 --hist_layers 2 --tag ExactLFM_ESSVIx2_z6_hist21_reproduction
```

SPY substitutes its calibration and `--market spy --anchor 0`. `--load_vae PATH` skips compatible VAE optimization. This route does not use the risk-refit's condition-noise training. The old Kaggle snapshot crashed after checkpoint saving; current local casts differ, and evaluation must finish before claiming new metrics.

Original structural scripts require Kaggle input paths. The audit includes a local finder adapter that preserves their numerical/training code; its two `--help` routes were executed:

```powershell
New-Item -ItemType Directory -Force results/calibration,results/generation | Out-Null
python docs/independent_audit/run_legacy_local.py run_calibration --models MRSJ,NJZB --gammas 1e-3 --steps 1200 --out results/calibration
python docs/independent_audit/run_legacy_local.py run_generative --gamma 0.001 --cfm_steps 20000 --vae_steps 8000 --n_gen 5000 --seeds 5 --out results/generation
```

Use `--quick` for small diagnostics. Full historical structural training was not repeated in this audit.

### Neural baselines

```powershell
python baselines/run_bajalica_lfm.py --epochs 1200 --n_gen 5000 --seeds 5
python baselines/run_diffusion.py --epochs 400 --seeds 5 --per_day 5
python baselines/run_volgan.py --epochs 10000 --hidden 32 --n_grad 25 --seeds 5 --per_day 5 --candidates 50
python baselines/run_asd.py --epochs 6000 --ft_steps 0 --tag asd
python baselines/run_asd.py --base_ckpt results/spy/asd/asd_base.pt --ft_steps 17 --ft_batch 16 --tag asd_lora
```

These are adapted SPY experiments. DDPM pads to 33×18 and replaces VIX return with ATM-vol return. VolGAN changes grid-related width and uses a device-safe pricing function. ASD changes grid/window counts and de-standardises reward inputs. Its 17 LoRA updates of batch 16 are below the reference 200 of batch 32; check `ft_steps_done` because a wall-time cap may stop earlier. These are transparent research adaptations, not identical original-paper replications.

### Risk reproduction without overwriting historical results

```powershell
python docs/independent_audit/collect_evidence.py
python docs/independent_audit/reproduce_risk.py archived
python docs/independent_audit/reproduce_risk.py memoryless --n-scen 1000
python docs/independent_audit/reproduce_risk.py history-refit --n-scen 1000
python docs/independent_audit/reproduce_risk.py saved-history --n-scen 1000
```

The collector contains this machine's specific PDF/log paths; use its supplied evidence or adapt those paths elsewhere. `archived` needs its commit-era NPZ snapshots. The harness reuses pricing/scenario functions with isolated dispatch/output under `docs/independent_audit/evidence/`, retains forecasts, and does not select hyperparameters on the test set. `saved-history` restores checkpoint scalers and its saved large flow; `history-refit` uses the matching Kaggle VAE/encoder and a newly trained small flow at fixed noise 1.0.

The original implicit risk dispatcher is preserved as `docs/independent_audit/evidence/legacy_run_risk_v2.py` solely for historical audit reproduction. Use the explicit new `train`/`evaluate` commands above for current work. Historical artifacts under `results/risk_v2/` are not relabelled as new causal results.

### Dashboard, notebooks and tests

```powershell
python -m streamlit run app.py
python -m jupyter lab notebooks
python tests/test_e2e_suite.py
python tests/test_causal_encoder_stress.py
python tests/test_empirical_challenger.py
python tests/test_temporal_conditioning.py
python tests/test_adversarial_oracle.py
python tests/test_adversarial_deep_dive.py
python docs/independent_audit/verify_artifacts.py
python -m unittest discover -s tests -p "test_*.py" -v
```

Install JupyterLab separately if needed. Notebook 07 and the web console compute their values from actual artifacts.

**Stage report (`report/index.html`).** A self-contained page: open it directly, with no server or network. It covers the problem, prior work, novelty, head-to-head results, the full benchmark, a live JavaScript arbitrage validator, a surface lab, the risk study and the metric audit. Rebuild with `python scripts/build_report.py`; every figure comes from the result files. Real SPY quotes are licensed, so only generated SPY surfaces are embedded. `tests/test_report.py` checks that the JavaScript battery matches Python on every embedded surface at every tolerance.

**Benchmark audit (November 2026).** `scripts/audit_benchmarks.py` recomputes every stored bank and sweeps the validity tolerance (`results/benchmark_audit.json`); `scripts/audit_fresh_draws.py` redraws the headline models from saved weights (`results/benchmark_fresh_draws.json`). All 153 cells of the paper's benchmark tables match the result files. Findings to carry forward: the real SPY cube passes 16.6% at tolerance 1e-7 but 94.5% at 1e-4, while baselines stay near 0% even at 1e-3; fresh NIFTY draws gave SWD 0.202 against the recorded 0.178, and the quoted ±0.004 is the spread between training averages, with single seeds varying by about 0.05; the stored VolGAN banks are an early-history slice, so use the run logs for their fidelity. The IV-monotonicity check labelled here and in the paper as the test of Bajalica et al. is our strict reading of their training penalty: their paper does not state the evaluation test and reports 51.2% for real SPX.

**ArbFreeIVS web console (`app.py`).** A read-only front end over the trained models and recorded results, organised as eight modules: **Overview** (headline metrics, system pipeline, fidelity-vs-validity frontier), **Surface Generator** (live inference from the saved flow and exact decoder with seed, mixture-size, batch, Heun-step and CPU/CUDA controls; opens on a fresh batch), **Surface Explorer** (every model's stored samples, observed-vs-fitted market dates, shared-weight price-space mixing), **Arbitrage Validator** (runs the static battery live on any model's samples or on observed market grids), **Benchmarks** (leaderboard with best-per-metric highlighting, metric bars, fidelity–validity scatter, shape-factor small multiples, glossary), **Model Architecture** (diagram, checkpoint configuration, decoder capacity and ablations), **Risk Engine** (VaR/ES backtest per model and book, breach markers, Kupiec verdict, coverage matrix across all models and books) and **System & Artifacts** (model registry, SHA-256 integrity verification, data inventory, documentation downloads). `?page=` and `?market=` query parameters deep-link to a module.

Run `python -m pytest tests/test_dashboard.py -q` for the console's 18 numerical/interaction cases (all eight pages in both markets, every stored sample bank, live validation, fresh inference for all six market/mixture checkpoints, risk controls, registry and hash checks). Tables and plots support CSV/NPZ exports.

On 2 November 2026 the full pytest suite passed **64 tests**, and every console page was rendered in headless Chrome in both markets with no exceptions. The 21 October suite (62 tests) is saved in [saved output](docs/verification/dashboard_full_suite_2026-10-21.txt). The earlier 20 October release passed 46 pytest tests and 42 unittest cases; the notebook executed five code cells and the previous five-tab app passed its smoke check. The isolated built wheel loaded both CLI functions outside the checkout. The empirical challenger restores the dtype instead of changing it during import; formula examples are labelled as formula checks, not model evidence. The heavier audit pricer run gave Monte Carlo max |z| 1.7034, original-pricer difference 5.50e−11 and martingale error 1.67e−14; it was not needlessly repeated for UI/reporting changes.

### Paper compilation

**Springer Nature manuscript (submission version).** `paper/springer_nature/` follows the Springer Nature journal article template (December 2024, `sn-jnl` class, `sn-mathphys-num` numbered references): one self-contained `sn-article.tex`, `sn-bibliography.bib`, `sn-jnl.cls`, the template's `bst/` folder, and every figure in `figures/`. Title: *Arbitrage-Free Implied Volatility Generation with Latent Flow Matching*. Section 4 (Methodology) opens with the architecture diagram (`figures/fig_architecture.pdf`, TikZ source in `paper/research_paper/figs_src/`); Section 6 reports our own results, Section 7 compares them with every model of the base paper on its own protocol, and Section 8 with grid-based generators. `sn-article.tex` is generated, so do not edit it directly: edit `paper/research_paper/sn_article_skeleton.tex` (front matter, abstract, declarations) or the shared section files, then rebuild:

```powershell
python scripts/build_springer_paper.py      # inlines sections, expands result macros, copies figures/
Set-Location paper/springer_nature
pdflatex sn-article.tex; bibtex sn-article; pdflatex sn-article.tex; pdflatex sn-article.tex
Set-Location ../..
```

The two-column version below is built from the same section files and is the one embedded in the blackbook.

```powershell
python scripts/check_tex.py
Set-Location paper/research_paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
Set-Location ../..
```

Local executable: `D:\VIRAJ\VJTI\FYP\viraj\TinyTeX\bin\windows\pdflatex.exe`. Use an absolute output directory if building through Python subprocess. The corrected manuscript and generated tables replace the old PDF; compilation and visual checks are recorded in the remediation log. The author block names the team (Viraj Vora, Kavya Rambhia, Swayam Shah, Mihir Katakdhond) and the supervisor, Dr. Sandeep Shingade; choose the target venue before journal submission.

The project report (blackbook) lives in `paper/blackbook/` (VJTI format: Times 12 pt, 1.5 spacing, running title and footer). Build the paper first, because Appendix A of the report embeds `paper/research_paper/main.pdf`; then run `python scripts/build_blackbook_refs.py` and `pdflatex main.tex` three times in `paper/blackbook/`. The reference builds of all three documents (Springer manuscript, two-column paper, blackbook) run on the Kaggle CPU notebook `kaggle/notebooks/basepaper/bp-latex` (TeX Live 2023).

## Kaggle GPU workflow

The stored setup runs **two independent processes**, one per T4 using `CUDA_VISIBLE_DEVICES=i%2`; it does not train one model with distributed data parallelism. Metadata enables GPUs but cannot guarantee future hardware availability.

1. Prepare processed NIFTY inputs, SPY cube/underlying CSV, calibration files and sibling sources. Configure your own Kaggle credentials; keep secrets out of source/data bundles.
2. Run `python scripts/stage_kaggle_repo.py`. It creates `kaggle/repo_ds/FYP/` and sibling baseline sources, `stage_id.txt`, local `kaggle/.stage_id`, and dataset metadata. It includes the causal package, protocols and processed inputs. The current `k_job2` causal risk chain trains memoryless then history models sequentially on one GPU to share a representation; `k_job` retains the independent two-GPU descriptive generation jobs. Historical archived launchers use older CLIs and require their original source snapshot.
3. Version the private dataset with configured credentials:

   ```powershell
   Set-Location kaggle/repo_ds
   kaggle datasets version -p . -m "Reproduction source and inputs" --dir-mode zip
   Set-Location ../..
   ```

4. Wait for the new version to be available. Set `STAGE` in the launcher to the newly generated ID; preserve the previous launcher/metadata/logs before editing `JOBS`. The mounted-stage assertion prevents stale-dataset races.
5. Choose two T4s when offered in Kaggle; mount the dataset and use `kaggle/k_job/`. The launcher copies input into `/kaggle/working/FYP`, launches command chains in parallel and exports changed results into `/kaggle/working/results_out/`. Internet is disabled in stored metadata, so dependencies must already be available or staged.
6. With credentials configured, `kaggle kernels push -p kaggle/k_job` submits the script. This audit did not submit jobs or consume remote quota.
7. Inspect both exit codes and full logs. Download outputs using `kaggle kernels output YOUR_ACCOUNT/YOUR_KERNEL -p kaggle/out_reproduction`; `kernels pull` gets code, not model outputs.
8. Verify checkpoint/source/data hashes, architecture, scalers and actual generation/risk outputs. Archive launcher, metadata, stage and logs together under `kaggle/notebooks/<run>/`. Copy verified NIFTY weights from `results_out/generation_v2/` and SPY from `results_out/spy/` to uniquely named `models/` files. Update the registry only for existing files.

**October 16 provenance:** stage `20261016-165749` ran SPY ×2 then ×3 in one chain and NIFTY ×2 then ×3 in the other. Both ×2 jobs reached 1,200 epochs and 40k steps and saved their weights, then failed with `RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float`. Because chains use `&&`, the history ×3 commands never executed. Existing unconditional ×3 results are older. A saved checkpoint proves neither successful sample evaluation nor calibrated downstream risk.

## Defensible claims and research priorities

The contribution is an expressive exact **static decoder integrated with latent density learning**, with a transparent NIFTY/SPY study. Supporting contributions include numerical pricing/calibration engineering, a scoped normalization counterexample, adaptation records, empirical noise/persistence controls and analysis of scenario-filtering/risk effects.

| Vulnerable claim | Defensible replacement |
|---|---|
| First exact IVS generator / first exact generator with VaR | A latent-flow generator with globally constrained eSSVI price mixtures, evaluated on NIFTY and SPY |
| New general convex-mixture theorem | Application of convexity of the static admissible-price set |
| All baselines have 0% validity | Adapted SPY samples fail this strict whole-surface battery; NIFTY grid models achieve 94.6–97.4% |
| Exact at every strike and maturity | Mathematical validity across strikes at listed maturities; numerical interpolation/extrapolation require additional control |
| History passes all four books | Exploratory history refit improves calendar coverage while under-covering other books |
| Zero future gradient proves zero leakage | Encoder inputs are causal; preprocessing and model selection need separate checks |
| Discarding invalidity is universally harmful | Selected books worsened in this experiment; dates/scenarios and book exposures matter |
| No significant difference means no accuracy cost | The tests did not detect a difference at the stated level |
| Closest arbitrage-free reference | A locally optimized projection into the chosen mixture family |
| First comprehensive NIFTY benchmark | A reproducible NIFTY study alongside SPY; broad priority not established |

The reporting, provenance, causal-pipeline and interface repairs are implemented. Remaining research priorities are a genuinely untouched assessment, matched conditional baselines, more training seeds and a proved/tested maturity interpolation policy. The dispersion trade-off is a hypothesis supported by the exploratory results, not a settled mechanism. This is a defensible FYP research prototype; journal acceptance and production readiness are not established by a green software suite.
