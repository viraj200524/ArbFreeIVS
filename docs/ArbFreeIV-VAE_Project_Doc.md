# ArbFreeIV-VAE — Project Document

**Generating arbitrage-free implied volatility surfaces via SDE-parameter VAEs**

*Prepared: August 2026*

---

## 1. The Idea in Plain Words

### 1.1 What is an implied volatility surface?

An option's price can be converted into a single number called **implied volatility (IV)** — the volatility you'd have to plug into Black–Scholes to reproduce the market price. Plot IV against *strike* (or moneyness) and *time to expiry*, and you get a 3D sheet: the **implied volatility surface (IVS)**.

Every options desk on earth looks at this surface daily. It's how you price exotics, mark a book, compute Greeks, and run risk.

### 1.2 What is "arbitrage-free"?

Not every surface you can draw is a *legal* surface. Some shapes imply free money. Three classic violations:

| Violation | Plain meaning | Underlying condition |
|---|---|---|
| **Butterfly arbitrage** | The implied probability density goes negative | Prices must be convex in strike |
| **Calendar-spread arbitrage** | A longer-dated option is cheaper than a shorter one | Total variance must be non-decreasing in maturity |
| **Call-spread / bound violations** | Prices outside no-arbitrage bounds | Price monotone decreasing in strike, within $[(S-K)^+, S]$ |

If your generated surface breaks these, it's worthless for pricing — you can't put it in a risk system, because it corresponds to no coherent probability model of the world.

### 1.3 The problem everyone is trying to solve

We want a **generator**: a machine that spits out unlimited synthetic-but-realistic IV surfaces. Why?

- **Data scarcity.** You only get ~250 real surfaces per year per underlying. That's nothing for training ML models.
- **Stress testing.** "What does our option book lose in a market we've never seen but that's statistically plausible?"
- **Deep hedging / RL.** These need millions of market scenarios to train on.
- **Backtesting** derivatives strategies over synthetic histories.

### 1.4 The trick that makes this project distinctive

Most generative approaches (GANs, diffusion models, plain VAEs) work **directly on the surface grid** — treat the surface as a small image, learn to generate images. Problem: nothing stops the network from producing an *illegal* image. So they bolt on an **arbitrage penalty** in the loss and hope it's enough. It usually isn't fully — the recent flow-matching paper reports ~90.8% of generated surfaces passing all static no-arbitrage tests, which means roughly 1 in 11 is unusable.

**Ning et al.'s insight:** don't generate the surface. Generate the *model that produces the surface*.

```
                 ┌──────────────────────────────────────────┐
   Historical    │  STEP 1: PROJECTION                      │
   IV surfaces   │  Calibrate an SDE model (CTMC regime-    │   Time series of
   (one per   ───▶  switching / Lévy additive) to each     ───▶  low-dim SDE
    trading day)│  day's surface                           │   parameter vectors
                 └──────────────────────────────────────────┘   θ_1, θ_2, ..., θ_T
                                                                        │
                 ┌──────────────────────────────────────────┐          │
                 │  STEP 2: LEARN                           │◀─────────┘
                 │  Train a (conditional) VAE on the        │
                 │  parameter time series                   │
                 └──────────────────────────────────────────┘
                                    │
                 ┌──────────────────▼───────────────────────┐
                 │  STEP 3: GENERATE                        │
                 │  z ~ N(0,I) → decode → θ_new →           │   Guaranteed
                 │  characteristic function → prices → IV  ───▶  arbitrage-free
                 └──────────────────────────────────────────┘   surface
```

The key logical step: **any surface produced by a genuine risk-neutral martingale model is arbitrage-free by construction.** There is no penalty term, no post-hoc repair, no "90.8% pass rate." It's 100% by mathematical necessity, because the surface came from a real probability model.

The cost: you've restricted yourself to whatever shapes your SDE family can express. If the model can't fit a real surface well, your generator inherits that bias. **This is the central trade-off of the whole approach: exact validity vs. expressive flexibility.**

---

## 2. The Core Paper

**Arbitrage-Free Implied Volatility Surface Generation with Variational Autoencoders**
Brian (Xin) Ning, Sebastian Jaimungal, Xiaorong Zhang, Maxime Bergeron
*SIAM Journal on Financial Mathematics*, 14(4): 1004–1027, 2023. Originally arXiv, August 2021.

- arXiv: https://arxiv.org/abs/2108.04941
- PDF: https://arxiv.org/pdf/2108.04941
- Journal (DOI): https://doi.org/10.1137/21M1443546
- Code: https://github.com/BrianNingUT/ArbFreeIV-VAE

**What the paper actually does:**
- Two SDE families: **regime-switching models** (approximated by a Continuous-Time Markov Chain) and **Lévy additive processes**.
- Projects historical surfaces onto the SDE parameter space, giving a data-faithful distribution over parameters.
- Trains a VAE (and a **conditional** VAE with market features) on that parameter distribution.
- Demonstrates superior out-of-sample generative performance with the conditional variant.
- Empirical work is on **FX pairs**, calibrated to butterfly-spread and risk-reversal style instruments rather than plain calls.
- Uses regularisation tricks worth noting: a Wasserstein-distance penalty during maturity-by-maturity fitting (stronger at long tenors), and a small penalty on day-to-day parameter percentage changes to keep the parameter time series smooth.

**Repo contents:** `ctmc.py`, `Fit_CTMC.py`, `DensityEstimation.py`, `VAE_fit.py`, plus notebooks `CTMC_Model_Fitting.ipynb` and `CTMC_VAE_Fit.ipynb`.

**Honest note on recency:** this is a 2021 preprint / 2023 journal paper. It is *foundational*, not *frontier*. If your evaluators want recent work, you cite this for the methodology and pair it with 2025–2026 papers (Section 4) for the novel angle.

---

## 3. How Hard Is Each Piece?

| Component | Difficulty | Notes |
|---|---|---|
| **Data engineering** — build clean daily IV surfaces from raw option chains | Moderate | Filtering stale/illiquid quotes, forward/dividend extraction, moneyness gridding, interpolation. This is where most of your time actually goes. |
| **Step 1 — SDE calibration** | **Hard** | The real bottleneck. Needs characteristic-function pricing (COS method / Carr–Madan FFT), CTMC approximation of the regime-switching generator, and a non-convex optimisation per day. Repo code exists, so you're adapting not deriving — but you must understand it. |
| **Step 2 — VAE training** | Easy | Small MLP encoder/decoder on ~10–40 dimensional vectors. Minutes on CPU. |
| **Step 3 — Generation + validation** | Easy–Moderate | Decode, price, invert to IV, run no-arbitrage test battery, compute distributional metrics. |

**Realistic effort:** 8–14 weeks for a solid replication + one novel extension, assuming you're comfortable with numerical methods and are willing to learn Fourier option pricing. If you have never touched characteristic-function pricing, budget 2–3 weeks just for that.

**Prerequisites to acquire:**
- Fourier pricing: Carr–Madan FFT and the **COS method** (Fang & Oosterlee) — this is the workhorse.
- Lévy processes: at minimum VG, CGMY/KoBoL, NIG, Merton jump-diffusion.
- CTMC approximation of diffusions/regime-switching (Mijatović–Pistorius style).
- Static no-arbitrage conditions on the IVS (Roper 2010; Fengler 2009).

---

## 4. Literature Map — The Full Landscape

### 4.1 The direct lineage (SDE-parameter generation)

| Paper | Year | Link | Contribution |
|---|---|---|---|
| Ning, Jaimungal, Zhang, Bergeron — *Arbitrage-Free IVS Generation with VAEs* | 2021/2023 | [arXiv:2108.04941](https://arxiv.org/abs/2108.04941) · [SIAM](https://doi.org/10.1137/21M1443546) | **The base paper.** VAE over regime-switching / Lévy SDE parameters. |
| Bergeron, Fung, Poulos, Hull, Veneris — *Variational Autoencoders: A Hands-Off Approach to Volatility* | 2022 | *J. Financial Data Science* 4, 125–138 | VAE directly on surfaces; latent-space completion of sparse surfaces. |
| Ackerer, Tagasovska, Vatter — *Deep Smoothing of the Implied Volatility Surface* | 2020 | NeurIPS 2020 | Neural network surface fitting with soft no-arbitrage penalties. The canonical "penalty" baseline. |

### 4.2 Grid-based generative competitors (your benchmarks)

| Paper | Year | Link | Contribution |
|---|---|---|---|
| Vuletić & Cont — **VolGAN** | 2024/2025 | [Applied Math Finance 31(4)](https://doi.org/10.1080/1350486X.2025.2471317) · [PMC open access](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060012/) | Conditional GAN on SPX IVS + underlying joint dynamics. Bespoke non-BCE training criterion + **scenario re-weighting** to reduce arbitrage. Shows hedging outperforming BS delta and delta-vega. Notably honest: since *input* surfaces contain small arbitrage, outputs can't be perfectly clean either. |
| Jin & Agarwal — *Forecasting IVS with Generative Diffusion Models* | 2025 | [arXiv:2511.07571](https://arxiv.org/abs/2511.07571) · [code](https://github.com/Austinjinc/diffusion-paper-code) | Conditional DDPM (VP-SDE, U-Net) for one-day-ahead SPX surfaces. Conditions on EWMAs of past surfaces, returns, squared returns, VIX. **Novel SNR-based weighting** that dynamically scales the arbitrage penalty across diffusion timesteps. Beats VolGAN on stylized facts. |
| Wang, Liu, Vuik — *Controllable Generation of IVS with VAEs* | Sep 2025 | [arXiv:2509.01743](https://arxiv.org/abs/2509.01743) | Disentangles interpretable shape features (level, slope, curvature, term structure) as **controllable latents**, with residual latents preserving diversity. Includes an optional **post-generation latent-space repair** that nudges only residual latents to fix arbitrage violations without changing the controlled features. |
| *Latent Flow Matching for Arbitrage-Aware IVS Generation* | Aug 2026 | [arXiv:2608.00616](https://arxiv.org/abs/2608.00616) | **Newest entry.** VAE with differentiable calendar/call-spread/butterfly penalties → flow matching in latent space. Rich evaluation protocol: Wasserstein distances, smile/skew diagnostics, quantile surfaces, Q99 tail regime. Reports **90.8%** static-arbitrage compliance. |
| *Decoupled Probabilistic Forecasting and Arbitrage-Aware Refinement of IVS* | Aug 2026 | [arXiv:2607.29220](https://arxiv.org/html/2607.29220) | Diffusion forecasting + arbitrage-aware scenario reweighting on **CSI 300** options, including minute-level. Shows LSTM-VAE over-smooths short-term dynamics. |
| *Beyond the Smile: A Hybrid Convolutional VAE for Crypto Volatility Surfaces* | Jun 2026 | [arXiv:2606.16961](https://arxiv.org/html/2606.16961v1) | Conv-VAE for BTC/ETH surface completion; joint BTC+ETH training helps both, implying a shared vol-surface manifold. |

### 4.3 Neural-SDE / structural approaches (the "hard constraint" camp)

| Paper | Year | Link | Contribution |
|---|---|---|---|
| Cohen, Reisinger, Wang — *Arbitrage-Free Neural-SDE Market Models* | 2021/2023 | [arXiv:2105.11053](https://arxiv.org/pdf/2105.11053) · [journal](https://doi.org/10.1080/1350486X.2023.2257217) | Derives an arbitrage-free **state space** for option prices; neural drift/diffusion constrained to stay inside it. Guarantees linear inequality satisfaction. |
| Cohen, Reisinger, Wang — *Estimating Risks of Option Books using Neural-SDE Market Models* | 2022 | [arXiv:2202.07148](https://arxiv.org/pdf/2202.07148) | Uses the above as a VaR engine; better coverage and less procyclicality than filtered historical simulation. **This is the downstream-value template to copy.** |
| Cuchiero, Khosrawi, Teichmann — *Generative Adversarial Network Approach to Calibration of LSV Models* | 2020 | Risks / arXiv | Neural-SDE leverage function calibration with deep-hedging variance reduction. |
| Jaimungal et al. — **FuNVol** | 2023/2024 | [arXiv:2303.00859](https://arxiv.org/pdf/2303.00859) · *Quantitative Finance* 24(8) | Multi-asset IV market simulator: functional PCA + neural SDEs. Same senior author as the base paper — a natural companion cite. |

### 4.4 Classical foundations you must cite

- **Gatheral & Jacquier**, *Arbitrage-free SVI volatility surfaces*, Quantitative Finance 14(1):59–71, 2014. https://doi.org/10.1080/14697688.2013.819986
- **Roper**, *Arbitrage-Free Implied Volatility Surfaces*, preprint 2010 — the necessary-and-sufficient conditions.
- **Fengler**, *Arbitrage-free smoothing of the implied volatility surface*, Quantitative Finance, 2009.
- **Carr & Madan**, *A note on sufficient conditions for no arbitrage*, 2005.
- **Davis & Hobson**, *The range of traded option prices*, Mathematical Finance, 2007.
- **Breeden & Litzenberger**, *Prices of state-contingent claims implicit in option prices*, 1978 — why convexity ⇔ valid density.
- **Cont & da Fonseca**, *Dynamics of implied volatility surfaces*, Quantitative Finance, 2002 — the stylized facts your generator must reproduce.
- **Heston** (1993), **Dupire** (1994), **Fang & Oosterlee** (COS method, 2008).

---

## 5. Implementation Plan

### Phase 0 — Data (Weeks 1–2)

**Source options, in order of practicality:**

| Source | Cost | Coverage | Notes |
|---|---|---|---|
| **Deribit API** (BTC/ETH options) | Free | 2019–present, full book, 24/7 | Best free option. No dividends, no early exercise, continuous trading. Inverse payoff needs care. |
| **NSE Bhavcopy / historical F&O** | Free | NIFTY, BANKNIFTY, stocks | Free and locally relevant, but short-dated dominated and weekly-expiry heavy. |
| CBOE DataShop | Paid ($) | SPX, full history | Standard for US equity index work. |
| OptionMetrics IvyDB (via WRDS) | Institutional | The academic gold standard | Use if your institution has access. |
| Yahoo/`yfinance` chains | Free | Snapshot only, no history | Only for prototyping. |

**Pipeline:**
1. Filter: zero-volume, zero-bid, stale quotes, wide spreads, tenors < 5 days or > 2 years (unless doing 0DTE work).
2. Extract forward and discount curve per expiry via put–call parity regression.
3. Invert to IV (Jäckel's "Let's Be Rational", or Brent on the vega-monotone region).
4. Grid onto fixed (log-moneyness × tenor) axes — e.g. 9 moneyness × 6 tenors = 54 points, matching the literature.
5. **Run your no-arbitrage test battery on the raw data.** Report the violation rate. Every serious paper in this area now does this, because it caps what any generator can achieve.

### Phase 1 — Replication (Weeks 3–7)

1. Get the repo running on the demo data first. Do not touch your own data until the notebooks reproduce.
2. Implement/verify the pricer: characteristic function → COS method → prices → IV. **Sanity check against Heston closed-form and Monte Carlo.**
3. Calibrate day-by-day. Use previous day's θ as the warm start (this is essential — cold-starting a non-convex fit 2000 times will both fail and take forever).
4. Add the day-to-day parameter smoothness penalty and the tenor-weighted Wasserstein regularisation from the paper.
5. Diagnose: plot the parameter time series. If it's jumpy, your calibration is under-identified — fix it now, not later.
6. Train the VAE. Then the conditional VAE (condition on VIX/India VIX, realised vol, returns).

### Phase 2 — Evaluation (Week 8)

Build a scoring harness before you build extensions. Metrics, following the 2026 papers:

- **Distributional:** marginal and surface-level Wasserstein distance; MMD.
- **Financial shape:** ATM level, skew, curvature, term-structure slope — distribution of each in generated vs. real.
- **Tails:** pointwise quantile surfaces, with explicit attention to Q1/Q99.
- **Validity:** % of surfaces passing butterfly / calendar / call-spread tests. (Yours should be 100% — that's the headline.)
- **Stylized facts (Cont–da Fonseca):** PCA factor structure, leverage effect (IV up when spot down), vol-of-vol term structure.
- **Downstream:** VaR/ES backtesting coverage on a synthetic option book, à la Cohen–Reisinger–Wang.

### Phase 3 — Novel contribution (Weeks 9–14)

See Section 6.

**Stack:** Python, PyTorch, NumPy/SciPy, `numba` or JAX for the pricer inner loop (this matters — you'll call it millions of times), `QuantLib-Python` for reference pricing, `optuna` for calibration hyperparameters, `POT` for Wasserstein.

---

## 6. Ideas for a Novel, Publishable Paper

Ranked by **(novelty × feasibility) ÷ risk**. Each includes the concrete gap it fills.

### ★★★ Tier 1 — Best risk/reward

#### Idea 1: Flow Matching in SDE-Parameter Space

> *"Exact no-arbitrage without the expressiveness tax: flow matching over stochastic model parameters."*

**The gap.** The Aug 2026 latent flow-matching paper (arXiv:2608.00616) gets excellent *distributional* fidelity but only 90.8% arbitrage compliance. Ning et al. get 100% compliance but use a plain VAE, which is a weaker density estimator and known to over-smooth. **Nobody has put a modern generative model on top of the SDE-parameter representation.**

**The contribution.** Replace the VAE in Step 2 with **conditional flow matching** (or a small diffusion model) over the parameter vector θ. You get:
- 100% arbitrage compliance (from the construction), *and*
- state-of-the-art distributional fidelity (from the modern sampler).

**Why it's publishable.** It's a clean, well-motivated head-to-head: flow matching gives you the sample quality, the SDE parameterisation gives you the guarantee. The claim is falsifiable and easy to evaluate against three existing baselines with published metrics.

**Risk:** low. Flow matching on a 20-dim vector is a few hundred lines. The hard part (calibration) is inherited from the repo.

**Extra angle:** parameter vectors live on a **constrained manifold** (positivity, ordering of regimes, stability conditions). Handling that properly — reparameterisation, or a Riemannian/simplex-aware flow — is itself a small methodological contribution.

---

#### Idea 2: Amortised Neural Calibration — Killing the Bottleneck

> *"Learning the projection: end-to-end differentiable SDE-parameter inference for volatility surfaces."*

**The gap.** Step 1 is the entire reason this method is hard and slow. Every day requires a fresh non-convex optimisation. This is the honest weakness of the approach and the reason grid-based methods dominate the recent literature.

**The contribution.** Train an **encoder network that maps surface → SDE parameters directly**, using a *differentiable* pricer (COS method is fully differentiable; implement in JAX/PyTorch). Train it on synthetic (θ → surface) pairs — you have unlimited supervised data because you own the forward map. Then fine-tune on real surfaces via reconstruction loss through the differentiable pricer.

Result: calibration goes from minutes-per-day to **milliseconds**, and the whole two-stage pipeline collapses into **one end-to-end trainable model** where the decoder *is* the pricing map.

**Why it's publishable.** This is a genuine architectural contribution, not a benchmark tweak. It reframes "VAE over calibrated parameters" as "**VAE whose decoder is a stochastic model**" — arguably what the method should have been all along. It also unlocks intraday/high-frequency work that's currently computationally impossible.

**Risk:** medium. Differentiable Fourier pricing is fiddly (complex numbers, damping parameters, numerical stability at short maturities). But it's a bounded, well-defined engineering problem.

---

#### Idea 3: Controllable Generation *with* Hard Guarantees

> *"Financially interpretable control without post-hoc repair."*

**The gap.** Wang, Liu & Vuik (arXiv:2509.01743) achieve controllability over level/slope/curvature but need an **optional post-generation repair step** to fix arbitrage violations. Ning et al. have guarantees but no control. The two properties have never been combined.

**The contribution.** Build a conditional/disentangled VAE (or flow) over SDE parameters where the conditioning variables are the *same* interpretable shape features. Because generation goes through the pricing map, no repair step is ever needed. Then show something the grid-based paper can't: **counterfactual scenario generation** — "give me a surface with 2019 skew but 2020 level" — that is always priceable.

**Why it's publishable.** Direct, explicit improvement on a 2025 paper, with a mechanism the incumbent structurally lacks. Easy to frame, easy to evaluate.

**Risk:** medium. The mapping from SDE parameters to shape features is nonlinear and possibly non-invertible; you may need to learn it. That difficulty is itself interesting content.

---

### ★★ Tier 2 — Strong, but more effort or more risk

#### Idea 4: Rough Volatility Parameterisation

> *"Arbitrage-free surface generation under rough volatility."*

Ning et al. cover regime-switching and Lévy additive. **Rough volatility (rough Bergomi, rough Heston) is the dominant modern paradigm and is absent.** Rough models capture the steep short-maturity skew that Lévy and regime-switching models notoriously fit poorly.

Swap the SDE family, keep the architecture. The obstacle is that rough models lack closed-form characteristic functions (rough Heston has a fractional Riccati solution; rough Bergomi needs Monte Carlo), so you'd pair this with **Idea 2** — a neural pricer as the differentiable decoder. Together, Ideas 2+4 make one strong paper.

**Risk:** medium-high. Two hard components at once. But the payoff is a genuinely novel model class.

---

#### Idea 5: Multi-Asset Joint Generation with Cross-Asset No-Arbitrage

FuNVol does multi-asset via functional PCA + neural SDEs; the crypto Conv-VAE paper found BTC and ETH share a surface manifold. **Nobody does multi-asset generation in SDE-parameter space with cross-asset consistency constraints** (index vs. constituents, correlation-implied bounds, dispersion trades).

Concretely: a hierarchical latent — global market factor + asset-specific residuals — over per-asset SDE parameters, with a correlation structure that respects index/constituent arbitrage bounds.

**Risk:** high. Data-hungry, and cross-asset arbitrage conditions are much subtler than static single-asset ones. High ceiling if it works.

---

#### Idea 6: Benchmark & Ablation Paper

> *"How arbitrage-free is arbitrage-free enough? A unified benchmark for generative volatility surface models."*

Right now VolGAN, the diffusion model, the controllable VAE, the flow-matching model, and ArbFreeIV-VAE are each evaluated on **different data, different grids, different metrics**. Nobody can actually compare them.

Build one dataset, one grid, one metric suite, one open-source harness. Run all five. Then answer the question the field has been avoiding: **does the arbitrage-freeness guarantee actually buy you anything downstream?** Test it where it should matter most — VaR coverage, exotic pricing consistency, deep-hedging performance trained on synthetic data.

**Why it's publishable.** Benchmarks are underrated and heavily cited. It's also the lowest-risk path to a real contribution, since it can't "fail to work." And a negative result (guarantees don't help downstream) is *more* interesting than a positive one.

**Risk:** low technical risk, high labour. You must reimplement four baselines — though three have public code.

---

### ★ Tier 3 — Market/application novelty

#### Idea 7: Indian Index Options (NIFTY / BANKNIFTY)

Almost all of this literature is SPX, with a little FX, CSI 300, and crypto. Indian index options are the **most actively traded derivatives market in the world by contract count**, with structural features nobody has modelled generatively:

- Weekly expiries and an enormous **0DTE** concentration.
- Heavy retail flow producing distinctive smile shapes.
- Frequent, sharp regime shifts around RBI policy and budget events.

The genuine research question: **do models designed for monthly SPX surfaces work at all when the modal tenor is under 3 days?** Almost certainly not — short-maturity smiles explode, and Lévy/regime-switching models struggle exactly there. Documenting *why*, and proposing a fix (a jump-dominant or rough parameterisation for the ultra-short end), is a real contribution.

**Risk:** low-medium. Data is free but messy; you own the novelty because nobody else has done it.

#### Idea 8: Crypto Surfaces via Deribit

Free, continuous, 24/7 data with no dividend or early-exercise complications. The June 2026 Conv-VAE paper covers *completion*, not *SDE-parameter generation*, so that space is open. Crypto's fat tails and positive spot–vol correlation actively break several standard SV models — which is a feature for a paper, not a bug: you get to explain why, and pick a family that survives (Sepp's lognormal-SV-with-quadratic-drift is a natural candidate).

#### Idea 9: The Latent Space as a Regime Indicator

Purely empirical, low-cost add-on to any of the above. The VAE latent is a compressed, financially-grounded state of the whole options market. Test whether latent coordinates predict future realised volatility, VIX, or drawdowns better than standard option-implied factors. Kelly et al.'s SSRN paper (*Deep Learning from Implied Volatility Surfaces*, [SSRN 4531181](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4531181)) shows IV surfaces carry cross-sectional return information beyond known factors — this asks whether the *arbitrage-free latent* isolates it more cleanly.

---

## 7. Recommended Path

If you want one concrete plan:

1. **Replicate** on Deribit BTC or NIFTY data (free, and immediately gives you a novelty claim from Idea 7 or 8).
2. **Extend with Idea 1** (flow matching in parameter space) — cheapest, cleanest methodological delta with a clear falsifiable claim.
3. **If it goes well, add Idea 2** (amortised differentiable calibration) — this is the piece that turns a good student project into a real paper, because it removes the method's central weakness.
4. **Frame the paper** as: *exact no-arbitrage by construction + modern generative modelling + practical calibration speed*, evaluated against VolGAN, the DDPM, and latent flow matching on a common protocol.

Target venues: *Quantitative Finance*, *Applied Mathematical Finance*, *Journal of Computational Finance*, ACM ICAIF (workshop track is very accessible), or arXiv q-fin.CP as a preprint first.

---

## 8. Honest Risks

- **Calibration instability** is the number-one project killer. If Step 1 produces a noisy parameter series, everything downstream is garbage. Budget time for it and diagnose early.
- **Real data contains arbitrage.** Your training surfaces will violate no-arbitrage conditions. This is a known, acknowledged issue — VolGAN's authors note that outputs can't be cleaner than inputs, and Jin & Agarwal built their entire SNR weighting scheme around it. Your method sidesteps it (the SDE fit projects onto the legal set), which is a selling point — but you must *measure and report* the input violation rate to make the argument.
- **Expressiveness ceiling.** If your SDE family can't reproduce observed surfaces to within bid–ask, your generator's "realism" metrics will lose to grid-based models. Report calibration RMSE prominently and honestly; it's the price of the guarantee, and pretending otherwise is what reviewers catch.
- **Compute.** Fourier pricing inside an optimisation loop, ×2000 days, ×hyperparameter search. Vectorise and JIT from day one.

---

## 9. Quick Reference — All Links

**Core**
- ArbFreeIV-VAE paper: https://arxiv.org/abs/2108.04941 | https://doi.org/10.1137/21M1443546
- ArbFreeIV-VAE code: https://github.com/BrianNingUT/ArbFreeIV-VAE

**Generative competitors**
- VolGAN: https://doi.org/10.1080/1350486X.2025.2471317 | https://pmc.ncbi.nlm.nih.gov/articles/PMC13060012/
- Diffusion (Jin & Agarwal): https://arxiv.org/abs/2511.07571 | https://github.com/Austinjinc/diffusion-paper-code
- Controllable VAE: https://arxiv.org/abs/2509.01743
- Latent flow matching: https://arxiv.org/abs/2608.00616
- Decoupled forecasting + refinement (CSI 300): https://arxiv.org/html/2607.29220
- Crypto Conv-VAE: https://arxiv.org/html/2606.16961v1

**Neural SDE / structural**
- Arbitrage-free neural-SDE market models: https://arxiv.org/pdf/2105.11053
- Risk estimation with neural-SDE models: https://arxiv.org/pdf/2202.07148
- FuNVol: https://arxiv.org/pdf/2303.00859

**Classical**
- Arbitrage-free SVI: https://doi.org/10.1080/14697688.2013.819986
- IVS survey/overview: https://www.emergentmind.com/topics/implied-volatility-surface-ivs

**Related empirical**
- Deep Learning from IV Surfaces (Kelly et al.): https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4531181
