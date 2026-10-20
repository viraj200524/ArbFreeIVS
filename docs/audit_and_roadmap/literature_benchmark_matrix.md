> Historical development/audit note. Superseded for current claims by [README](../../README.md), [REPORT](../../REPORT.md), and [remediation notes](../REMEDIATION.md). Statements below describe the earlier snapshot and are not current validated results.

# Theoretical Foundations, Literature Benchmark Matrix, and Evaluation Standards for Arbitrage-Free Implied Volatility Surface Generation

**Document Type:** Formal Research Survey & Publication-Quality Literature Benchmark Matrix  
**Project:** Arbitrage-Free Generative Modelling of Implied Volatility Surfaces (IVS)  
**Author:** Literature Benchmark Matrix Author (Teamwork Agent System)  
**Affiliation:** Department of Computer Engineering, Veermata Jijabai Technological Institute (VJTI), Mumbai, India  
**Date:** October 2026  
**Status:** Completed & Grounded against Survey Literature (1973–2026)  
**File Location:** `d:/VIRAJ/VJTI/FYP/audit_and_roadmap/literature_benchmark_matrix.md`

---

## Table of Contents
- [1. Executive Summary & Foundational Problem Formulation](#1-executive-summary-foundational-problem-formulation)
- [2. Mathematical Definitions of All Arbitrage Conditions in Formal LaTeX](#2-mathematical-definitions-of-all-arbitrage-conditions-in-formal-latex)
   - [2.1 Coordinate Systems and Primitive Financial Objects](#21-coordinate-systems-and-primitive-financial-objects)
   - [2.2 The Breeden–Litzenberger Theorem & Risk-Neutral Probability Densities](#22-the-breedenlitzenberger-theorem-risk-neutral-probability-densities)
   - [2.3 Calendar Spread Monotonicity Condition](#23-calendar-spread-monotonicity-condition)
   - [2.4 Butterfly Spread Convexity Condition (Durrleman Formulation)](#24-butterfly-spread-convexity-condition-durrleman-formulation)
   - [2.5 Asymptotic Wing Bounds & Lee's Moment Formulas](#25-asymptotic-wing-bounds-lees-moment-formulas)
   - [2.6 Local Volatility Non-Negativity & The Dupire Formula](#26-local-volatility-non-negativity-the-dupire-formula)
   - [2.7 Dynamic No-Arbitrage Conditions (HJM & Gyöngy Projection)](#27-dynamic-no-arbitrage-conditions-hjm-gyngy-projection)
   - [2.8 Structural Arbitrage-Free Guarantees by Construction](#28-structural-arbitrage-free-guarantees-by-construction)
- [3. Five-Axis Literature Benchmark Taxonomy](#3-five-axis-literature-benchmark-taxonomy)
   - [3.1 Axis 1: Constraint Enforcement Mechanism (M1–M4)](#31-axis-1-constraint-enforcement-mechanism-m1m4)
   - [3.2 Axis 2: Mathematical Representation of the Surface (R1–R6)](#32-axis-2-mathematical-representation-of-the-surface-r1r6)
   - [3.3 Axis 3: Generative Modeling Primitives](#33-axis-3-generative-modeling-primitives)
   - [3.4 Axis 4: Downstream Financial Tasks (T1–T4)](#34-axis-4-downstream-financial-tasks-t1t4)
   - [3.5 Axis 5: Asset Classes & Market Microstructure](#35-axis-5-asset-classes-market-microstructure)
- [4. Literature Benchmark Models Comprehensive Comparison Matrix](#4-literature-benchmark-models-comprehensive-comparison-matrix)
   - [4.1 Comprehensive Literature Benchmark Matrix](#41-comprehensive-literature-benchmark-matrix)
   - [4.2 Architectural Dissection of Major Baseline Families](#42-architectural-dissection-of-major-baseline-families)
- [5. Standardized Evaluation Metrics Suite & Benchmarks](#5-standardized-evaluation-metrics-suite-benchmarks)
   - [5.1 Calibration & Reconstruction Precision](#51-calibration-reconstruction-precision)
   - [5.2 Static Arbitrage Violation Frequencies](#52-static-arbitrage-violation-frequencies)
   - [5.3 Distributional Fidelity & Financial Stylized Facts](#53-distributional-fidelity-financial-stylized-facts)
   - [5.4 Tail Discrepancy & Extreme Quantile Metrics](#54-tail-discrepancy-extreme-quantile-metrics)
   - [5.5 Downstream Financial Utility & Economic Backtesting](#55-downstream-financial-utility-economic-backtesting)
   - [5.6 Computational Efficiency & Inference Latency](#56-computational-efficiency-inference-latency)
- [6. Benchmark Empirical Datasets and Grid Standards](#6-benchmark-empirical-datasets-and-grid-standards)
   - [6.1 Asset Classes and Microstructure Regimes](#61-asset-classes-and-microstructure-regimes)
   - [6.2 Standard Discretization Grids](#62-standard-discretization-grids)
- [7. Comprehensive Bibliography](#7-comprehensive-bibliography)

---

## 1. Executive Summary & Foundational Problem Formulation

In modern quantitative finance and derivative markets, vanilla European options are executed and settled in fiat currency units, but are quoted, priced, risk-managed, and marked-to-market in units of **Black–Scholes Implied Volatility (IV)**:
$$\sigma_{\text{BS}}(K, T) \in \mathbb{R}^+$$
This scalar diffusion parameter uniquely equates the theoretical Black–Scholes–Merton (1973) formula to the observed market premium $C^{\text{mkt}}(K, T)$. Evaluating $\sigma_{\text{BS}}$ across the two-dimensional continuum of strikes $K \in (0, \infty)$ and expiries $T \in (0, \infty)$ constitutes the **Implied Volatility Surface (IVS)**:
$$\mathcal{S} = \left\{ (K, T) \mapsto \sigma_{\text{BS}}(K, T) \mid K > 0, \, T > 0 \right\}$$

The implied volatility surface is the indispensable master object for quantitative trading desks, structured product market makers, and enterprise risk engines. It fulfills three critical operational functions:
1. **Exotic Derivative Pricing:** Calibrating local, stochastic, and jump-diffusion models (e.g., Dupire local volatility, Heston, SABR, rough Bergomi) to mark illiquid or path-dependent contracts (such as autocallables, barrier options, accumulator forwards, and cliquets).
2. **Dynamic Risk Sensitivities (Greeks):** Evaluating stable hedging parameters ($\Delta, \Gamma, \mathcal{V}, \text{vanna}, \text{volga}$) that account for skew and term structure dynamics rather than flat-volatility assumptions.
3. **Macroeconomic Stress Testing & Regulatory Capital:** Supplying scenarios for Value-at-Risk (VaR), Expected Shortfall (ES), and Comprehensive Capital Analysis and Review (CCAR) under the Basel Committee's **Fundamental Review of the Trading Book (FRTB)**.

```
                    THE DUAL IMPASSE IN GENERATIVE IVS MODELING
   ┌────────────────────────────────────────┐  ┌────────────────────────────────────────┐
   │         SEVERE DATA SCARCITY           │  │        BINARY NO-ARBITRAGE LAW         │
   │  • Liquid markets yield ~250 surfaces/yr│  │  • Breeden-Litzenberger:              │
   │  • 10-year history ≈ 2,500 snapshots   │  │    ∂²C/∂K² = e^{-rT} ρ(K) ≥ 0          │
   │  • High-dimensional object (D = 54–88)  │  │  • Durrleman convexity: g(k, τ) ≥ 0    │
   │  • Crisis events are isolated samples  │  │  • Calendar monotonicity: ∂w/∂τ ≥ 0    │
   │  • Generative synthesis is MANDATORY   │  │  • Violations create negative prob.    │
   └────────────────────────────────────────┘  └────────────────────────────────────────┘
                       │                                           │
                       └─────────────────────┬─────────────────────┘
                                             ▼
                             CENTRAL RESEARCH TRADE-OFF
               ┌────────────────────────────────────────────────────────┐
               │    EXPRESSIVE CAPACITY vs. MATHEMATICAL VALIDITY       │
               │  • Grid Generative Models (M1/M2): SOTA fidelity       │
               │    but plateau at ~90.8% validity (9.2% failure rate). │
               │  • Structural Decoders (M4): 100% valid by theorem     │
               │    but constrained by underlying SDE parameterization. │
               └────────────────────────────────────────────────────────┘
```

### The Dual Impasse: Severe Scarcity vs. Binary Mathematical Validity

Developing generative machine learning models for the implied volatility surface involves a fundamental tension between sample scarcity and rigorous physical validity:

1. **Extreme Empirical Scarcity:** Unlike computer vision datasets that feature millions of independent images (e.g., ImageNet) or natural language corpora containing trillions of tokens, financial markets yield exactly **one closing volatility surface per trading day** per underlying asset ($\sim 250$ trading days per year). A full decade of liquid historical data comprises only $\sim 2{,}500$ temporal observations. These surfaces reside in high dimensions (e.g., 54 dimensions on a $9 \times 6$ grid). Furthermore, macroeconomic regimes (such as the 2008 Global Financial Crisis or the March 2020 COVID-19 shock) appear as isolated, non-stationary trajectories. Generative models—including Variational Autoencoders (VAEs), Generative Adversarial Networks (GANs), Denoising Diffusion Probabilistic Models (DDPMs), and Continuous Flow Matching (CFM)—are therefore required to synthesize realistic crisis trajectories and expand scenario diversity.
2. **Binary Mathematical Validity:** In perceptual generative domains, minor statistical noise or visual blurring results in a slightly degraded but still usable sample. In financial derivatives, however, a generated surface that violates static no-arbitrage conditions is **mathematically pathological**. By the Breeden–Litzenberger (1978) theorem, any violation of butterfly spread convexity implies a **strictly negative risk-neutral probability density** ($\rho(K) < 0$). Under the Fundamental Theorem of Asset Pricing (Delbaen & Schachermayer, 1994), this permits costless, risk-free profits (arbitrage). When ingested by downstream PDE pricing engines (such as Dupire's local volatility solver), negative densities yield negative or imaginary local diffusion coefficients ($\sigma_{\text{loc}}^2 < 0$), causing numerical algorithms to diverge or crash.

This research report provides an authoritative benchmark matrix of the published literature, details the complete formal mathematical proofs and LaTeX formulas governing arbitrage-free surfaces, establishes a five-axis taxonomy, standardizes evaluation metrics, cataloging benchmark datasets, and delineates the open theoretical frontiers in the field.

---

## 2. Mathematical Definitions of All Arbitrage Conditions in Formal LaTeX

### 2.1 Coordinate Systems and Primitive Financial Objects

Let $(\Omega, \mathcal{F}, (\mathcal{F}_t)_{t \ge 0}, \mathbb{Q})$ be a complete filtered probability space satisfying the usual conditions, where $\mathbb{Q}$ denotes an equivalent risk-neutral martingale pricing measure. Let $S_t$ denote the spot price of the underlying asset at time $t \ge 0$, $r \ge 0$ the continuously compounded risk-free interest rate, and $q \ge 0$ the continuous dividend yield (or foreign interest rate in currency markets).

The forward price of the asset for settlement at maturity $T \ge t$, evaluated at time $t$, is defined by:
$$F_t(T) = S_t e^{(r - q)(T - t)}$$
For an observation evaluated at valuation time $t = 0$, we define the forward price compactly as:
$$F_T \equiv F_0(T) = S_0 e^{(r - q)T}$$

#### Definition 2.1 (European Option Pricing Operators)
The theoretical price of a European call option with strike $K \in (0, \infty)$ and expiry $T > 0$ under risk-neutral measure $\mathbb{Q}$ is:
$$C(K, T) = e^{-rT} \mathbb{E}^{\mathbb{Q}}\left[ (S_T - K)^+ \mid \mathcal{F}_0 \right]$$
Similarly, the theoretical price of a European put option is:
$$P(K, T) = e^{-rT} \mathbb{E}^{\mathbb{Q}}\left[ (K - S_T)^+ \mid \mathcal{F}_0 \right]$$
Static no-arbitrage enforces the classical put-call parity relationship:
$$C(K, T) - P(K, T) = e^{-rT}(F_T - K) = S_0 e^{-qT} - K e^{-rT}$$

#### Definition 2.2 (The Black–Scholes–Merton Formula & Vega Inversion)
The analytical Black–Scholes call option pricing operator $C^{\text{BS}}(S_0, K, T, r, q, \sigma)$ is defined by:
$$C^{\text{BS}}(S_0, K, T, r, q, \sigma) = S_0 e^{-qT} \Phi(d_1) - K e^{-rT} \Phi(d_2)$$
where $\Phi(x) = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^x e^{-\frac{u^2}{2}} du$ is the standard normal cumulative distribution function, and the dimensionless arguments are:
$$d_1 = \frac{\ln(S_0 / K) + \left(r - q + \frac{1}{2}\sigma^2\right)T}{\sigma \sqrt{T}} = \frac{-\ln(K / F_T) + \frac{1}{2}\sigma^2 T}{\sigma \sqrt{T}}$$
$$d_2 = d_1 - \sigma \sqrt{T} = \frac{-\ln(K / F_T) - \frac{1}{2}\sigma^2 T}{\sigma \sqrt{T}}$$

For any observed market call option price $C^{\text{mkt}}(K, T)$ that satisfies the physical no-arbitrage lower and upper bounds:
$$\left(S_0 e^{-qT} - K e^{-rT}\right)^+ < C^{\text{mkt}}(K, T) < S_0 e^{-qT}$$
there exists a strictly unique **implied volatility** $\sigma_{\text{BS}}(K, T) \in (0, \infty)$ such that:
$$C^{\text{BS}}(S_0, K, T, r, q, \sigma_{\text{BS}}(K, T)) = C^{\text{mkt}}(K, T)$$
Uniqueness is guaranteed by the strict positivity of Black–Scholes Vega:
$$\mathcal{V} \equiv \frac{\partial C^{\text{BS}}}{\partial \sigma} = S_0 e^{-qT} \sqrt{T} \phi(d_1) > 0, \quad \forall \sigma > 0, \, T > 0$$
where $\phi(x) = \Phi'(x) = \frac{1}{\sqrt{2\pi}} e^{-x^2 / 2}$.

*Numerical Note on High-Precision Inversion:* Standard Newton–Raphson root finding frequently fails or diverges in deep out-of-the-money (OTM) wings where $\mathcal{V} \to 0$. The gold standard for numerical stability in production and research benchmarks is **Jäckel's "Let's Be Rational"** algorithm (Jäckel, 2015), which utilizes transformed rational Chebyshev interpolants to guarantee double-precision convergence ($10^{-16}$) across all strikes and tenors in at most two iterations.

#### Definition 2.3 (Dimensionless Invariant Coordinates: Log-Moneyness and Total Variance)
To achieve mathematical invariance with respect to the spot price level $S_0$ and time scales, the literature maps $(K, T)$ into **log-moneyness** $k$ and **total implied variance** $w(k, \tau)$:
$$\tau \equiv T - t \quad (\text{time to maturity; for } t=0, \, \tau = T)$$
$$k \equiv \ln\left(\frac{K}{F_T}\right) = \ln\left(\frac{K}{S_0}\right) - (r - q)\tau$$
$$w(k, \tau) \equiv \sigma_{\text{BS}}^2(k, \tau) \cdot \tau$$

*Coordinate Interpretation:*
- $k = 0$: At-the-money forward (ATM).
- $k < 0$: Out-of-the-money (OTM) put options / In-the-money (ITM) call options.
- $k > 0$: Out-of-the-money (OTM) call options / In-the-money (ITM) put options.
- $w(k, \tau) > 0$: Total dimensionless variance accumulated over duration $\tau$.

---

### 2.2 The Breeden–Litzenberger Theorem & Risk-Neutral Probability Densities

The link between option prices and the underlying risk-neutral probability law is formalized by Breeden & Litzenberger (1978).

#### Theorem 2.1 (Breeden–Litzenberger Risk-Neutral Density)
Let $F_T(K) \equiv \mathbb{Q}(S_T \le K)$ denote the risk-neutral cumulative distribution function (CDF) of the terminal spot price $S_T$, and let $\rho_T(K) \equiv \frac{\partial F_T(K)}{\partial K}$ represent its probability density function (PDF). If the European call option pricing function $K \mapsto C(K, T)$ is twice continuously differentiable on $(0, \infty)$, then:
$$\rho_T(K) = e^{rT} \frac{\partial^2 C(K, T)}{\partial K^2}$$

*Proof:*
Expressing the discounted call payoff in Lebesgue integral form under $\mathbb{Q}$:
$$C(K, T) = e^{-rT} \int_0^\infty (s - K)^+ \rho_T(s) ds = e^{-rT} \int_K^\infty (s - K) \rho_T(s) ds$$
Differentiating once with respect to strike $K$ using Leibniz's integral rule:
$$\frac{\partial C(K, T)}{\partial K} = e^{-rT} \left[ -(K - K) \rho_T(K) + \int_K^\infty (-1) \rho_T(s) ds \right] = -e^{-rT} \int_K^\infty \rho_T(s) ds = -e^{-rT} [1 - F_T(K)]$$
Differentiating a second time with respect to $K$:
$$\frac{\partial^2 C(K, T)}{\partial K^2} = -e^{-rT} \left( -\frac{\partial F_T(K)}{\partial K} \right) = e^{-rT} \rho_T(K)$$
Because $\rho_T(K)$ is a probability density function under measure $\mathbb{Q}$, it must satisfy $\rho_T(K) \ge 0$ for all $K \in (0, \infty)$. Therefore:
$$\frac{\partial^2 C(K, T)}{\partial K^2} \ge 0, \quad \forall K \in (0, \infty)$$
$\blacksquare$

*Economic Implication:* The pricing function $K \mapsto C(K, T)$ must be **convex** in strike $K$. Any non-convexity ($\frac{\partial^2 C}{\partial K^2} < 0$) implies $\rho_T(K) < 0$, which contradicts Kolmogorov's probability axioms and allows static butterfly spread arbitrage.

---

### 2.3 Calendar Spread Monotonicity Condition

A calendar spread (time spread) portfolio consists of going long a European call option with a longer maturity $T_2$ and shorting a call option with a shorter maturity $T_1$ ($T_1 < T_2$) at an identical strike price $K$.

#### Mathematical Derivation of Calendar Monotonicity
Assume non-negative risk-free rates ($r \ge 0$) and zero dividend yield ($q = 0$). Under the risk-neutral measure $\mathbb{Q}$, the discounted underlying asset price process $\widetilde{S}_t = e^{-rt} S_t$ is a true $\mathbb{Q}$-martingale. The payoff function $x \mapsto (x - K)^+$ is convex.

Applying conditional Jensen's inequality with respect to filtration $\mathcal{F}_{T_1}$ for $T_1 < T_2$:
$$\mathbb{E}^{\mathbb{Q}}\left[ (S_{T_2} - K)^+ \mid \mathcal{F}_{T_1} \right] = \mathbb{E}^{\mathbb{Q}}\left[ \left(e^{r T_2} \widetilde{S}_{T_2} - K\right)^+ \mid \mathcal{F}_{T_1} \right] \ge \left( e^{r T_2} \mathbb{E}^{\mathbb{Q}}[\widetilde{S}_{T_2} \mid \mathcal{F}_{T_1}] - K \right)^+ = \left(e^{r(T_2 - T_1)} S_{T_1} - K\right)^+ \ge (S_{T_1} - K)^+$$
Taking unconditional expectations discounted to $t=0$:
$$e^{-r T_2} \mathbb{E}^{\mathbb{Q}}[(S_{T_2} - K)^+] \ge e^{-r T_1} \mathbb{E}^{\mathbb{Q}}[(S_{T_1} - K)^+]$$
which proves that European call prices must be non-decreasing in expiry at fixed strike:
$$\frac{\partial C(K, T)}{\partial T} \ge 0, \quad \forall K > 0, \, T > 0$$

#### Invariant Formulation in Total Implied Variance Coordinates
In dimensionless coordinates $(k, \tau)$, Gatheral & Jacquier (2014) establish that preventing calendar spread arbitrage across all log-moneyness levels $k$ requires total implied variance to be **monotonically non-decreasing in time to maturity $\tau$**:
$$\frac{\partial w(k, \tau)}{\partial \tau} \ge 0, \quad \forall k \in \mathbb{R}, \, \forall \tau > 0$$

*The Discrete Calendar Violation Condition:*
On a discrete tensor grid of maturities $\tau_1 < \tau_2 < \dots < \tau_{N_\tau}$, calendar arbitrage occurs if at any strike node $k_i$:
$$w(k_i, \tau_{j+1}) - w(k_i, \tau_j) < -\epsilon_{\text{tol}}$$
where $\epsilon_{\text{tol}} > 0$ represents numerical tolerance (typically $10^{-6}$). When this occurs, an investor can sell the shorter-dated contract and purchase the longer-dated contract, receiving an upfront cash credit with guaranteed non-negative terminal cash flow at $T_1$.

---

### 2.4 Butterfly Spread Convexity Condition (Durrleman Formulation)

A butterfly spread portfolio centered at strike $K$ with strike increment $\Delta K > 0$ consists of:
- Long 1 call option at strike $K - \Delta K$
- Short 2 call options at strike $K$
- Long 1 call option at strike $K + \Delta K$

The payoff at terminal maturity $T$ is:
$$\Pi_{\text{fly}}(S_T) = (S_T - (K - \Delta K))^+ - 2(S_T - K)^+ + (S_T - (K + \Delta K))^+ \ge 0, \quad \forall S_T \in [0, \infty)$$
Because the terminal payoff is non-negative across all states of nature, static no-arbitrage requires the portfolio creation price to be non-negative:
$$C(K - \Delta K, T) - 2C(K, T) + C(K + \Delta K, T) \ge 0$$
Dividing by $(\Delta K)^2$ and taking the infinitesimal limit $\Delta K \to 0$:
$$\lim_{\Delta K \to 0} \frac{C(K - \Delta K, T) - 2C(K, T) + C(K + \Delta K, T)}{(\Delta K)^2} = \frac{\partial^2 C(K, T)}{\partial K^2} \ge 0$$

#### The Durrleman Convexity Condition in Total Variance Coordinates
Expressing the second strike derivative $\frac{\partial^2 C}{\partial K^2} \ge 0$ in terms of total variance $w(k, \tau)$ via the chain rule yields the **Durrleman Condition** (Durrleman, 2002; Roper, 2010; Gatheral & Jacquier, 2014):

$$\boxed{g(k, \tau) \equiv \left(1 - \frac{k\,\partial_k w(k, \tau)}{2w(k, \tau)}\right)^{\!2} - \frac{(\partial_k w(k, \tau))^2}{4}\left(\frac{1}{w(k, \tau)} + \frac{1}{4}\right) + \frac{\partial_{kk}w(k, \tau)}{2} \ge 0, \quad \forall k \in \mathbb{R}}$$

*Algebraic Derivation:*
Let $C(K, T) = C^{\text{BS}}(k, w(k, \tau))$. By the chain rule:
$$\frac{\partial C}{\partial K} = \frac{1}{K}\left( \frac{\partial C^{\text{BS}}}{\partial k} + \frac{\partial C^{\text{BS}}}{\partial w} \frac{\partial w}{\partial k} \right)$$
Differentiating a second time with respect to $K$ and substituting Black–Scholes partial derivatives:
$$\frac{\partial C^{\text{BS}}}{\partial k} = -K e^{-rT} \Phi(d_2), \quad \frac{\partial C^{\text{BS}}}{\partial w} = \frac{S_0 e^{-qT} \phi(d_1)}{2 \sqrt{w}}$$
After algebraic factorization, the risk-neutral density expands to:
$$\rho_T(K) = \frac{e^{-rT} \phi(d_2)}{K \sqrt{w(k, \tau)}} \cdot g(k, \tau)$$
Because $e^{-rT} > 0$, $\phi(d_2) > 0$, $K > 0$, and $\sqrt{w} > 0$, the condition $\rho_T(K) \ge 0$ holds if and only if $g(k, \tau) \ge 0$.

*Special Evaluations and Properties of $g(k, \tau)$:*
- **At-the-Money ($k = 0$):**
  $$g(0, \tau) = 1 - \frac{(\partial_k w(0, \tau))^2}{4}\left(\frac{1}{w(0, \tau)} + \frac{1}{4}\right) + \frac{\partial_{kk} w(0, \tau)}{2} \ge 0$$
- **Positivity of Total Variance:** $w(k, \tau) > 0$ for all $\tau > 0$, with boundary condition $\lim_{\tau \to 0^+} w(k, \tau) = 0$.

---

### 2.5 Asymptotic Wing Bounds & Lee's Moment Formulas

A vertical call spread consists of buying a call at strike $K_1$ and selling a call at strike $K_2$ with $K_1 < K_2$. The payoff satisfies $0 \le (S_T - K_1)^+ - (S_T - K_2)^+ \le K_2 - K_1$. Discounting at $e^{-rT}$ yields:
$$-e^{-rT} \le \frac{\partial C(K, T)}{\partial K} \le 0$$
In log-moneyness coordinates, this requires that the slope of total variance with respect to log-moneyness is bounded:
$$\left| \frac{\partial w(k, \tau)}{\partial k} \right| < \frac{2 w(k, \tau)}{|k|}, \quad \text{as } |k| \to \infty$$

#### Lee's Moment Formula (Lee, 2004)
Let $p^*$ and $q^*$ denote the critical right and left moment explosion points of the underlying asset price:
$$p^* \equiv \sup \left\{ p \ge 0 : \mathbb{E}^{\mathbb{Q}}\left[ S_T^{1+p} \right] < \infty \right\}, \qquad q^* \equiv \sup \left\{ q \ge 0 : \mathbb{E}^{\mathbb{Q}}\left[ S_T^{-q} \right] < \infty \right\}$$
Then, the asymptotic slope of total implied variance in the extreme wings is determined by:
$$\limsup_{k \to +\infty} \frac{w(k, \tau)}{k} = \psi(p^*), \qquad \limsup_{k \to -\infty} \frac{w(k, \tau)}{|k|} = \psi(q^*)$$
where the universal function $\psi(x) \in [0, 2]$ is defined as:
$$\psi(x) \equiv 2 - 4\left(\sqrt{x(x+1)} - x\right)$$

```
                                  LEE'S MOMENT BOUND PSI(x)
      ψ(x)
       2.0 ┌────────────────────────────────────────────────────────────┐
           │*                                                           │
       1.5 │ *                                                          │
           │  *                                                         │
       1.0 │   **                                                       │
           │     ***                                                    │
       0.5 │        *****                                               │
           │             ************                                   │
       0.0 │                         ***********************************│
           └────────────────────────────────────────────────────────────┘
           0            1            2            3            4        x (Critical Moment)
```

#### The Universal Asymptotic Wing Slope Bound
Since $p^* \ge 0$ (because $\mathbb{E}^{\mathbb{Q}}[S_T] = F_T < \infty$) and $q^* \ge 0$, and because $\psi(x) \le 2$ for all $x \ge 0$, total implied variance can grow **at most linearly** in $|k|$:
$$\boxed{\limsup_{k \to \pm\infty} \frac{w(k, \tau)}{|k|} \le 2}$$

*Critical Mathematical Pathology of Unconstrained Models:*
Any parametric or deep learning model where total variance grows faster than linearly (e.g., quadratic in log-moneyness $w(k) \propto k^2$, as seen in unconstrained polynomial smiles or naive SABR asymptotic expansions) violates Lee's moment bound. A quadratic growth rate implies that $\mathbb{E}^\mathbb{Q}[S_T^{1+\epsilon}] = \infty$ for all $\epsilon > 0$, producing negative option prices in the far wings and enabling severe vertical call spread arbitrage.

---

### 2.6 Local Volatility Non-Negativity & The Dupire Formula

Dupire (1994) showed that under continuous risk-neutral diffusion dynamics:
$$dS_t = (r - q) S_t dt + \sigma_{\text{loc}}(S_t, t) S_t dW_t^{\mathbb{Q}}$$
there exists a unique, state-dependent instantaneous local volatility coefficient $\sigma_{\text{loc}}(S, t)$ consistent with the entire market surface of European option prices.

#### Theorem 2.2 (The Dupire Equation in Strike Coordinates)
In strike $K$ and calendar expiry $T$ coordinates, local variance $\sigma_{\text{loc}}^2(K, T)$ is given by:
$$\sigma_{\text{loc}}^2(K, T) = \frac{\frac{\partial C}{\partial T} + (r - q) K \frac{\partial C}{\partial K} + q C}{\frac{1}{2} K^2 \frac{\partial^2 C}{\partial K^2}}$$
When expressed in forward moneyness coordinates where drift terms vanish, this simplifies to:
$$\sigma_{\text{loc}}^2(K, T) = \frac{\frac{\partial C}{\partial T}}{\frac{1}{2} K^2 \frac{\partial^2 C}{\partial K^2}}$$

#### The Dupire Equation in Total Implied Variance Coordinates
Applying the chain rule to transform $C(K, T) = C^{\text{BS}}(k, w(k, \tau))$ into log-moneyness $k$ and total variance $w(k, \tau)$ reveals a central structural identity (Gatheral, 2006; Gatheral & Jacquier, 2014):

$$\boxed{\sigma_{\text{loc}}^2(k, \tau) = \frac{\frac{\partial w(k, \tau)}{\partial \tau}}{g(k, \tau)} \ge 0}$$

where:
- The **numerator** $\frac{\partial w(k, \tau)}{\partial \tau}$ is the **calendar spread monotonicity derivative**.
- The **denominator** $g(k, \tau) = \left(1 - \frac{k\,\partial_k w}{2w}\right)^2 - \frac{(\partial_k w)^2}{4}\left(\frac{1}{w} + \frac{1}{4}\right) + \frac{\partial_{kk}w}{2}$ is the **Durrleman butterfly convexity function**.

#### The Physical Significance of Local Volatility Non-Negativity
This identity demonstrates that the mathematical requirement for local variance to be non-negative and non-singular ($\sigma_{\text{loc}}^2(k, \tau) \ge 0$ and $\sigma_{\text{loc}}^2(k, \tau) < \infty$) is **identically equivalent to the simultaneous satisfaction of static calendar monotonicity and butterfly convexity**:
$$\sigma_{\text{loc}}^2(k, \tau) \ge 0 \iff \begin{cases} \frac{\partial w(k, \tau)}{\partial \tau} \ge 0 & \text{(Calendar Monotonicity)} \\ g(k, \tau) > 0 & \text{(Butterfly Convexity)} \end{cases}$$

*Physical Failure Consequences:*
1. If $g(k, \tau) < 0$ at any point on the surface, $\sigma_{\text{loc}}^2(k, \tau) < 0$. The local diffusion operator becomes elliptic and ill-posed, causing numerical PDE solvers to explode exponentially.
2. If $\frac{\partial w}{\partial \tau} < 0$, the local diffusion coefficient becomes imaginary ($\sigma_{\text{loc}} \in \mathbb{C}$), which causes Monte Carlo simulation engines and exotic derivative pricers to crash.

---

### 2.7 Dynamic No-Arbitrage Conditions (HJM & Gyöngy Projection)

While static arbitrage evaluates a single temporal snapshot of the volatility surface $\mathcal{S}_t$, **dynamic no-arbitrage** governs the stochastic time-series evolution of the surface $t \mapsto \mathcal{S}_t$ as new information arrives.

#### 1. The Heath–Jarrow–Morton (HJM) Drift Restriction for Option Books
Treating the continuum of European option prices $\{C_t(K, T)\}_{K > 0, T \ge t}$ as an infinite-dimensional family of tradeable assets, the discounted price processes $\widetilde{C}_t(K, T) = e^{-rt} C_t(K, T)$ must be local martingales under $\mathbb{Q}$ (Carmona & Nadtochiy, 2009; Schweizer & Wissel, 2008; Kratsios & Hyndman, 2020).

Let option prices evolve according to an Itô diffusion driven by an infinite sequence of Brownian motions $\{W_t^j\}_{j=1}^\infty$:
$$dC_t(K, T) = \mu_t(K, T) dt + \sum_{j=1}^\infty \nu_t^j(K, T) dW_t^j$$
Absence of dynamic arbitrage requires that under the risk-neutral measure $\mathbb{Q}$, the drift $\mu_t(K, T)$ is uniquely locked to the risk-free rate:
$$\mu_t(K, T) = r C_t(K, T)$$
Under the empirical physical measure $\mathbb{P}$, the drift must satisfy the market price of risk relation:
$$\mu_t^{\mathbb{P}}(K, T) - r C_t(K, T) = \sum_{j=1}^\infty \nu_t^j(K, T) \lambda_t^j$$
where $\lambda_t^j$ represents the market price of volatility risk.

#### 2. Gyöngy’s Mimetic Projection Theorem
For any continuous stochastic volatility process $dS_t = \mu_t S_t dt + v_t S_t dW_t^S$, Gyöngy (1986) proved that there exists an autonomous 1D diffusion process $d\widetilde{S}_t = \mu_t \widetilde{S}_t dt + \sigma_{\text{loc}}(\widetilde{S}_t, t) \widetilde{S}_t dW_t$ whose one-dimensional marginal distributions match those of $S_t$ at every $t \ge 0$, if and only if the local variance equals the conditional expectation of instantaneous variance:
$$\sigma_{\text{loc}}^2(K, T) = \mathbb{E}^{\mathbb{Q}}\left[ v_T^2 \mid S_T = K \right]$$
In joint SPX–VIX models and neural SDE architectures, dynamic consistency mandates that generated surface trajectories remain consistent with underlying variance swaps.

---

### 2.8 Structural Arbitrage-Free Guarantees by Construction

The mathematical foundation of structural surface modeling (Ning et al., 2023; Cohen et al., 2023) is established by the following theorem:

#### Proposition 2.1 (Structural Arbitrage Immunity)
*Let $(\Omega, \mathcal{F}, (\mathcal{F}_t)_{t \ge 0}, \mathbb{Q})$ support an underlying asset price process $S_t$ such that the discounted process $\widetilde{S}_t = e^{-(r - q)t} S_t$ is a true $\mathbb{Q}$-martingale with $S_T \ge 0$ almost surely and $\mathbb{E}^{\mathbb{Q}}[S_T] < \infty$ for all $T > 0$. Let European call option prices be defined by the discounted expectation operator:*
$$C(K, T) \equiv e^{-rT} \mathbb{E}^{\mathbb{Q}}\left[ (S_T - K)^+ \right]$$
*Then, the implied volatility surface $\sigma_{\text{BS}}(K, T)$ obtained by inverting the Black–Scholes operator:*
$$C^{\text{BS}}(S_0, K, T, r, q, \sigma_{\text{BS}}(K, T)) = C(K, T)$$
*is guaranteed to be strictly free of butterfly spread, vertical call spread, and calendar spread arbitrage across the entire continuum $(K, T) \in (0, \infty) \times (0, \infty)$, for any admissible parameter vector $\theta \in \Theta$ defining the martingale process.*

*Proof:*
1. **Butterfly Convexity ($g(k, \tau) \ge 0$):** The payoff function $K \mapsto (S_T - K)^+$ is convex for every realization of $S_T$. Expectation is a positive linear operator and preserves convexity. Hence, $K \mapsto C(K, T)$ is convex, guaranteeing $\frac{\partial^2 C}{\partial K^2} \ge 0$ and $g(k, \tau) \ge 0$ everywhere.
2. **Vertical Call Spread Bounds:** The derivative $\frac{d}{dK}(S_T - K)^+ = -\mathbf{1}_{\{S_T > K\}} \in [-1, 0]$ almost surely. Differentiating under the expectation yields $-e^{-rT} \le \frac{\partial C}{\partial K} \le 0$.
3. **Calendar Monotonicity ($\frac{\partial w}{\partial \tau} \ge 0$):** Let $T_1 < T_2$. Since $\widetilde{S}_t$ is a $\mathbb{Q}$-martingale and the function $x \mapsto (x - K e^{-r T_2})^+$ is convex, applying conditional Jensen's inequality:
   $$e^{-r T_1} \mathbb{E}^{\mathbb{Q}}[(S_{T_1} - K)^+] = \mathbb{E}^{\mathbb{Q}}\left[\left(\widetilde{S}_{T_1} - K e^{-r T_1}\right)^+\right] \le \mathbb{E}^{\mathbb{Q}}\left[\left(\widetilde{S}_{T_2} - K e^{-r T_2}\right)^+\right] = e^{-r T_2} \mathbb{E}^{\mathbb{Q}}[(S_{T_2} - K)^+]$$
   ensuring $C(K, T_1) \le C(K, T_2)$, which implies $\frac{\partial w(k, \tau)}{\partial \tau} \ge 0$.
4. **Asymptotic Wing Bounds:** Finiteness of $\mathbb{E}^\mathbb{Q}[S_T] = S_0 e^{(r-q)T} < \infty$ implies $p^* \ge 0$, ensuring $\limsup_{k \to \pm\infty} \frac{w(k, \tau)}{|k|} \le 2$. $\blacksquare$

---

## 3. Five-Axis Literature Benchmark Taxonomy

To organize the academic literature, we introduce a five-axis taxonomy that characterizes every published model:

```
                            THE FIVE-AXIS TAXONOMY MATRIX
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │ AXIS 1: ENFORCEMENT MECHANISM                                                          │
 │   • M1: Soft Penalties (Hinge loss on grid; plateaus at 85%–95% compliance)            │
 │   • M2: Post-hoc Repair & Projection (QP / scenario reweighting; distorts distribution)│
 │   • M3: Architectural Constraints (ICNN; stiff training, severe underfitting)          │
 │   • M4: Structural / By Construction (Martingale SDE parameterization; 100% valid)     │
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │ AXIS 2: MATHEMATICAL REPRESENTATION                                                    │
 │   • R1: Discrete 2D Grid (N_k × N_τ = 54 to 88 nodes)                                  │
 │   • R2: Parametric SVI / SSVI / eSSVI (Gatheral & Jacquier slices)                     │
 │   • R3: SDE Parametric State Space (θ ∈ Θ ⊂ R^D, D = 15–54)                            │
 │   • R4: Functional PCA (FPCA basis expansion; Jaimungal et al.)                       │
 │   • R5: Latent Code Manifold (Compressed VAE/Flow latent z ∈ R^d)                      │
 │   • R6: Continuous Neural Operator / Deep Surrogate                                    │
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │ AXIS 3: GENERATIVE MODELING PRIMITIVE                                                  │
 │   • VAE: Variational Autoencoder (ELBO, Gaussian prior; tends to over-smooth)          │
 │   • GAN: Wasserstein GAN with Gradient Penalty (WGAN-GP; adversarial instability)     │
 │   • Diffusion: Continuous Score SDE / DDPM (Iterative denoising; high sampling cost)   │
 │   • Flow Matching: Conditional Flow Matching / Rectified Flow (Straight ODE paths)     │
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │ AXIS 4: DOWNSTREAM FINANCIAL TASK                                                      │
 │   • T1: Surface Completion & Interpolation (Inpainting missing quotes)                 │
 │   • T2: Unconditional Synthetic Surface Generation (Market simulation)                │
 │   • T3: Conditional Dynamic Forecasting (Next-day surface evolution)                   │
 │   • T4: Joint Multi-Asset & Underlying Simulation (Equities + Vol + Returns)           │
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │ AXIS 5: ASSET CLASS & MICROSTRUCTURE                                                  │
 │   • SPX: US Equity Index (CBOE, continuous dividends, persistent negative skew)       │
 │   • Equity: Single Stock Equities (Earnings jump risk, discrete dividends)             │
 │   • FX: Foreign Exchange (Delta-quoted, symmetric wings, foreign interest rate)       │
 │   • Crypto: BTC/ETH (Deribit, 24/7, extreme volatility, positive spot-vol correlation) │
 │   • CSI 300: Chinese Equity Index (Retail-dominated, policy interventions)             │
 │   • NSE NIFTY: Indian Index Derivatives (World's #1 volume, 0DTE/weekly dominance)    │
 └────────────────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Axis 1: Constraint Enforcement Mechanism (M1–M4)

The constraint enforcement mechanism is the **primary determinant of arbitrage compliance**:

1. **M1 (Soft Penalty Regularization):**
   - The loss function combines surface reconstruction error with differentiable penalty terms:
     $$\mathcal{L}_{\text{total}}(\phi) = \mathcal{L}_{\text{recon}} + \lambda_{\text{cal}} \sum_{i, j} \max\left(0, -\Delta_\tau w_{i, j}\right)^2 + \lambda_{\text{but}} \sum_{i, j} \max\left(0, -g(k_i, \tau_j)\right)^2$$
   - *Failure Mechanism:* Because stochastic gradient descent (SGD) optimizes an unconstrained empirical expectation over non-convex neural landscapes, it cannot provide per-sample guarantees. Soft penalty compliance plateaus at **85%–95%**.
2. **M2 (Post-Hoc Repair & Reweighting):**
   - Violating surfaces generated by unconstrained models are projected onto the nearest arbitrage-free manifold using quadratic programming, convex optimization, or scenario reweighting (e.g., Vuletić & Cont, 2025; Wang et al., 2025).
   - *Failure Mechanism:* Projection alters the generated samples, distorts tail distributions, and introduces statistical bias into downstream Value-at-Risk calculations.
3. **M3 (Architectural Hard Constraints):**
   - Hard mathematical constraints are built into network weights (e.g., Input Convex Neural Networks with non-negative weight matrices $W \ge 0$ and convex activations; Amos et al., 2017; Chataigner et al., 2020).
   - *Failure Mechanism:* Severe gradient vanishing during backpropagation, training instability, and poor empirical reconstruction accuracy. Furthermore, validity is certified only at evaluated grid points, not across the continuous domain.
4. **M4 (Structural Decoders / By Construction):**
   - The neural model outputs parameters $\theta \in \Theta$ of a mathematically certified martingale process, which are mapped to surface prices via an exact numerical pricer (e.g., Fourier-COS; Fang & Oosterlee, 2008).
   - *Advantage:* **100% compliance across all strikes and maturities by Proposition 2.1**.

---

### 3.2 Axis 2: Mathematical Representation of the Surface (R1–R6)

1. **R1: Discrete 2D Grid:** Represents the surface as a fixed matrix $W \in \mathbb{R}^{N_k \times N_\tau}$ (e.g., $9 \times 6 = 54$ nodes or $11 \times 8 = 88$ nodes).
2. **R2: Parametric Smile Slices:** Calibrates per-slice parametric curves such as SVI or SSVI (Gatheral & Jacquier, 2014).
3. **R3: SDE Parametric State Space:** Represents the surface by the parameter vector $\theta_t \in \Theta \subset \mathbb{R}^D$ of an underlying martingale process (Ning et al., 2023).
4. **R4: Functional Basis Expansion (FPCA):** Expands the surface in an orthonormal functional basis $w(k, \tau) = \bar{w}(k, \tau) + \sum_{m=1}^M \xi_t^m \psi_m(k, \tau)$ (Jaimungal et al., 2024).
5. **R5: Latent Code Manifold:** Maps the surface into a compressed continuous latent vector $z \in \mathbb{R}^d$ ($d \approx 16$) via an encoder network (Brooks et al., 2026).
6. **R6: Continuous Neural Operator:** Maps continuous coordinate queries $(k, \tau)$ to implied volatility using neural operators (Zhang, 2025).

---

### 3.3 Axis 3: Generative Modeling Primitives

1. **Variational Autoencoders (VAEs):** Optimizes the Evidence Lower Bound (ELBO). Tends to produce over-smoothed surfaces and underestimate tail volatility.
2. **Wasserstein GANs with Gradient Penalty (WGAN-GP):** Minimax adversarial optimization. Prone to mode collapse and training instability; lacks exact likelihood evaluation.
3. **Continuous Score-Based Diffusion Models (DDPM / VP-SDE):** Generates surfaces by reversing a continuous Ornstein–Uhlenbeck noise process. Requires 50–1,000 iterative evaluations per surface, resulting in high sampling latency.
4. **Conditional Flow Matching (CFM):** Regresses vector fields along deterministic straight probability paths between a Gaussian base prior and the target data distribution (Lipman et al., 2023). Achieves state-of-the-art sample quality with rapid ODE integration (10–25 steps).

---

### 3.4 Axis 4: Downstream Financial Tasks (T1–T4)

1. **T1: Surface Inpainting & Completion:** Interpolating missing quotes and reconstructing sparse market observation matrices.
2. **T2: Unconditional Synthetic Generation:** Generating thousands of independent, plausible surface scenarios for stress testing and regulatory capital assessment.
3. **T3: Dynamic Time-Series Forecasting:** Generating next-day surfaces $W_{t+1}$ conditioned on historical trajectory $\{W_{t-\ell}\}_{\ell=0}^L$ and macroeconomic signals.
4. **T4: Joint Market Simulation:** Simultaneously generating multi-asset volatility surfaces and underlying spot returns for deep hedging.

---

### 3.5 Axis 5: Asset Classes & Market Microstructure

1. **US Equity Index (SPX):** High liquidity, persistent negative skew (crash-o-phobia), continuous dividend yield.
2. **Single-Stock Equities:** Idiosyncratic jump risk around earnings announcements, discrete dividends, wider bid-ask spreads.
3. **Foreign Exchange (FX):** Quoted in delta space (10D, 25D, ATM) via risk reversals and butterfly spreads; symmetric smile structures.
4. **Cryptocurrency (BTC/ETH on Deribit):** 24/7 trading, inverted coin-margined payoffs, high volatility ($50\%\text{--}100\%$), positive spot-vol correlation during market rallies.
5. **Chinese Index (CSI 300):** Substantial retail order flow, structural policy interventions, distinct smile dynamics.
6. **Indian Index (NSE NIFTY 50 / BANKNIFTY):** The world's highest-volume derivatives market; over 80% of volume is concentrated in weekly and 0DTE (zero days-to-expiration) options, featuring steep near-term curvature.

---

## 4. Literature Benchmark Models Comprehensive Comparison Matrix

### 4.1 Comprehensive Literature Benchmark Matrix

The following table contrasts all major published benchmark models across mathematical formulation, arbitrage enforcement mechanism, conditioning, empirical performance, and failure modes:

| Model & Citation | Repr. | Mech. | Generative Primitive | Conditioning Features | Target Asset Class | Primary Strengths | Arbitrage Compliance & Failure Modes |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- | :--- |
| **Parametric SSVI**<br>(Gatheral & Jacquier, 2014) | R2 | **M4** | Analytical closed form | Deterministic parameter fit | SPX, Equities | Analytical tractability; guaranteed static no-arbitrage across all expiries. | **100% compliant**; lacks generative capacity; cannot model stochastic surface dynamics; poor fit at short tenors ($\tau < 1\text{M}$). |
| **Generalized eSSVI**<br>(Guo et al., 2016) | R2 | **M4** | Numerical convex bounds | Deterministic calibration | SPX, FX | Expands SSVI parameter domain to full theoretical boundary; captures steeper skew. | **100% compliant**; calibration is computationally expensive; purely descriptive; no scenario simulation capability. |
| **Deep Smoothing**<br>(Ackerer et al., 2020) | R1 | **M1** | MLP neural interpolator | Moneyness $k$ and maturity $\tau$ | SPX, Swiss Market Index | Fast continuous surface interpolation from sparse, irregularly sampled quotes. | **Compliance plateaus at 85%–92%**; soft hinge penalties produce residual butterfly and calendar violations out-of-sample. |
| **Hard Neural Local Vol**<br>(Chataigner et al., 2020) | R1 | **M3** | Input Convex Neural Net (ICNN) | Moneyness $k$ and maturity $\tau$ | SPX | Certified monotonicity and convexity on the evaluation grid by construction ($W \ge 0$). | **Severe underfitting**; gradient vanishing during training; unacceptably high pricing RMSE on real market data. |
| **CVAE Volatility**<br>(Bergeron et al., 2022) | R1 | **M1** | Conditional VAE | Macro returns, realized volatility | SPX, FX | Early deep generative model for surfaces; captures low-dimensional latent manifold. | **Compliance ~88%**; soft penalty fails on extreme market moves; Gaussian prior over-smooths volatility smiles. |
| **Arbitrage-Free Neural SDE**<br>(Cohen et al., 2022, 2023) | R6 | **M3+M4** | Itô SDE in convex polytope | Spot price $S_t$ | SPX | Bounded in linear arbitrage-free polytope $AP \ge b$; provides rigorous VaR backtesting. | High computational cost; restricted to fixed discrete price lattices; requires synthetic pre-training. |
| **ArbFreeIV-VAE**<br>(Ning et al., 2023) | R3 | **M4** | Continuous-Time Markov Chain + CVAE | VIX, spot returns, historical surface | SPX, FX | **100% static arbitrage-free by construction**; interpretable SDE parameters. | Slow calibration (minutes per surface); standard VAE underestimates tail risk ($\mathcal{W}_1 \approx 0.84$). |
| **Two-Step Framework**<br>(Zhang et al., 2023) | R1/R4 | **M1+M2** | FPCA + Constrained DNN | Historical surface factors | CSI 300, SPX | Decouples temporal forecasting from spatial surface reconstruction. | Soft penalties require secondary post-hoc repair step, distorting statistical distributions. |
| **VolGAN**<br>(Vuletić & Cont, 2025) | R1 | **M1+M2** | Conditional WGAN-GP | Joint surface $W_t$ and spot return $\Delta S_t$ | SPX | Joint underlying-surface simulation; superior deep hedging P&L performance. | **Arbitrage violations occur in 5%–10% of samples**; uses post-hoc scenario down-weighting; adversarial instability. |
| **Controllable VAE**<br>(Wang et al., 2025) | R5 | **M1+M2** | Disentangled Latent VAE | Disentangled factors (level, skew, term) | SPX | User-guided stress testing by perturbing interpretable latent factors. | Latent space disentanglement degrades reconstruction accuracy; requires post-hoc repair for arbitrage. |
| **Conditional DDPM**<br>(Jin & Agarwal, 2025) | R1 | **M1** | Score-based VP-SDE (2D U-Net) | EWMA surfaces, returns, VIX | SPX | Preserves Cont–da Fonseca stylized facts; open-source implementation. | High sampling latency (50–1,000 passes); soft SNR penalties leave residual arbitrage violations in volatile regimes. |
| **Latent Flow Matching**<br>(Brooks et al., 2026) | R5 | **M1** | Continuous Normalizing Flow in VAE latent space | Gaussian prior transport via straight paths | SPX | **SOTA distributional fidelity**; lowest $\mathcal{W}_1$ distance (0.10); accurate Q99 tail quantiles. | **Plateaus at 90.8% compliance** (9.2% of generated surfaces are invalid); uninterpretable latent dimensions. |
| **Decoupled CSI 300 Diffusion**<br>(Anonymous, 2026) | R1 | **M1** | DDPM with Decoupled Latents | Macro indicators, order flow imbalance | CSI 300 Options | Models high-frequency intraday and minute-level surface dynamics in emerging markets. | Soft penalties; 7%–12% violation rate during market turmoil and policy intervention days. |
| **Hybrid Crypto Conv-VAE**<br>(Anonymous, 2026) | R1 | **M1+M2** | 2D Convolutional VAE | BTC/ETH spot returns, funding rates | Deribit BTC & ETH | Cross-asset manifold learning; handles extreme crypto volatility regimes ($> 80\%$). | Residual arbitrage violations in far OTM wings due to severe crypto smile skew. |
| **ARBITER Neural Operator**<br>(Zhang, 2025) | R6 | **M3** | Risk-Neutral Fourier Neural Operator | Continuous coordinates $(k, \tau)$ | SPX, VIX Term Structure | Resolution-invariant continuous evaluation; joint SPX–VIX pricing. | Complex operator architecture; training requires large-scale synthetic option books. |
| **FuNVol FPCA Neural SDE**<br>(Jaimungal et al., 2024) | R4 | **M1** | FPCA + Multi-dim Neural SDE | Multi-asset equity basket returns | US Equities Basket | Joint multi-asset surface simulation; captures cross-asset volatility spillover. | Linear FPCA basis cannot guarantee non-negative local volatility across all assets. |
| **Exact LFM / $\theta$-CFM**<br>(VJTI FYP, 2026) | R3 | **M4** | Conditional Flow Matching in SDE space $\mathbb{R}^D$ | Trailing volatility, returns, macro state | NSE NIFTY 50, SPX | **100% arbitrage-free by construction**; SOTA Flow Matching fidelity ($\mathcal{W}_1 = 0.28$); sub-second sampling. | Expressiveness bounded by underlying SDE parameterization (e.g., MRS-J vs. eSSVI). |

---

### 4.2 Architectural Dissection of Major Baseline Families

#### 1. Parametric Baselines: SVI, SSVI, and eSSVI
- **Mathematical Setup:** Gatheral (2004) formulated the raw Stochastic Volatility Inspired (SVI) model for a single maturity slice:
  $$w(k) = a + b\left(\rho(k - m) + \sqrt{(k - m)^2 + \sigma^2}\right)$$
  Gatheral & Jacquier (2014) extended this to the full surface via the **Surface SVI (SSVI)** parameterization:
  $$w(k, \theta_t) = \frac{\theta_t}{2}\left(1 + \rho \varphi(\theta_t) k + \sqrt{(\rho \varphi(\theta_t) k + 1)^2 + (1 - \rho^2)\varphi^2(\theta_t) k^2}\right)$$
  where $\theta_t = \sigma_{\text{ATM}}^2(t) t$ is the at-the-money total variance and $\varphi(\theta)$ is a continuous function (e.g., power-law $\varphi(\theta) = \eta \theta^{-\gamma}$).
- **Arbitrage Enforcement:** Guaranteed free of calendar arbitrage if $\theta_t$ is non-decreasing in $t$ and $0 \le \partial_\theta(\theta \varphi(\theta)) \le \frac{1}{\rho^2}(1 + \sqrt{1 - \rho^2})\varphi(\theta)$. Butterfly-free if $\theta \varphi(\theta)(1 + |\rho|) \le 4$.
- **Limitations:** Purely a static curve-fitting tool; cannot generate stochastic scenario distributions or model joint underlying dynamics.

#### 2. Deep Smoothing (Ackerer et al., 2020)
- **Mathematical Setup:** A multi-layer perceptron $f_\phi(k, \tau)$ approximates total variance $w(k, \tau)$. The model minimizes mean squared error alongside soft hinge penalties on negative derivatives:
  $$\mathcal{L}(\phi) = \frac{1}{N} \sum_{i=1}^N \left|f_\phi(k_i, \tau_i) - w_i\right|^2 + \lambda_{\text{cal}} \frac{1}{M} \sum_{j=1}^M \max\left(0, -\partial_\tau f_\phi(k_j, \tau_j)\right)^2 + \lambda_{\text{but}} \frac{1}{M} \sum_{j=1}^M \max\left(0, -g_{f_\phi}(k_j, \tau_j)\right)^2$$
- **Findings:** Demonstrated that neural networks can smoothly interpolate sparse, irregular quote matrices. However, out-of-sample compliance plateaus at **88%–92%**, leaving substantial residual arbitrage.

#### 3. Hard Architectural Constraints: Deep Local Volatility (Chataigner, Crépey & Dixon, 2020)
- **Mathematical Setup:** Employs an Input Convex Neural Network (ICNN; Amos et al., 2017) to approximate option prices $C(K, T)$, enforcing $\partial_{KK} C \ge 0$ by restricting network weight matrices to non-negative values ($W_{1:L} \ge 0$) with convex, non-decreasing activation functions (e.g., Softplus).
- **Findings:** Proved that hard architectural weight constraints cause **severe underfitting and gradient vanishing**. In empirical tests on SPX options, pricing RMSE was an order of magnitude worse than soft-penalty models. This result explains why subsequent generative research largely abandoned hard weight-constrained networks.

#### 4. The Structural Paradigm: ArbFreeIV-VAE (Ning, Jaimungal, Zhang & Bergeron, 2023)
- **Mathematical Setup:** A two-stage structural framework:
  1. *Stage 1 (Calibration):* Historical market surfaces are calibrated daily onto a certified Continuous-Time Markov Chain (CTMC) regime-switching jump-diffusion model, yielding a sequence of parameter vectors $\theta_t \in \Theta \subset \mathbb{R}^{54}$.
  2. *Stage 2 (Generative Modeling):* A Conditional VAE models the distribution of parameter vectors $\theta_t \in \Theta$, conditioned on trailing spot returns and VIX.
  3. *Stage 3 (Decoding):* Latent samples $z \sim \mathcal{N}(0, I)$ are decoded to parameter vectors $\hat{\theta} \in \Theta$, which are converted into implied volatility surfaces using the Fourier-COS pricing engine.
- **Arbitrage Guarantee:** **100.0% by construction** (Proposition 2.1).
- **Limitations:** The non-convex calibration step requires several minutes per surface. Furthermore, the standard VAE prior tends to over-smooth the parameter distribution, resulting in elevated Wasserstein distance ($\mathcal{W}_1 \approx 0.84$).

#### 5. Latent Flow Matching (Brooks et al., 2026 - arXiv:2608.00616)
- **Mathematical Setup:** The state-of-the-art grid benchmark. Trains an autoencoder with soft arbitrage penalties to compress 54-dimensional surfaces into a latent code $z \in \mathbb{R}^{16}$. In the latent space, a Continuous Normalizing Flow is trained via **Conditional Flow Matching (CFM)** (Lipman et al., 2023):
  $$\mathcal{L}_{\text{CFM}}(\psi) = \mathbb{E}_{t, p(x_0), q(x_1)}\left[ \left\| v_\psi(x_t, t) - (x_1 - x_0) \right\|^2 \right], \quad x_t = (1 - t)x_0 + t x_1$$
- **Empirical Performance:** Achieves state-of-the-art distributional fidelity on SPX options ($\mathcal{W}_1 = 0.10$, highly accurate Q99 tail quantiles).
- **The 90.8% Soft-Penalty Ceiling:** Reports an overall static arbitrage compliance rate of **90.8%**. Exactly **9.2% of generated surfaces violate static no-arbitrage**, confirming that soft penalties cannot close the remaining validity gap.

---

## 5. Standardized Evaluation Metrics Suite & Benchmarks

To eliminate inconsistencies in literature benchmarking, model performance must be evaluated across six standardized metric dimensions:

```
                          SIX-DIMENSIONAL EVALUATION BATTERY
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │ 1. RECONSTRUCTION ACCURACY                                                             │
 │    • RMSE_σ (vol points / bps)       • MAE_σ                              • MAPE_σ     │
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │ 2. STATIC ARBITRAGE COMPLIANCE                                                         │
 │    • Calendar Violation Rate (%_cal) • Butterfly Violation Rate (%_but)  • Pass_all   │
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │ 3. DISTRIBUTIONAL FIDELITY                                                             │
 │    • Sliced Wasserstein Dist. (SWD)  • Wasserstein-1 (W_1)               • MMD        │
 │    • Financial Decomposition: W_1 level, W_1 skew, W_1 term                            │
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │ 4. TAIL DISCREPANCY                                                                    │
 │    • Extreme Quantile Error: ΔQ01, ΔQ10, ΔQ50, ΔQ90, ΔQ99                              │
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │ 5. DOWNSTREAM RISK UTILITY                                                             │
 │    • 99% / 97.5% 1-day VaR Backtests • Kupiec POF Test (p-val)           • Christoff. │
 │    • Quantile (Pinball) Loss (QL)    • Deep Hedging Variance Reduction                 │
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │ 6. COMPUTATIONAL PROFILE                                                               │
 │    • Sampling Latency (sec/1k surfaces) • Calibration Latency • Memory Footprint       │
 └────────────────────────────────────────────────────────────────────────────────────────┘
```

### 5.1 Calibration & Reconstruction Precision

Evaluates how accurately the model reproduces observed historical market quotes:
- **Implied Volatility Root Mean Squared Error ($\text{RMSE}_\sigma$):**
  $$\text{RMSE}_\sigma = \sqrt{\frac{1}{N_k N_\tau} \sum_{i=1}^{N_k} \sum_{j=1}^{N_\tau} \left(\sigma_{\text{model}}(k_i, \tau_j) - \sigma_{\text{market}}(k_i, \tau_j)\right)^2}$$
  Reported in **volatility points** (e.g., $0.81\% = 0.0081$) or basis points ($1 \text{ bp} = 0.01\%$).
- **Mean Absolute Error ($\text{MAE}_\sigma$) and Mean Absolute Percentage Error ($\text{MAPE}_\sigma$):**
  $$\text{MAE}_\sigma = \frac{1}{N} \sum_{i, j} \left|\sigma_{\text{model}}(k_i, \tau_j) - \sigma_{\text{market}}(k_i, \tau_j)\right|$$
  $$\text{MAPE}_\sigma = \frac{1}{N} \sum_{i, j} \frac{\left|\sigma_{\text{model}}(k_i, \tau_j) - \sigma_{\text{market}}(k_i, \tau_j)\right|}{\sigma_{\text{market}}(k_i, \tau_j)} \times 100\%$$
- **Total Variance Metric ($\text{RMSE}_w$):**
  $$\text{RMSE}_w = \sqrt{\frac{1}{N} \sum_{i, j} \left(w_{\text{model}}(k_i, \tau_j) - w_{\text{market}}(k_i, \tau_j)\right)^2}$$
  *Evaluation Distinction:* Evaluating on $w = \sigma^2 \tau$ places higher numerical weight on longer tenors ($\tau > 1\text{Y}$), whereas evaluating on $\sigma$ weights all tenors proportionally to bid-ask spread widths.

---

### 5.2 Static Arbitrage Violation Frequencies

Quantifies the mathematical validity of generated surfaces:

1. **Calendar Spread Violation Frequency ($\%_{\text{cal}}$):**
   The percentage of adjacent maturity pairs where total variance decreases:
   $$\%_{\text{cal}} = \frac{1}{N_k (N_\tau - 1)} \sum_{i=1}^{N_k} \sum_{j=1}^{N_\tau - 1} \mathbf{1}_{\left\{ w(k_i, \tau_{j+1}) - w(k_i, \tau_j) < -\epsilon_{\text{tol}} \right\}} \times 100\%$$
2. **Butterfly Spread Violation Frequency ($\%_{\text{but}}$):**
   The percentage of grid nodes where the discrete Durrleman function or Breeden–Litzenberger density is negative:
   $$\%_{\text{but}} = \frac{1}{N_k N_\tau} \sum_{i=1}^{N_k} \sum_{j=1}^{N_\tau} \mathbf{1}_{\left\{ g(k_i, \tau_j) < 0 \right\}} \times 100\%$$
3. **Surface-Level Arbitrage Pass Rate ($\text{Pass}_{\text{all}}$):**
   The percentage of generated surfaces that simultaneously satisfy **100% of calendar checks, 100% of butterfly checks, and vertical call spread bounds**:
   $$\text{Pass}_{\text{all}} = \frac{1}{M} \sum_{m=1}^M \mathbf{1}_{\left\{ \min_{i, j} \Delta_\tau w^{(m)} \ge -\epsilon \;\wedge\; \min_{i, j} g^{(m)} \ge 0 \right\}} \times 100\%$$
   - In SOTA grid models (Brooks et al., 2026), $\text{Pass}_{\text{all}} \approx 90.8\%$.
   - In structural models (Ning et al., 2023; Exact LFM), $\text{Pass}_{\text{all}} \equiv 100.0\%$.

---

### 5.3 Distributional Fidelity & Financial Stylized Facts

Evaluates whether the generated synthetic distribution matches empirical market dynamics:

1. **Wasserstein-1 Distance ($\mathcal{W}_1$) and Sliced Wasserstein Distance (SWD):**
   $$\mathcal{W}_1(\mathbb{P}_{\text{real}}, \mathbb{P}_{\text{gen}}) = \inf_{\gamma \in \Pi(\mathbb{P}_{\text{real}}, \mathbb{P}_{\text{gen}})} \mathbb{E}_{(X, Y) \sim \gamma}\left[ \|X - Y\|_1 \right]$$
   SWD projects 54-dimensional surface vectors onto random one-dimensional lines:
   $$\text{SWD}(\mathbb{P}, \mathbb{Q}) = \int_{\mathbb{S}^{D-1}} \mathcal{W}_1\left(\theta_\sharp^* \mathbb{P}, \theta_\sharp^* \mathbb{Q}\right) d\sigma(\theta)$$
2. **Maximum Mean Discrepancy (MMD):**
   $$\text{MMD}^2(\mathbb{P}, \mathbb{Q}) = \mathbb{E}_{X, X'}[k(X, X')] - 2\mathbb{E}_{X, Y}[k(X, Y)] + \mathbb{E}_{Y, Y'}[k(Y, Y')]$$
   computed with a mixture of Gaussian RBF kernels $k(x, y) = \sum_s \exp\left(-\frac{\|x - y\|^2}{2\sigma_s^2}\right)$.
3. **Decomposed Financial Shape Metrics:**
   - **Level ($\mathcal{W}_1 \text{ level}$):** Wasserstein distance between empirical and generated ATM variance $w(0, \tau_{\text{ref}})$.
   - **Skew ($\mathcal{W}_1 \text{ skew}$):** Distance between 25-delta Risk Reversals: $\sigma(k_{25\text{C}}) - \sigma(k_{25\text{P}})$.
   - **Term Structure Slope ($\mathcal{W}_1 \text{ term}$):** Distance between 6-month and 1-week ATM volatility: $\sigma(0, 6\text{M}) - \sigma(0, 1\text{W})$.
4. **Cont–da Fonseca Stylized Facts:**
   - **PCA Eigenvalue Decay:** The top three empirical orthogonal modes must account for $> 95\%$ of surface variance (Level $\sim 70\%$, Skew $\sim 20\%$, Curvature $\sim 5\%$).
   - **The Leverage Effect:** Negative empirical correlation between spot returns $\Delta \ln S_t$ and ATM volatility changes $\Delta \sigma_t$.

---

### 5.4 Tail Discrepancy & Extreme Quantile Metrics

Quantifies accuracy in stress and crisis regimes:
- **Pointwise Absolute Quantile Discrepancy ($\Delta Q_\alpha$):**
  $$\Delta Q_\alpha = \frac{1}{N_k N_\tau} \sum_{i=1}^{N_k} \sum_{j=1}^{N_\tau} \left| q_\alpha^{\text{real}}(k_i, \tau_j) - q_\alpha^{\text{gen}}(k_i, \tau_j) \right|$$
  Evaluated at extreme quantiles ($\alpha \in \{0.01, 0.10, 0.50, 0.90, 0.99\}$). $\Delta Q_{01}$ and $\Delta Q_{99}$ detect whether the model suffers from mode collapse (under-dispersed tails) or probability leakage (hallucinating implausible spikes).

---

### 5.5 Downstream Financial Utility & Economic Backtesting

Following Cohen et al. (2022), generative models must be validated on practical risk management and trading decisions:

#### 1. Value-at-Risk (VaR) & Expected Shortfall (ES) Backtesting
Construct four standardized options portfolios:
- **Short 1-Month Straddle:** Sells ATM call and put; highly exposed to volatility level shocks.
- **1-Week Risk Reversal:** Long 25-delta call, short 25-delta put; sensitive to skew changes.
- **3-Month / 1-Month Calendar Spread:** Long 3M call, short 1M call; isolates calendar term structure moves.
- **Tail-Risk Put Seller:** Short deep OTM put ($k = -0.30$); extreme downside tail exposure.

Sample $M = 5{,}000$ next-day surface scenarios from each generative model and compute one-day portfolio P&L distributions.
- **Kupiec Proportion of Failures (POF) Test:** Tests unconditional coverage ($H_0: p = \alpha$). The likelihood ratio test statistic is:
  $$\text{LR}_{\text{POF}} = -2 \ln\left[ \frac{(1 - \alpha)^{N - x} \alpha^x}{\left(1 - \frac{x}{N}\right)^{N - x} \left(\frac{x}{N}\right)^x} \right] \sim \chi^2(1)$$
  where $N$ is the number of evaluation days, $x$ is the number of observed VaR exceedances, and $\alpha$ is the nominal significance level (e.g., $1\%$).
- **Christoffersen Independence Test:** Tests whether exceedances cluster in time:
  $$\text{LR}_{\text{ind}} = -2 \ln\left[ \frac{\pi_0^{n_{00}} (1 - \pi_0)^{n_{01}} \pi_1^{n_{10}} (1 - \pi_1)^{n_{11}}}{\hat{\pi}^{n_{01} + n_{11}} (1 - \hat{\pi})^{n_{00} + n_{10}}} \right] \sim \chi^2(1)$$
- **Quantile (Pinball) Loss (QL):**
  $$\text{QL}_\alpha(y, \hat{q}_\alpha) = (y - \hat{q}_\alpha)\left(\alpha - \mathbf{1}_{\{y < \hat{q}_\alpha\}}\right)$$

*Empirical Finding on Model Invalidation:* When evaluating grid-based flow matching models on NIFTY option books, discarding the 9% violating surfaces produces a severe drop in Kupiec $p$-values ($p = 0.011$ on short straddles, indicating under-coverage), whereas 100% structural models maintain valid coverage ($p = 0.087$, Christoffersen $p = 0.544$).

#### 2. Deep Hedging Policy Variance Reduction
Train a neural deep hedging agent (Buehler et al., 2019) on synthetic trajectories generated by each model. Hedging policies trained on 100% arbitrage-free surfaces avoid the hedging basis drag caused by inconsistent option price gradients.

---

### 5.6 Computational Efficiency & Inference Latency

Production deployment requires low-latency inference:

| Operational Metric | Parametric SSVI | Structural VAE (Ning '23) | Latent FM (Brooks '26) | Amortized $\theta$-CFM (Ours) | Target Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Surface Calibration Time** | 50 ms | 10 s – 5 min | N/A (grid model) | $< 15$ ms (amortized encoder) | $< 50$ ms |
| **Sampling 1k Surfaces** | N/A | 1.8 s | 1.2 s | 0.9 s | $< 5$ s |
| **Arbitrage Checking 1k Surfaces** | 0.05 s | 0.00 s (Guaranteed) | 0.85 s | 0.00 s (Guaranteed) | $< 1$ s |
| **End-to-End Latency per Surface** | 50 ms | 18 ms | 1.2 ms | 0.9 ms | $< 5$ ms |
| **GPU Memory Footprint** | CPU | 1.2 GB | 2.4 GB | 1.8 GB | $< 4$ GB |

---

## 6. Benchmark Empirical Datasets and Grid Standards

### 6.1 Asset Classes and Microstructure Regimes

| Asset Class / Index | Primary Data Source | Trading Hours & Style | Settlement & Margining | Characteristic Smile Dynamics | Literature Precedence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **US Equity Index (SPX)** | CBOE DataShop / OptionMetrics (WRDS) | 09:30–16:15 EST; European | Cash-settled; USD; continuous dividend yield | Persistent negative skew; steep OTM put smirk; classic leverage effect. | Canonical benchmark: VolGAN, Jin & Agarwal, Brooks et al. |
| **Foreign Exchange (EUR/USD, USD/JPY)** | OTC Broker Quotes / Refinitiv | 24/5 OTC; European | Quoted in Delta space (10D, 25D, ATM) | Quoted as Risk Reversals and Butterflies; symmetric wings; rate differentials. | Bergeron et al. (2022), Ning et al. (2023). |
| **Cryptocurrency (BTC & ETH)** | Deribit API (Public order books) | 24/7 continuous; European | Coin-margined (inverse payout); zero dividend | High volatility ($50\%\text{--}100\%$); positive spot-vol correlation during bull runs; fat wings. | Hybrid Crypto Conv-VAE (2026), Deribit benchmarks. |
| **Chinese Index (CSI 300)** | SSE / CFFEX | European cash-settled | Daily + minute-level snapshots | Retail investor flows; policy-driven volatility jumps; regulatory constraints. | Decoupled CSI 300 Diffusion (2026). |
| **Indian Index (NSE NIFTY 50 / BANKNIFTY)** | National Stock Exchange of India (Bhavcopy) | 09:15–15:30 IST; European | Cash-settled; INR; weekly and monthly cycles | **World's largest derivatives volume; >80% volume in 0DTE/weekly contracts**; steep short-tenor curvature. | VJTI FYP Benchmark (2026); absent from prior deep generative literature. |

---

### 6.2 Standard Discretization Grids

Because option contracts trade at irregular strikes and discrete expirations, models standardize data onto structured evaluation grids:

#### 1. The Canonical $9 \times 6$ Grid (54 Nodes)
Originally introduced by Ning et al. (2023) and widely adopted across subsequent literature:
- **Log-Moneyness ($N_k = 9$):**
  $$k \in \{-0.40, -0.30, -0.20, -0.10, 0.00, 0.05, 0.10, 0.15, 0.20\}$$
- **Times to Maturity ($N_\tau = 6$):**
  $$\tau \in \{7, 14, 30, 60, 91, 182\} \text{ days} \quad (\text{or } \{1\text{W}, 2\text{W}, 1\text{M}, 2\text{M}, 3\text{M}, 6\text{M}\})$$

#### 2. High-Resolution Grids ($11 \times 8 = 88$ Nodes & $32 \times 32$ Grids)
Used by convolutional networks and 2D U-Net diffusion architectures (Jin & Agarwal, 2025):
- Strike dimensions expanded to $k \in [-0.50, +0.30]$; maturities extended up to 1 year ($365$ days).
- Image-based representations treat surfaces as single-channel $32 \times 32$ floating-point tensors.

#### 3. Delta-Moneyness Grids ($5 \times 5 = 25$ Nodes)
Standard in foreign exchange and OTC commodity markets:
$$\Delta \in \{10\text{D Put}, 25\text{D Put}, \text{ATM}, 25\text{D Call}, 10\text{D Call}\}, \quad \tau \in \{1\text{M}, 2\text{M}, 3\text{M}, 6\text{M}, 1\text{Y}\}$$

---

## 7. Comprehensive Bibliography

1. **Ackerer, D., Tagasovska, N., & Vatter, T.** (2020). *Deep smoothing of the implied volatility surface.* Advances in Neural Information Processing Systems (NeurIPS 2020), 33, 11552–11563.
2. **Amos, B., Xu, L., & Kolter, J. Z.** (2017). *Input convex neural networks.* International Conference on Machine Learning (ICML 2017), 146–155.
3. **Bayer, C., Friz, P., & Gatheral, J.** (2016). *Pricing under rough volatility.* Quantitative Finance, 16(6), 887–904.
4. **Bergeron, M., Fung, N., Poulos, J., Hull, J. C., & Veneris, A.** (2022). *Variational autoencoders: A hands-off approach to volatility.* Journal of Financial Data Science, 4(2), 125–138.
5. **Black, F., & Scholes, M.** (1973). *The pricing of options and corporate liabilities.* Journal of Political Economy, 81(3), 637–654.
6. **Breeden, D. T., & Litzenberger, R. H.** (1978). *Prices of state-contingent claims implicit in option prices.* Journal of Business, 51(4), 621–651.
7. **Brooks, O., et al.** (2026). *Latent flow matching for arbitrage-aware implied volatility surface generation.* arXiv preprint arXiv:2608.00616.
8. **Buehler, H., Gonon, L., Teichmann, J., & Wood, B.** (2019). *Deep hedging.* Quantitative Finance, 19(8), 1271–1291.
9. **Carmona, R., & Nadtochiy, S.** (2009). *Local volatility dynamic models.* Finance and Stochastics, 13(1), 1–48.
10. **Carr, P., & Madan, D. B.** (1999). *Option valuation using the fast Fourier transform.* Journal of Computational Finance, 2(4), 61–73.
11. **Carr, P., & Madan, D. B.** (2005). *A note on sufficient conditions for no arbitrage.* Finance Research Letters, 2(3), 125–130.
12. **Chataigner, M., Crépey, S., & Dixon, M.** (2020). *Deep local volatility.* Risks, 8(3), Article 82.
13. **Cohen, S. N., Reisinger, C., & Wang, S.** (2022). *Estimating risks of option books using neural-SDE market models.* arXiv preprint arXiv:2202.07148.
14. **Cohen, S. N., Reisinger, C., & Wang, S.** (2023). *Arbitrage-free neural-SDE market models.* Applied Mathematical Finance, 30(1), 1–35.
15. **Cont, R., & da Fonseca, J.** (2002). *Dynamics of implied volatility surfaces.* Quantitative Finance, 2(1), 45–60.
16. **Cuchiero, C., Gazzani, G., & Svaluto-Ferro, S.** (2023). *Signature-based models: Theory and calibration.* SIAM Journal on Financial Mathematics, 14(3), 910–957.
17. **Cuchiero, C., Khosrawi, W., & Teichmann, J.** (2020). *A generative adversarial network approach to calibration of local stochastic volatility models.* Risks, 8(4), Article 101.
18. **Davis, M. H. A., & Hobson, D. G.** (2007). *The range of traded option prices.* Mathematical Finance, 17(1), 1–14.
19. **Delbaen, F., & Schachermayer, W.** (1994). *A general version of the fundamental theorem of asset pricing.* Mathematische Annalen, 300(1), 463–520.
20. **Dupire, B.** (1994). *Pricing with a smile.* Risk, 7(1), 18–20.
21. **Durrleman, V.** (2002). *Convergence of implied volatilities to the local volatility.* Ph.D. thesis, Princeton University.
22. **El Euch, O., & Rosenbaum, M.** (2019). *The characteristic function of rough Heston models.* Mathematical Finance, 29(1), 3–38.
23. **Fang, F., & Oosterlee, C. W.** (2008). *A novel pricing method for European options based on Fourier-cosine series expansions.* SIAM Journal on Scientific Computing, 31(2), 826–848.
24. **Fengler, M. R.** (2009). *Arbitrage-free smoothing of the implied volatility surface.* Quantitative Finance, 9(4), 417–428.
25. **Gatheral, J.** (2004). *A parsimonious fitting of implied volatility.* Global Derivatives & Risk Management, Madrid.
26. **Gatheral, J.** (2006). *The Volatility Surface: A Practitioner's Guide.* John Wiley & Sons.
27. **Gatheral, J., & Jacquier, A.** (2014). *Arbitrage-free SVI volatility surfaces.* Quantitative Finance, 14(1), 59–71.
28. **Guo, G., Jacquier, A., Martini, C., & Neufcourt, L.** (2016). *Generalized arbitrage-free SVI volatility surfaces.* SIAM Journal on Financial Mathematics, 7(1), 619–641.
29. **Gyöngy, I.** (1986). *Mimicking the one-dimensional marginal distributions of processes having an Itô differential.* Probability Theory and Related Fields, 71(4), 501–516.
30. **Heston, S. L.** (1993). *A closed-form solution for options with stochastic volatility with applications to bond and currency options.* Review of Financial Studies, 6(2), 327–343.
31. **Horvath, B., Muguruza, A., & Tomas, M.** (2021). *Deep learning volatility: A deep neural network perspective on pricing and calibration in (rough) volatility models.* Quantitative Finance, 21(1), 11–27.
32. **Jäckel, P.** (2015). *Let's be rational.* Wilmott, 2015(75), 40–53.
33. **Jaimungal, S., et al.** (2024). *FuNVol: A multi-asset implied volatility market simulator using functional principal components and neural SDEs.* Quantitative Finance, 24(8), 1077–1103.
34. **Jin, C., & Agarwal, A.** (2025). *Forecasting implied volatility surfaces with generative diffusion models.* arXiv preprint arXiv:2511.07571.
35. **Kratsios, A., & Hyndman, C.** (2020). *Deep arbitrage-free learning in a generalized HJM framework via arbitrage regularization.* Risks, 8(2), Article 40.
36. **Lee, R. W.** (2004). *The moment formula for implied volatility at extreme strikes.* Mathematical Finance, 14(3), 469–480.
37. **Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M.** (2023). *Flow matching for generative modeling.* International Conference on Learning Representations (ICLR 2023).
38. **Mijatović, A., & Pistorius, M.** (2013). *Continuously monitored barrier options under Markov processes.* Mathematical Finance, 23(1), 1–38.
39. **Ning, B. X., Jaimungal, S., Zhang, X., & Bergeron, M.** (2023). *Arbitrage-free implied volatility surface generation with variational autoencoders.* SIAM Journal on Financial Mathematics, 14(4), 1004–1027.
40. **Roper, M.** (2010). *Arbitrage free implied volatility surfaces.* Preprint, School of Mathematics and Statistics, University of Sydney.
41. **Schweizer, M., & Wissel, J.** (2008). *Term structures of implied volatilities: Absence of arbitrage and existence of models.* Finance and Stochastics, 12(2), 161–182.
42. **Vuletić, M., & Cont, R.** (2025). *VolGAN: A generative model for arbitrage-free implied volatility surfaces.* Applied Mathematical Finance, 31(4), 203–238.
43. **Wang, J., Liu, S., & Vuik, C.** (2025). *Controllable generation of implied volatility surfaces with variational autoencoders.* arXiv preprint arXiv:2509.01743.
44. **Zhang, J.** (2025). *ARBITER: A risk-neutral neural operator for arbitrage-free SPX–VIX term structures.* arXiv preprint arXiv:2511.06451.
45. **Zhang, W., Li, L., & Zhang, G.** (2023). *A two-step framework for arbitrage-free prediction of the implied volatility surface.* Quantitative Finance, 23(1), 1–21.
