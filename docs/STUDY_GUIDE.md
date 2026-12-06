# Study Guide: Arbitrage-Free Implied Volatility Surface Generation

A complete, from-zero guide to our final-year project. It starts with what an option is and ends with every result we report,
explaining on the way the finance, the formulas, the machine learning, the architecture of our model, the base paper we build on,
and why the results behave the way they do.

**How to read it.** Read Sections 1 to 13 in order once. Each section starts with the intuition, then gives the formulas, then
says where it shows up in the project. Afterwards, use the viva questions (Section 15) and the glossary (Section 16) for revision.
Formulas are written in LaTeX; they render in the HTML version (`docs/study_guide.html`), on GitHub, and in VS Code's Markdown
preview (Ctrl+Shift+V). Images live in `docs/study_guide_images/`.

---

## Contents

1. [The project in one page](#1-the-project-in-one-page)
2. [Finance basics: options](#2-finance-basics-options)
3. [Volatility, Black-Scholes and the implied volatility surface](#3-volatility-black-scholes-and-the-implied-volatility-surface)
4. [Arbitrage: the four rules a surface must obey](#4-arbitrage-the-four-rules-a-surface-must-obey)
5. [Why we generate surfaces, and how risk is measured](#5-why-we-generate-surfaces-and-how-risk-is-measured)
6. [Machine learning foundations](#6-machine-learning-foundations)
7. [Parametric surface models: SVI, SSVI, eSSVI](#7-parametric-surface-models-svi-ssvi-essvi)
8. [Stochastic models used by the base paper](#8-stochastic-models-used-by-the-base-paper)
9. [The base paper: Ning et al. (2023)](#9-the-base-paper-ning-et-al-2023)
10. [Our model: Exact Latent Flow Matching, architecture and working](#10-our-model-exact-latent-flow-matching-architecture-and-working)
11. [Data: how the surfaces are built](#11-data-how-the-surfaces-are-built)
12. [How we evaluate: validity, fidelity and the base paper's protocol](#12-how-we-evaluate-validity-fidelity-and-the-base-papers-protocol)
13. [Results, and why they behave the way they do](#13-results-and-why-they-behave-the-way-they-do)
14. [The codebase and how to run it](#14-the-codebase-and-how-to-run-it)
15. [Likely viva questions](#15-likely-viva-questions)
16. [Glossary](#16-glossary)

---

## 1. The project in one page

![A real NIFTY implied volatility surface](study_guide_images/s03_surface.png)
*Figure 1. A real NIFTY implied volatility surface (1 July 2024). Height is implied volatility; the floor axes are strike
(moneyness) and time to expiry.*

**The object.** Every day the options market produces an *implied volatility surface*: a 3-D shape that says how risky the market
believes an index (NIFTY 50 in India, the S&P 500 in the US) is, for every strike price and every expiry date.

**The need.** Banks, exchanges and regulators want *new* surfaces that could plausibly appear tomorrow (scenarios), to stress-test
portfolios and compute risk numbers such as Value-at-Risk. History provides only about 250 surfaces a year and very few crises, so
we train a *generative model*: a neural network that learns the distribution of past surfaces and samples new ones.

**The catch.** A surface is only usable if it contains *no static arbitrage*: no combination of options can be bought and sold for
a guaranteed, riskless profit. Ordinary generative models produce surfaces that often break these rules, because they only
*discourage* violations with a penalty in the loss.

**The base paper** (Ning, Jaimungal, Zhang and Bergeron, 2023) guarantees validity differently: it generates the *parameters of a
stochastic finance model* and prices the surface from them. That is valid by construction, but a single stochastic model is too
rigid to fit real equity-index surfaces closely, and we show that one of its models can still produce calendar arbitrage.

**Our model, Exact LFM (Exact Latent Flow Matching)**, keeps the guarantee and removes most of its cost:

1. An **exact decoder** turns *any* vector of numbers into a surface that is arbitrage-free *by mathematics*: a mixture of three
   eSSVI surfaces (an established arbitrage-free formula), averaged in price space with weights that are the same for every strike
   and maturity.
2. A **variational autoencoder (VAE)** learns to compress each real surface into just 6 numbers (a *latent code*) and to rebuild it
   *through* the exact decoder.
3. **Flow matching** learns the distribution of the 6-number codes and turns random noise into new codes; the decoder turns them
   into new, always-valid surfaces. It can be conditioned on the VIX, the market's "fear index".

![Exact LFM architecture](study_guide_images/arch.png)
*Figure 2. Our model. Top row, training: surface → encoder → 6-number code → decoder network → exact decoder → surface. Bottom row,
generation: noise → flow → code → the same decoders → new arbitrage-free surface. Navy boxes are learned networks, orange boxes are
exact mathematics, white boxes are data.*

**Main results.**

| What | Result |
|---|---|
| Fit to real surfaces (lower is better) | SPY 0.38 vs 0.72 to 2.62 vol points for the base paper's families; NIFTY 0.45 vs 0.57 to 0.79 |
| Base paper's own test, with VIX conditioning | SPY 37.67 vs 65.49 (significantly better); NIFTY 7.75 vs 8.00 (a statistical tie) |
| Validity against published grid generators (SPY) | 100% of our samples valid; 0% for every grid generator we ran |
| Realism against grid generators (SPY, sliced Wasserstein) | 0.159, the best; latent FM 0.924 |
| Risk (Value-at-Risk backtest, NIFTY) | Passes the Kupiec test on 3 of 4 books at 99% and 4 of 4 at 97.5% |

---

## 2. Finance basics: options

**Underlying / index.** The asset an option is written on. We use two stock-market indices:
- **NIFTY 50**: an index of 50 large Indian companies, traded on the National Stock Exchange (NSE).
- **SPY**: an exchange-traded fund that tracks the US S&P 500 index.

**Option.** A contract that gives the *right, but not the obligation*, to buy or sell the underlying at a fixed price on a fixed date.

| Term | Symbol | Meaning |
|---|---|---|
| Call option | $C$ | Right to *buy* at the strike; gains when the price rises |
| Put option | $P$ | Right to *sell* at the strike; gains when the price falls |
| Strike | $K$ | The fixed price written in the contract |
| Expiry / maturity | $T$ | The date the contract ends; *tenor* = time remaining (7 days, 1 month, 6 months...) |
| Spot | $S_t$ | Index level at time $t$ |
| Premium | $C$, $P$ | What the option costs today |
| European / American | | Exercise only at expiry (NIFTY) / any time before expiry (SPY) |
| Cash-settled | | Settled in cash instead of shares (NIFTY options) |

**Payoffs at expiry.** With $S_T$ the index level at expiry and $x^+ = \max(x, 0)$:

$$\text{call payoff} = (S_T - K)^+, \qquad \text{put payoff} = (K - S_T)^+ .$$

![Call and put payoffs](study_guide_images/g01_payoffs.png)
*Figure 3. Payoff at expiry. A call pays when the index ends above the strike, a put when it ends below.*

**Moneyness** says how far the strike is from the current price. *At-the-money (ATM)*: strike near the price. *Out-of-the-money
(OTM)*: the option would be worthless if exercised now (a call with $K$ above the price, a put with $K$ below). *In-the-money (ITM)*:
the opposite. We measure it with:

$$\kappa = \frac{K}{F_T} \;\;(\text{forward moneyness}), \qquad k = \log\frac{K}{F_T} \;\;(\text{log-moneyness}).$$

Negative $k$ means low strikes (the put side), positive $k$ high strikes (the call side). Our NIFTY grid uses the time-scaled
version $x = \log(K/F)/\sqrt{\tau}$ on nine nodes from $-0.40$ to $0.18$, which keeps the short-dated weekly slice inside its quoted
range.

**Forward price and discount factor.** The *forward* $F_T$ is the fair price agreed today for delivery at $T$; it accounts for
interest and dividends. The *discount factor* $D_T$ is today's value of 1 paid at $T$ (slightly below 1). For a constant interest rate
$r$ and dividend yield $q$:

$$D_T = e^{-rT}, \qquad F_T = S_0\,e^{(r-q)T}.$$

**Put-call parity.** Holding a call and selling a put at the same strike gives exactly the payoff $S_T - K$, so their prices must
satisfy

$$C - P = D_T\,(F_T - K).$$

We use this to *estimate the forward* from market prices: $F_T = K + (C - P)/D_T$, taking a volume-weighted median over
near-the-money strikes because closing prices are not synchronous.

**Bhavcopy.** NSE's official end-of-day file listing every traded contract with prices and volume. Our NIFTY dataset is built from
every bhavcopy between 1 January 2019 and 25 September 2026.

**Option strategies you will meet later.**

| Strategy | Construction | Why it matters here |
|---|---|---|
| Call spread | Buy a call at $K_1$, sell a call at $K_2 > K_1$ | Gives the call-spread arbitrage rule |
| Butterfly | Buy calls at $K-h$ and $K+h$, sell two at $K$ | Payoff never negative, so its price cannot be negative: the butterfly rule |
| Calendar spread | Buy a long-maturity option, sell a short-maturity one at the same strike | Gives the calendar rule |
| Straddle | Call + put at the same strike | Bets on the size of the move; one of our risk books |
| Risk reversal | Long a put, short a call (or the reverse) | Bets on skew; one of our risk books |

---

## 3. Volatility, Black-Scholes and the implied volatility surface

**Volatility $\sigma$** measures how much a price moves: the annualised standard deviation of log-returns. 20% volatility means the
index typically moves about $\pm 20\%$ in a year. *Realised (historical) volatility* is measured from past prices; RV5 and RV22 in
our risk model are 5-day and 22-day realised volatility. *Implied volatility* is the volatility the market is pricing in.

**The Black-Scholes formula** prices a European call when the index follows a geometric Brownian motion with constant volatility:

$$C = S_0\,N(d_1) - K e^{-rT} N(d_2), \qquad d_1 = \frac{\ln(S_0/K) + (r + \tfrac12\sigma^2)T}{\sigma\sqrt T}, \qquad d_2 = d_1 - \sigma\sqrt T,$$

where $N(\cdot)$ is the standard normal cumulative distribution function. Every input except $\sigma$ is observable.

**Black-76** is the same formula written with the forward, which is what we use:

$$C = D_T\big[F_T\,N(d_1) - K\,N(d_2)\big], \qquad d_{1,2} = \frac{-\log\kappa \pm \tfrac12\sigma^2 T}{\sigma\sqrt T}.$$

Dividing by $D_T F_T$ gives the **forward-normalised call price**, the quantity all our arbitrage tests use:

$$c(\kappa, T) = \frac{C(K,T)}{D_T F_T} = N(d_1) - \kappa\,N(d_2).$$

**Implied volatility (IV), precisely.** Given a market price $C^{\text{mkt}}$, the implied volatility is the $\sigma$ that solves
$C_{\text{Black}}(\sigma) = C^{\text{mkt}}$. The Black price increases strictly with $\sigma$ (its derivative, *vega*, is positive),
so the answer is unique. We find it by **bisection**: start with an interval that contains the answer, evaluate the midpoint, keep
the half that still brackets the price, and repeat (100 halvings in `black.py`). This step is called *inversion*.

**Volatility points.** IV in percentage points. "An error of 0.38 vol points" means 20.00% versus 20.38%. All our errors are in vol
points.

**Smile, skew and wings.** If Black-Scholes were exactly right, IV would be the same at every strike. It is not. For equity indices
IV is higher at low strikes, because crash protection is in demand; this tilt is the **skew**, the curved shape is the **smile**, and
the far ends are the **wings** (put wing on the left, call wing on the right).

**Slice and term structure.** A *slice* is all IVs for one expiry. The *term structure* is IV against maturity at a fixed moneyness
(usually ATM). It normally rises with maturity and inverts in crises, when short-term fear exceeds long-term fear.

![Smiles and term structure of a real NIFTY day](study_guide_images/g02_smile_term.png)
*Figure 4. Two views of one real surface. Left: smiles (low strikes have higher IV). Right: the ATM term structure.*

**Implied volatility surface (IVS).** IV as a function of both log-moneyness and maturity, $\sigma(k, T)$. Our grids:
- **NIFTY**: 6 maturities (7, 14, 30, 60, 91, 182 days) × 9 moneyness nodes = **54 numbers per day**.
- **SPY**: 16 maturities (7 to 365 days) × 32 strikes ($K/S$ from 0.8 to 1.2) = **512 numbers per day**.

**Total implied variance** is the most natural coordinate for the calendar rule:

$$w(k, T) = \sigma^2(k, T)\,T .$$

**VIX and India VIX** are "fear indices" computed from index option prices; roughly the market's 30-day implied volatility. India
VIX tracks NIFTY, CBOE VIX tracks the S&P 500. NIFTY's 1-month ATM IV has a correlation of 0.986 with India VIX.

![NIFTY data overview](study_guide_images/fig_data_overview.png)
*Figure 5. (a) NIFTY 1-month ATM IV follows India VIX almost exactly; the dashed line is the train/test split. (b) Smiles on a calm
day. (c) The COVID crash: IV above 50% and an inverted term structure.*

---

## 4. Arbitrage: the four rules a surface must obey

**Arbitrage** is a set of trades that costs nothing (or pays you today) and can never lose money, with a chance of profit: free money.
In a liquid market it disappears almost instantly, so a model that implies it is wrong.

**Static arbitrage** uses only options and the underlying bought *today and held to expiry*, with no trading in between. These are
the rules a single day's surface must satisfy. (*Dynamic* arbitrage, which needs trading over time, is a separate question and not what
we guarantee.)

**Definition.** A forward-normalised call-price surface $c(\kappa, T)$ is *free of static arbitrage* if, for every $\kappa$ and $T$:

$$
\begin{aligned}
&\text{(i) bounds:} && (1-\kappa)^+ \le c(\kappa,T) \le 1,\\
&\text{(ii) call spread:} && -1 \le \partial_\kappa c(\kappa,T) \le 0,\\
&\text{(iii) butterfly:} && \kappa \mapsto c(\kappa,T) \text{ is convex},\\
&\text{(iv) calendar:} && T \mapsto c(\kappa,T) \text{ is non-decreasing, equivalently } T \mapsto w(k,T) \text{ is non-decreasing.}
\end{aligned}
$$

**Intuition for each rule.**

| Rule | Plain meaning | The arbitrage if it fails |
|---|---|---|
| (i) Bounds | A call is worth at least what exercising now would give, and at most the forward itself | Buy the underpriced call (or sell the overpriced one) and hedge with the forward for a sure profit |
| (ii) Call spread | A higher strike never costs more than a lower one, and not by more than the strike gap | The call spread would have a negative cost and a non-negative payoff |
| (iii) Butterfly | Call prices curve upward in strike | A butterfly spread, whose payoff is never negative, would have a negative price |
| (iv) Calendar | More time never costs less | Buy the long-dated option, sell the short-dated one, and lock in a profit |

**Why the butterfly rule means "no negative probabilities".** The *risk-neutral density* $q_T(K)$ is the probability density of
$S_T$ implied by option prices. The **Breeden-Litzenberger** identity says

$$q_T(K) = \frac{1}{D_T}\,\frac{\partial^2 C(K,T)}{\partial K^2}.$$

A butterfly with spacing $h$ costs about $h^2\,\partial^2 C/\partial K^2$, so a negative butterfly price means a negative density:
a probability below zero, which is impossible.

![Butterfly spread payoff and convexity](study_guide_images/g03_butterfly.png)
*Figure 6. Left: a butterfly spread never pays less than zero, so its price can never be negative. Right: this forces call prices to
curve upward in strike; a bump means a negative butterfly price.*

**Why the calendar rule is about total variance.** At fixed log-moneyness, a longer maturity must carry at least as much total
uncertainty: $w(k, T_2) \ge w(k, T_1)$ for $T_2 > T_1$. A useful check: two slices may have *falling IV* across maturity without any
arbitrage, as long as total variance $\sigma^2 T$ still rises. This is why "IV must increase with maturity" is a shape condition, not
an arbitrage condition.

![Calendar arbitrage illustration](study_guide_images/s05_calendar.png)
*Figure 7. Calendar rule in total variance. Top: valid, the 3-month curve stays above the 1-month curve. Bottom: the curves cross;
the orange area is a riskless profit.*

**Martingale.** A process whose expected future value, given today, equals today's value: a fair game. Under the pricing measure
the forward-normalised price $S_t/F_t$ is a martingale. **Kellerer's theorem** says a family of maturity slices is free of calendar
arbitrage exactly when the slices can be the marginal distributions of *one* martingale. This is the key to the base paper's flaw
(Section 9).

**The property our model rests on.** All four rules are *linear inequalities* in the prices $c$. If two price surfaces each satisfy
them, then for any weights $\omega_1, \omega_2 \ge 0$ with $\omega_1 + \omega_2 = 1$ the average $\omega_1 c_1 + \omega_2 c_2$ also
satisfies them (each inequality is preserved by positive averaging, and so is convexity). Our decoder is built on exactly this fact.

**Testing on a smooth curve: the Durrleman condition.** For a smooth slice $w(k)$, butterfly-freeness is equivalent to

$$g(k) = \Big(1 - \frac{k\,w'(k)}{2w(k)}\Big)^2 - \frac{w'(k)^2}{4}\Big(\frac{1}{w(k)} + \frac14\Big) + \frac{w''(k)}{2} \;\ge\; 0 .$$

Many generative papers check it with finite differences on a grid. We show that this finite-difference version wrongly flags 30% of
provably valid surfaces, which is why we test in price space instead (Section 12).

**How common are violations in real data?**
- 85.1% of raw NIFTY expiry slices break at least one rule (closing prices across strikes are not synchronous).
- After SVI smoothing, 6.6% of complete NIFTY grid surfaces still fail (rising to 14% in 2025).
- Only 16.6% of SPY surfaces pass every check.

The training data itself is not clean, so any generator that simply imitates it will copy the violations.

![Share of raw data breaking a rule](study_guide_images/s06_input.png)
*Figure 8. Most raw market data already breaks at least one rule; our samples break none by construction.*

![Violations by year](study_guide_images/fig_input_checks.png)
*Figure 9. Share of complete gridded NIFTY surfaces failing the butterfly, calendar and combined tests, by year.*

---

## 5. Why we generate surfaces, and how risk is measured

**Scenario.** A surface that did not happen but plausibly could. Scenarios are used for *stress testing* ("what if volatility jumps as
in March 2020?"), *risk measurement* of option portfolios, and *pricing research*.

**Profit and loss (P&L) of an option book.** A book is a set of positions $n_j$ in options $j$. If $V_j$ is an option's value today and
$\tilde V_j$ its value under a scenario for tomorrow (new index level and new surface), the scenario P&L is

$$\Delta\Pi = \sum_j n_j\,\big(\tilde V_j - V_j\big).$$

Generating many scenarios gives a distribution of $\Delta\Pi$, from which the risk numbers below are read.

**Value-at-Risk (VaR).** With loss $L = -\Delta\Pi$, the VaR at confidence $\alpha$ is the loss exceeded only with probability
$1-\alpha$:

$$\Pr\big(L > \mathrm{VaR}_\alpha\big) = 1 - \alpha .$$

"1-day 99% VaR = ₹10 lakh" means losses should exceed ₹10 lakh on only about 1 day in 100.

**Expected Shortfall (ES)** is the average loss on those bad days:

$$\mathrm{ES}_\alpha = \mathbb{E}\big[L \mid L > \mathrm{VaR}_\alpha\big].$$

**Backtesting and exceptions.** An *exception* is a day when the realised loss exceeded the forecast VaR. With $n$ days and VaR
level $\alpha$, a correct model gives about $n(1-\alpha)$ exceptions: $554 \times 0.01 \approx 5.5$ at 99%.

**Kupiec proportion-of-failures test.** With $x$ exceptions in $n$ days and expected rate $p = 1-\alpha$, the likelihood-ratio
statistic is

$$\mathrm{LR}_{\text{POF}} = -2\ln\frac{(1-p)^{\,n-x}\,p^{\,x}}{\big(1-\tfrac{x}{n}\big)^{n-x}\big(\tfrac{x}{n}\big)^{x}} \;\sim\; \chi^2_1 .$$

The model is rejected at the 5% level if $\mathrm{LR}_{\text{POF}} > 3.84$. For $n = 554$ and $p = 0.01$ this accepts 2 to 10
exceptions. Too many exceptions means VaR is too small (risky); too few means it is too large (wasteful).

**Filtered Historical Simulation (FHS).** A standard industry VaR method: past returns are rescaled by today's estimated volatility
and replayed. It is our risk benchmark.

**Why generative models.** History is short and contains few crises. A model that learns the *distribution* of surfaces can produce
thousands of new ones. If those surfaces contain arbitrage, any price or risk number computed from them is meaningless and pricing
engines may reject them. That is the gap this project fills.

![Real vs generated smiles](study_guide_images/s04_fan.png)
*Figure 10. 1-month smiles of 120 real NIFTY days (cream) and 120 new scenarios from our model (orange): the generated cloud covers
the real one.*

---

## 6. Machine learning foundations

**Neural network (MLP).** A function built from layers. One layer computes $h' = \phi(Wh + b)$: multiply by a weight matrix $W$, add
a bias $b$, apply a non-linear activation $\phi$. We use **SiLU**, $\phi(x) = x\cdot\mathrm{sigmoid}(x)$. "Widths 256, 128, 64" means
three hidden layers of those sizes.

**Training.** The network's weights $\theta$ are adjusted to reduce a **loss** $\mathcal L(\theta)$ by gradient descent,
$\theta \leftarrow \theta - \eta\,\nabla_\theta \mathcal L$, with learning rate $\eta$. **Adam/AdamW** are adaptive versions. An
*epoch* is one pass over the data; a *batch* is the subset used for one update. A **chronological train/test split** (past for training,
future for testing) is how we check the model generalises rather than memorises.

**Generative model.** A model of the probability distribution $p(\text{data})$ that can *sample new examples*.

**Latent code.** A compressed representation $z$ of an example. In our model one surface (54 or 512 numbers) becomes $z \in \mathbb
R^6$. Similar surfaces get nearby codes.

**Autoencoder.** An *encoder* $E$ maps an input $y$ to a code $z = E(y)$; a *decoder* $D$ rebuilds $\hat y = D(z)$; training minimises
$\|\hat y - y\|^2$.

**Variational autoencoder (VAE).** The encoder outputs a Gaussian over codes, $q_\phi(z \mid y) = \mathcal N(\mu, \mathrm{diag}\,
\sigma^2)$, instead of one point. A code is drawn with the **reparameterisation trick**,

$$z = \mu + \sigma \odot \varepsilon, \qquad \varepsilon \sim \mathcal N(0, I),$$

which keeps sampling differentiable. The loss has two parts:

$$\mathcal L_{\text{VAE}} = \underbrace{\mathbb E_{q_\phi(z\mid y)}\,\|D(z) - y\|^2}_{\text{reconstruction}} \;+\; \beta\,\underbrace{\mathrm{KL}\big(q_\phi(z\mid y)\,\|\,\mathcal N(0,I)\big)}_{\text{keeps codes near a standard normal}},$$

with the closed form $\mathrm{KL} = -\tfrac12\sum_j\big(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\big)$. A **β-VAE** uses $\beta \ne 1$:
small $\beta$ favours accurate reconstruction, large $\beta$ a smoother latent space. The encoder's mean $\mu$ for a surface is its
*posterior mean code*.

**Conditional VAE (CVAE).** Encoder and decoder also receive side information $c$ (for the base paper, the VIX close), so the model
can generate surfaces *given* a market state.

**GAN.** A generator trained against a discriminator that tries to tell real from generated data (VolGAN is one).
**Diffusion model (DDPM).** Learns to remove noise step by step; sampling starts from pure noise.

**Flow matching.** Learns a time-dependent **velocity field** $v_\xi(x, t)$ that carries noise at $t=0$ to data at $t=1$. Training
uses straight paths between a noise point $x_0 \sim \mathcal N(0, I)$ and a data point $x_1$:

$$x_t = (1-t)\,x_0 + t\,x_1, \qquad \frac{dx_t}{dt} = x_1 - x_0, \qquad \mathcal L_{\text{FM}} = \mathbb E_{t, x_0, x_1}\,\big\|v_\xi(x_t, t) - (x_1 - x_0)\big\|^2 .$$

The network learns to predict, at any point on any path, which way the path is going. To **sample**, draw $x_0 \sim \mathcal N(0, I)$
and solve the ordinary differential equation $dx/dt = v_\xi(x, t)$ from $t=0$ to $1$. We use **Heun's method** with step $h$:

$$\tilde x = x + h\,v_\xi(x, t), \qquad x \leftarrow x + \tfrac{h}{2}\big(v_\xi(x, t) + v_\xi(\tilde x, t+h)\big).$$

**Latent flow matching** applies flow matching to the latent codes instead of raw surfaces: a 6-D problem instead of 54-D or 512-D.
**Conditioning** adds an input $c$ (for example $\log\mathrm{VIX}$) to the velocity network, $v_\xi(x, t \mid c)$.

![Flow matching concept](study_guide_images/g05_flow_matching.png)
*Figure 11. Flow matching: each noise point (navy) is carried along a learned velocity field to a data point (orange).*

**Other components.**
- **Softmax** turns numbers $a_1, \dots, a_M$ into weights $\omega_m = e^{a_m}/\sum_j e^{a_j}$, positive and summing to 1. Our
  mixture weights come from a softmax.
- **GRU** (gated recurrent unit): a small network that reads a sequence (here 21 days of history) and summarises it in a vector.
- **EMA of weights**: averaging network weights over training for more stable sampling.
- **LoRA**: cheap fine-tuning of a large network through small add-on matrices (used by the ASD baseline).
- **Hyperparameters**: settings fixed before training (latent size 6, $\beta = 0.01$, learning rate, number of steps).

---

## 7. Parametric surface models: SVI, SSVI, eSSVI

These are closed-form formulas for a smile or a whole surface, widely used by banks.

**Raw SVI** (Stochastic Volatility Inspired) describes one slice's total variance with five parameters:

$$w(k) = a + b\Big(\rho\,(k - m) + \sqrt{(k-m)^2 + s^2}\Big).$$

$a$ sets the level, $b$ the slope of the wings, $\rho$ the tilt (skew), $m$ the horizontal shift and $s$ the curvature at the bottom.
SVI fits single smiles well but a free choice of parameters can still produce arbitrage. We use raw SVI to *smooth* each raw NIFTY
expiry (median fit error 0.44 vol points), weighting each quote by $\log(1 + \text{contracts traded})$.

**SSVI** (Surface SVI) extends SVI to the whole surface with few parameters and known no-arbitrage conditions.

**eSSVI** (extended SSVI) lets the correlation depend on maturity. Slice $i$ has total variance

$$w_i(k) = \tfrac12\Big(\theta_i + \rho_i\psi_i k + \sqrt{(\psi_i k + \theta_i\rho_i)^2 + \theta_i^2(1-\rho_i^2)}\Big),$$

with three parameters per maturity:
- $\theta_i$: at-the-money total variance (the overall level; $w_i(0) = \theta_i$),
- $\rho_i \in (-1, 1)$: the correlation, which controls the skew,
- $\psi_i = \theta_i\varphi_i$: the curvature and wing steepness.

**Mingone's global parameterisation (2022)** rewrites eSSVI so that *every* choice of free parameters satisfies all the no-arbitrage
conditions. For maturities $i = 2, \dots, N$:

$$p_i = \max\Big\{\frac{1+\rho_{i-1}}{1+\rho_i},\, \frac{1-\rho_{i-1}}{1-\rho_i}\Big\}, \qquad \theta_i = \theta_{i-1}\,p_i + a_i,$$

which forces total variance to grow enough between maturities (the calendar rule). The slopes $\psi_i$ are then placed inside an
admissible interval with a fraction $c_i \in (0, 1)$, through the backward recursion

$$
\begin{aligned}
f_i &= \min\Big\{\tfrac{4}{1+|\rho_i|},\; \sqrt{\tfrac{4\theta_i}{1+|\rho_i|}}\Big\}, \qquad b_N = f_N,\quad b_i = \min\big(f_i,\, b_{i+1}/p_{i+1}\big),\\
A_i &= \psi_{i-1}p_i,\qquad C_i = \min\big(\psi_{i-1}\theta_i/\theta_{i-1},\, b_i\big),\qquad \psi_i = A_i + c_i\,(C_i - A_i),
\end{aligned}
$$

where $f_i$ is the butterfly bound on the slope. The free parameters are $\rho_i \in (-1,1)$, $\theta_1, a_i > 0$ and $c_i \in (0,1)$.
We reach them from an unconstrained vector $u \in \mathbb R^{3N}$ with

$$\rho = 0.999\tanh(u), \qquad \theta_1, a_i = \exp(u), \qquad c_i = \mathrm{sigmoid}(u).$$

**Result.** *Any* real vector $u$ gives a valid eSSVI surface. We checked 60,000 random vectors: all pass the price-space battery,
while the finite-difference Durrleman test flags 30% of them. This is implemented in `niftyvol/essvi.py`.

**Limitation of one eSSVI.** Three parameters per maturity cannot move the wings and the curvature independently of the level. On
SPY one eSSVI fits real surfaces only to 1.22 vol points. Section 10 fixes this with a mixture.

---

## 8. Stochastic models used by the base paper

A **stochastic model** describes how the index moves randomly over time. Its parameters determine the price of every option, so a
parameter vector gives a whole surface. If the model's normalised price is a martingale, the surface is automatically free of static
arbitrage.

**Log-price.** Write $X_t = \log(S_t/F_t)$. The model is specified through the **characteristic function** of $X_T$,

$$\phi_T(v) = \mathbb E\big[e^{ivX_T}\big],$$

the Fourier transform of its distribution. For the models below it has a closed form, which makes fast pricing possible.

**Lévy and additive processes.** A *Lévy process* has independent, identically distributed increments; its characteristic function
is $\phi_T(v) = e^{T\psi(v)}$ with *characteristic exponent* $\psi$. An *additive process* lets the increment law change with time; the
base paper uses exponents that are piecewise constant between maturities.

**Martingale condition (compensation).** $e^{X_t}$ is a martingale when $\mathbb E[e^{X_t}] = 1$, which for a Lévy exponent means

$$\psi(-i) = 0 .$$

We *compensate* every family (adjust its drift so this holds), which makes it properly arbitrage-free.

**The models.**

| Model | What it is | Exponent idea |
|---|---|---|
| Brownian motion (Black-Scholes) | Continuous random movement | $\psi(v) = -\tfrac12\sigma^2(v^2 + iv)$ |
| Merton jump diffusion | Diffusion plus normally distributed jumps at rate $\lambda$ | adds $\lambda\big(e^{ivm_J - \frac12 s_J^2 v^2} - 1\big)$ plus compensation |
| Kou double-exponential (DE-JD) | Jumps with exponential tails, separate up and down | heavier, asymmetric jump tails |
| Gaussian-mixture JD (GM-JD) | Jump sizes from a mix of two normals | two jump types (small and crash) |
| CGMY / KoBoL | Pure-jump process with many small and few large jumps; parameters $C, G, M, Y$ | flexible tails; we restrict $Y < 1$ |
| CTMC regime switching (NJZB) | A Markov chain $\alpha_t$ switches between 3 regimes, each with its own drift and volatility | Section 9 |

**Markov chain (CTMC).** A process that jumps between a few states (regimes such as calm, stressed and crisis) at random times; the
chance of the next switch depends only on the current state. The **generator matrix** $Q$ holds the switching intensities. With regimes,
the characteristic function at tenor $T_i$ becomes a product of matrix exponentials:

$$\phi_{T_i}(v) = \pi^{\top}\prod_{s \le i}\exp\big(\Delta_s\,(Q_s + \mathrm{diag}\,\psi_s(v))\big)\mathbf 1,$$

where $\pi$ is the initial regime distribution, $\Delta_s$ the length of maturity segment $s$, and $\psi_s(v)$ the vector of the
regimes' exponents.

**Pricing with the COS method.** Option prices are integrals against the density of $X_T$. The COS method approximates that density on
an interval $[a, b]$ by a cosine series whose coefficients come directly from the characteristic function,

$$f(x) \approx \sum_{n=0}^{N-1}{}^{'}\; \mathrm{Re}\Big[\phi_T\Big(\frac{n\pi}{b-a}\Big)e^{-i\frac{n\pi a}{b-a}}\Big]\,\frac{2}{b-a}\cos\Big(n\pi\frac{x-a}{b-a}\Big),$$

($\sum'$ halves the first term), and integrates the payoff against each cosine in closed form. We wrote a batched, differentiable COS
engine on GPU and validated it: Black-Scholes to $2.3\times 10^{-16}$, the base paper's own pricer to $5.5\times 10^{-11}$, the
martingale identity to $1.6\times 10^{-14}$, and a 400,000-path simulation for MRS-J.

**Calibration** finds the parameters that make model prices match market prices on a given day:

$$\hat u_t = \arg\min_u \;\frac{1}{|\Omega_t|}\sum_{(i,j)\in\Omega_t}\big(\sigma^{\text{model}}_{ij}(u) - \sigma^{\text{mkt}}_{ij,t}\big)^2,$$

over the observed grid nodes $\Omega_t$. Doing it for every day gives a time series of parameter vectors, the input of the base paper's
generator.

---

## 9. The base paper: Ning et al. (2023)

**Citation.** B. X. Ning, S. Jaimungal, X. Zhang and M. Bergeron, "Arbitrage-free implied volatility surface generation with
variational autoencoders," *SIAM Journal on Financial Mathematics*, 14(4):1004-1027, 2023.

**Their idea.** A generator trained directly on IV grids has no reason to produce arbitrage-free surfaces. Instead, generate the
*parameters of a stochastic model* whose prices are arbitrage-free by construction.

**Their method in three steps.**
1. **Projection (calibration):** calibrate a stochastic model to each historical day, giving one parameter vector $\theta_t$ per day.
2. **Learning:** train a β-VAE on the vectors $\{\theta_t\}$ (or a conditional VAE given the VIX close).
3. **Generation:** sample latent codes from the posterior of randomly chosen training days, decode to parameters $\theta$, price
   the options with the model, invert to implied volatility.

**Their four model families**: the 3-regime CTMC regime-switching model (we call it **NJZB**, after the authors' initials), Kou
DE-JD, GM-JD and CGMY/KoBoL. **Their benchmarks**: an IV-VAE (a VAE directly on implied volatilities, no constraint), PCA + KDE
(principal components of the CTMC parameters with a kernel density estimate), and the empirical training set.

**Their settings.** VAE hidden layers 64-128-256-512, AdamW, learning rate $10^{-3}$, batches of 200 days, 2,000 epochs, on the grid
$\beta \in \{0.01, 0.1, 1, 10\} \times$ latent size $\{3, 5, 10, 15\}$.

**Their data and metric.** Foreign-exchange options (AUD-USD, EUR-USD, CAD-USD, September 2012 to December 2019, five strikes × eight
maturities), split into training and test halves, scored with the 1-Wasserstein distance between generated and held-out surfaces.

**Their findings.** CTMC fits best; CTMC-VAE generally beats the Lévy VAEs; the VIX-conditioned CTMC-CVAE is best overall; the
unconditional generators are only about as close to the test period as the training set itself.

**The gaps that started our project.**

1. **Calendar arbitrage in NJZB.** NJZB normalises each maturity separately, $S_T = F_T\,e^{X_T}/\mathbb E[e^{X_T}]$. Each slice is
   then a valid distribution with the right mean, but the slices need not be the marginals of *one* martingale (Kellerer), so calendar
   arbitrage is possible. **Counterexample:** two equally likely regimes, no switching, no diffusion, drifts $(+a, -a)$ on $(0, T_1]$
   and $(-a, +a)$ on $(T_1, 2T_1]$. The two regimes' log-prices go up then back down, so $S_{2T_1} = F$ for certain, while $S_{T_1}$
   takes two values. At the money, $C(F, T_1) > 0 = C(F, 2T_1)$: a longer option is cheaper, which is calendar arbitrage. An
   adversarial search found such cases from 66% of 64 random starts, confirmed with the authors' own pricer, and two calibrated NIFTY
   days show it.
2. **Limited expressiveness.** One stochastic model has few shape parameters per maturity. Equity-index surfaces with steep skews fit
   much worse than five-strike FX quotes (SPY: 0.72 to 2.62 vol points).
3. **A modest density model.** A β-VAE with posterior sampling is weaker than modern flow models.
4. **Slow calibration.** Maturity-by-maturity calibration with quadrature pricing.
5. **Narrow evaluation.** One distance, no arbitrage check of the market data, no comparison with grid generators published after 2021.

![Two schools of generators](study_guide_images/s07_position.png)
*Figure 12. The trade-off before this project: grid generators are realistic but not guaranteed valid; the base paper is guaranteed
valid but rigid. Exact LFM aims for both.*

---

## 10. Our model: Exact Latent Flow Matching, architecture and working

### 10.1 The design in one sentence

Keep the base paper's guarantee (validity by construction) but make the surface family far more expressive and the density model far
stronger, by putting an exact pricing map *inside* a modern latent generative model.

### 10.2 End-to-end data flow with dimensions

| Stage | Object | NIFTY size | SPY size |
|---|---|---|---|
| Market surface | $\sigma^{\text{mkt}}$ (grid of IVs) | 6 × 9 = 54 | 16 × 32 = 512 |
| Encoder output | mean and log-variance of $q_\phi(z \mid y)$ | 2 × 6 | 2 × 6 |
| Latent code | $z$ | 6 | 6 |
| Decoder network output | parameter vector $u = \bar u + s \odot D_\vartheta(z)$ | $3MN + M - 1 = 56$ | $146$ |
| Exact decoder output | surface $\Sigma(u)$ | 54 | 512 |

With $M = 3$ components and $N$ maturities, $u$ holds three eSSVI parameters per maturity per component plus $M-1 = 2$ mixture
logits: $3 \cdot 3 \cdot 6 + 2 = 56$ for NIFTY and $3 \cdot 3 \cdot 16 + 2 = 146$ for SPY.

### 10.3 Piece 1: the exact mixture decoder Σ (the rule-keeper)

**Construction.**
1. Split $u$ into three component vectors $u^{(1)}, u^{(2)}, u^{(3)}$ and two logits $a_2, a_3$.
2. Each $u^{(m)}$ goes through Mingone's global eSSVI (Section 7), so each component surface is arbitrage-free for any $u^{(m)}$.
3. Price each component with Black's formula: $c_m(\kappa, T) = N(d_1) - \kappa N(d_2)$ with $\sigma_m(k, T)$.
4. Weights from a softmax with the first logit fixed to 0: $\omega = \mathrm{softmax}(0, a_2, a_3)$.
5. Mix in price space and invert back to implied volatility:

$$c(\kappa, T) = \sum_{m=1}^{M}\omega_m\,c_m(\kappa, T), \qquad \Sigma(u) = \text{IV}\big(c\big).$$

**Proposition (mixing preserves validity).** If $c_1, \dots, c_M$ are free of static arbitrage on a common forward-moneyness domain and
set of maturities, and $\omega$ is a probability vector that does *not* depend on $\kappa$ or $T$, then $c = \sum_m \omega_m c_m$ is
free of static arbitrage.

*Proof.* Rules (i) to (iv) are linear inequalities that each $c_m$ satisfies, and positive weighted averages with weights summing to 1
preserve linear inequalities (and convexity). Probabilistically, $c$ is the price under a mixture of $M$ martingale laws: first draw
which component world you are in, then follow its martingale. $\square$

**Why the weights must be shared across maturities.** If $\omega$ changed with $T$, the short slice could put weight on a high-variance
component and the long slice on a low-variance one, so total variance could fall with maturity: calendar arbitrage. Shared weights rule
this out.

**Why mix in price space, not IV space.** The rules are linear in prices, not in implied volatilities. Averaging IVs does not preserve
convexity in price.

**Identifiability.** The same mixture can be written with components in any order ("label switching"). We order components by
first-maturity variance: component $m \ge 2$ has $\theta^{(m)}_1 = \theta^{(m-1)}_1 + \mathrm{softplus}(u)$, a positive increment. This
removes the ambiguity without affecting validity.

**Numerical note.** Validity holds at the represented maturities and in exact arithmetic. In a stress test with latent codes at ten
times their training spread, 2 of 200 surfaces failed a calendar check because the IV inversion saturated; the decoded *prices* are
still valid, so this is a floating-point limit, not a failure of the construction. On 5,000 random three-component mixtures every
surface passes.

![The exact decoder](study_guide_images/decoder.png)
*Figure 13. The exact decoder. $u$ sets three eSSVI surfaces (orange outline, each arbitrage-free); their call prices are mixed with
softmax weights shared across all strikes and maturities, and the mixture is inverted back to implied volatility.*

![Mixture concept](study_guide_images/g04_mixture.png)
*Figure 14. Why mixing helps: three simple valid smiles (dashed) mix into a richer smile (orange) that none could produce alone, and
the result is still valid.*

**Why three components.** Panel fit to real surfaces, in vol points:

| Decoder | NIFTY | SPY |
|---|---:|---:|
| One eSSVI | 0.54 | 1.22 |
| Mixture of 2 | 0.45 | 0.54 |
| **Mixture of 3** | **0.45** | **0.38** |

### 10.4 Piece 2: panel calibration (fitting all of history at once)

Before training the VAE we fit the decoder to *every* historical day in one optimisation:

$$\min_{u_1, \dots, u_T}\; \sum_t \overline{\big(\Sigma(u_t) - \sigma^{\text{mkt}}_t\big)^2} \;+\; \gamma \sum_t \frac{\|u_t - u_{t-1}\|^2}{\mathrm{gap}_t},$$

where the bar averages over the observed nodes of day $t$ and $\mathrm{gap}_t$ is the number of calendar days since the previous
surface. The second term keeps consecutive days' parameters close, so the parameter path is smooth. All days are optimised together on a
GPU with Adam (3,000 steps, $\gamma = 3 \times 10^{-5}$): 4 minutes for NIFTY, 15 for SPY. A 3-component mixture is initialised from the
1-component solution with small perturbations of the extra components. The result gives the mean $\bar u$ and spread $s$ of the
parameters, used to scale the VAE's output.

*Caveat:* because of the smoothness term, a fitted $u_t$ can depend on later days, so test-period calibration errors are descriptive.
The risk study re-calibrates each date independently to stay strictly time-ordered.

### 10.5 Piece 3: the exact VAE (learning the shape)

| Part | Architecture |
|---|---|
| Encoder $E_\phi$ | 54 (or 512) → 256 → 128 → 64 → 12, SiLU; outputs mean and log-variance of a 6-D Gaussian |
| Decoder network $D_\vartheta$ | 6 → 256 → 256 → 256 → 56 (or 146), SiLU; last layer initialised to zero |
| Parameter map | $u = \bar u + s \odot D_\vartheta(z)$ |
| Exact decoder | $\Sigma(u)$, the mixture above |

Because the last layer starts at zero, training begins at the *average calibrated surface*. The loss is computed on the final surface,
after the exact decoder:

$$\mathcal L = \mathbb E_{q_\phi(z\mid y)}\sum_{(i,j)\in\Omega}\Big(\frac{\Sigma_{ij}(z) - \sigma^{\text{mkt}}_{ij}}{s_{ij}}\Big)^2 + \beta\,\mathrm{KL}\big(q_\phi(z\mid y)\,\|\,\mathcal N(0, I)\big),$$

with $\Omega$ the observed nodes and $s_{ij}$ the standard deviation of node $(i, j)$, so every node counts equally. Settings: $\beta =
0.01$ after a 200-epoch warm-up, latent size 6, 1,200 epochs of Adam with cosine learning-rate decay, batch size 64. On NIFTY a small
term (weight 0.01) keeps decoded parameters close to that day's calibrated mixture; on SPY it is not used. Because the reconstruction
passes through $\Sigma$, the VAE can only ever output valid surfaces, even before it is well trained.

### 10.6 Piece 4: latent flow matching (learning the distribution of codes)

1. Encode every training surface and keep its posterior mean code $\mu$; standardise the codes.
2. Train a velocity network $v_\xi(x, t)$ with the flow-matching loss of Section 6 on these 6-D codes.
3. **Velocity network:** input projection to width 512, six residual blocks (LayerNorm → linear → SiLU, with a time embedding added),
   output layer back to 6. Time enters through a 32-dimensional sinusoidal embedding. Trained for 40,000 steps, learning rate
   $3\times10^{-4}$, with an exponential moving average of the weights.
4. **Sampling:** draw $x_0 \sim \mathcal N(0, I)$, integrate 128 Heun steps to get a code, map it through $D_\vartheta$ and $\Sigma$.

**Exact LFM + VIX.** Freeze the VAE and train a second flow conditioned on $c = \log\mathrm{VIX}$ (width 256, depth 4, 20,000 steps).
Sampling with a given VIX produces surfaces for that fear level. Both VIX indices are computed from the same index options, so VIX nearly
reveals the surface level; the base paper's CVAE receives exactly the same information, so the comparison is fair.

### 10.7 The key property

**Validity is a property of the decoder, not of training.** Every code, from any network, at any stage of training, decodes to a surface
free of static arbitrage at the represented maturities. No penalty, no rejection, no repair step.

![Six generated surfaces](study_guide_images/s08_samples.png)
*Figure 15. Six new NIFTY surfaces sampled from Exact LFM at different volatility levels; every one is arbitrage-free.*

### 10.8 MRS-J: our fix for the base paper's structural model

To compare with the structural approach on equal terms, we also built **MRS-J**, a Markov-modulated (regime-switching) Merton jump
diffusion. Regime $j$ in segment $s$ has exponent

$$\psi_{s,j}(v) = -\tfrac12\sigma_{s,j}^2\,(v^2 + iv) + \lambda_j\kappa_s\Big(e^{ivm_J - \frac12 s_J^2 v^2} - 1 - iv\,\bar\kappa\Big), \qquad \bar\kappa = e^{m_J + s_J^2/2} - 1 .$$

Every exponent satisfies $\psi_{s,j}(-i) = 0$, so conditional on the regime path $e^{X_t}$ has unit expectation, and by the tower property
it is a true martingale. Jensen's inequality then gives the calendar rule. **Every MRS-J parameter vector gives an arbitrage-free surface,
including calendar**, with 34 parameters against NJZB's 54. Its parameters are generated by flow matching ("MRS-J + CFM"), and its
calibrated stress-regime probability rises exactly when India VIX spikes, so the regimes have a real meaning.

![NJZB vs MRS-J](study_guide_images/fig_calibration.png)
*Figure 16. NIFTY. (a) Calibration error by tenor: the base paper's NJZB vs our MRS-J. (b) MRS-J's stress-regime probability rises when
India VIX spikes (COVID 2020).*

### 10.9 The risk model (one day ahead)

For Value-at-Risk we generate *tomorrow's* index return and surface given today's state:
- **State at the close of day $t$:** the code $z_t$ and features $f_t = (r_t, \mathrm{RV5}_t, \mathrm{RV22}_t, \mathrm{VIX}_t)$ (return,
  5- and 22-day realised volatility, VIX): 6 + 4 = 10 numbers.
- **Target:** the next-day return and code change $(r_{t+1}, \Delta z_{t+1})$: 1 + 6 = 7 numbers, generated by a conditional flow.
- **Scenario surface:** decode $z_t + \Delta z_{t+1}$ through the exact decoder.
- **History variant:** a two-layer GRU of width 64 reads the last 21 days, $h_t = \mathrm{GRU}\big([(z_s, f_s)]_{s=t-20}^{t}\big)$, and
  the flow is conditioned on $(z_t, f_t, h_t)$: 10 + 64 = 74 numbers.
- **Protocol:** each date is calibrated independently; everything is fitted strictly before the validation boundary (9 June 2023); the
  condition noise is chosen on validation data; then 1,000 scenarios per day with 32 Heun steps reprice the four books.

![Risk forecasting pipeline](study_guide_images/fig_riskflow.png)
*Figure 17. Risk forecasting: today's state conditions the flow, 1,000 scenarios of return and code change are decoded to tomorrow's
surfaces, and the option books are repriced to get VaR and ES.*

### 10.10 Engineering

Python package `niftyvol` with PyTorch models; double-precision exact decoders; a batched, differentiable COS pricer validated
against independent references; GPU panel calibration; a pytest suite; a Streamlit web console. One Exact LFM run (VAE, flow and 25,000
samples) takes 30 to 55 minutes on one NVIDIA T4 GPU; risk experiments ran on an RTX 3050. Section 14 maps every piece to its file.

---

## 11. Data: how the surfaces are built

**NIFTY 50 (our own dataset).**

1. **Collect:** every NSE futures-and-options bhavcopy from 1 January 2019 to 25 September 2026, with NIFTY 50 and India VIX closes.
2. **Filter:** keep contracts that traded at least once and expiries with at least three calendar days left.
3. **Forward:** $F_T$ = volume-weighted median of $K + (C - P)/D_T$ over near-the-money strikes (put-call parity). Regressing $C - P$ on
   $K$ is unreliable because closing prices are not synchronous.
4. **Implied volatility:** invert out-of-the-money prices to Black-76 IV by bisection.
5. **Smooth:** fit one raw-SVI slice per expiry, weighting quotes by $\log(1 + \text{contracts})$ (median error 0.44 vol points).
6. **Grid:** evaluate on 6 tenors (7, 14, 30, 60, 91, 182 days) × 9 nodes of $x = \log(K/F)/\sqrt\tau$ from $-0.40$ to $0.18$.
7. **Split by time:** training up to 30 June 2024, testing afterwards.

| Quantity | Value |
|---|---|
| Trading days / complete-grid days | 1,909 / 1,752 |
| Traded OTM quotes / expiry slices | 689,329 / 14,823 |
| Median quotes per slice | 41 |
| Correlation of 1M ATM IV with India VIX | 0.986 |
| Raw slices violating a discrete test | 85.1% |
| Gridded surfaces violating a test (butterfly / calendar / call spread) | 6.6% (4.0 / 4.9 / 3.8%) |

![NIFTY history and grid](study_guide_images/s12_data.png)
*Figure 18. Top: NIFTY 1-month ATM volatility 2019 to 2026, test period shaded. Bottom: one surface is 6 maturities × 9 strikes = 54
numbers.*

**SPY.** End-of-day SPY option chains from January 2020 to December 2023 (1,008 trading days), passed unchanged through the public
surface builder of the latent-FM paper: SVI per expiry, total variance interpolated across maturities, evaluated on 16 tenors (7 to 365
days, log-spaced) × 32 strikes ($K/S$ in $[0.8, 1.2]$). SPY options are American and pay dividends, so the European treatment is an
approximation. Only 16.6% of these surfaces pass every discrete check (butterfly 46.2%, call spread 28.4%, calendar 100%), mostly
because of the 7 to 15-day slices. **An exact generator therefore cannot, and should not, reproduce the real cube exactly.**

**Base-paper protocol splits.** NIFTY: 1,197 complete training surfaces before 1 July 2024 and 555 test surfaces after. SPY: 2020-2021 for
training (502 days) and 2022-2023 for testing (506 days).

---

## 12. How we evaluate: validity, fidelity and the base paper's protocol

### 12.1 Validity: the price-space battery

Every surface, real or generated, is converted to forward-normalised call prices $c_{ij}$ at the grid nodes and tested on the discrete
versions of the four rules, with tolerance $\epsilon = 10^{-7}$ for rounding:

$$
\begin{aligned}
&\text{bounds:} && (1-\kappa_j)^+ - \epsilon \le c_{ij} \le 1 + \epsilon,\\
&\text{call spread:} && -1-\epsilon \le \frac{c_{i,j+1} - c_{ij}}{\kappa_{j+1} - \kappa_j} \le \epsilon,\\
&\text{butterfly:} && \text{the slopes above (including the slope to the zero-strike call } c = 1\text{) are non-decreasing in } j,\\
&\text{calendar:} && w_{i+1}(k_{ij}) \ge w_i(k_{ij}) - \epsilon \text{ (next tenor's total variance, interpolated linearly in } k\text{)}.
\end{aligned}
$$

This is `niftyvol/arbitrage.check()`. **Why price space?** Two common alternatives mislead: the finite-difference Durrleman test flags
30% of provably valid eSSVI surfaces, and the "IV must increase with maturity" test used with the latent-FM paper is a shape condition
that rejects every real SPY surface and 99.7% of real NIFTY surfaces.

### 12.2 Fidelity: how close are generated surfaces to real ones?

Each method generates 5,000 surfaces per sampling seed (five seeds), all scored by the same code against the real surfaces. All
distances are in vol points; **lower is better**.

**Wasserstein-1 (W1), the "earth mover's distance".** For one-dimensional distributions with cumulative distribution functions $F$ and
$G$:

$$W_1(F, G) = \int_{-\infty}^{\infty}\big|F(x) - G(x)\big|\,dx .$$

It is the minimum average distance probability mass must be moved to turn one distribution into the other. The *marginal* W1 averages
this over grid nodes. For whole surfaces with equal-size samples $\{x_a\}$ and $\{y_b\}$, the *multivariate* W1 is an optimal assignment:

$$W_1 = \min_{\pi}\;\frac1n\sum_{a=1}^{n}\big\|x_a - y_{\pi(a)}\big\|,$$

over permutations $\pi$, solved exactly with the Hungarian algorithm. This is the base paper's metric; it grows with the number of grid
nodes.

**Sliced Wasserstein distance (SWD).** Project both sets of surfaces onto many random unit directions $\theta$ (300 here) and average the
one-dimensional distances:

$$\mathrm{SWD} = \frac{1}{L}\sum_{l=1}^{L} W_1\big(\theta_l^\top X,\; \theta_l^\top Y\big).$$

It captures relationships between nodes, which marginal W1 ignores, at low cost.

**Maximum mean discrepancy (MMD)** with an RBF kernel $k(x, y) = \exp(-\|x-y\|^2/2h^2)$ (bandwidth $h$ by the median heuristic):

$$\mathrm{MMD}^2 = \mathbb E\,k(x, x') + \mathbb E\,k(y, y') - 2\,\mathbb E\,k(x, y).$$

**Quantile errors (Q01, Q99):** mean absolute error between the pointwise 1% and 99% quantile surfaces (the tails).

**Shape factors.** For each surface, with ATM node $a$, put nodes $x < -0.1$ and call nodes $x > 0.1$:

$$
\begin{aligned}
\text{level} &= \text{mean over tenors of } \sigma_{\cdot, a}, \qquad \text{term} = \sigma_{\text{longest}, a} - \sigma_{\text{shortest}, a},\\
\text{skew} &= \overline{\sigma}_{\text{put}} - \overline{\sigma}_{\text{call}}, \qquad \text{curvature} = \tfrac12\big(\overline{\sigma}_{\text{put}} + \overline{\sigma}_{\text{call}}\big) - \text{level},
\end{aligned}
$$

and we report the W1 distance between real and generated distributions of each factor.

**Noise floor.** The score of a *perfect* generator that simply resamples 5,000 real surfaces (20 repetitions). Nothing can beat it
reliably, and methods within the noise floor of each other are tied. On NIFTY the Q99 noise floor is 3.94 ± 2.53 vol points because that
quantile rests on about a dozen crash days, so Q99 is not used to rank methods there.

**Persistence reference.** Three baselines generate tomorrow's surface *given today's real surface*. We add "tomorrow = today" as a
reference: a conditional method that sees real history must beat it to show real skill.

**Arbitrage-free reference.** Because the real SPY cube is mostly invalid, we also score against the panel fit of the same history by
the 3-component mixture (0.38 vol points from the market, 100% valid).

### 12.3 The base paper's protocol

![Base paper protocol](study_guide_images/fig_protocol.png)
*Figure 19. The comparison protocol: chronological split, calibration of every family, the generator grid and bootstrap intervals.*

1. Calibrate all four families (with compensated Lévy exponents) on the chronological training period.
2. Train every generator on the full grid $\beta \in \{0.01, 0.1, 1, 10\} \times z \in \{3, 5, 10, 15\}$, plus the CTMC-CVAE, IV-VAE,
   PCA + KDE and the empirical set: **96 networks per market**.
3. Score the multivariate W1 between generated and held-out test surfaces, averaged over five generated sets; add SWD, MMD and validity.
4. **Bootstrap confidence intervals:** resample the test and generated sets 200 times and take the 2.5% and 97.5% quantiles of
   $W_1(\text{ours}) - W_1(\text{model})$. An interval entirely below zero means ours is *significantly* closer.

Our models were configured *before* these runs and not tuned on the test set; each base model is reported at its *best* setting, which
favours the base paper.

---

## 13. Results, and why they behave the way they do

### 13.1 Fit accuracy: can the family represent real surfaces?

RMSE in vol points over all calibrated days:

| Family | Parameters per day (NIFTY / SPY) | NIFTY | SPY | Calendar-free? |
|---|---|---:|---:|---|
| CTMC regime switching (NJZB, base paper) | 54 / 144 | 0.79 | 2.62 | no |
| Kou jump diffusion | 30 / 80 | 0.66 | 0.90 | yes |
| Gaussian-mixture JD | 42 / 112 | 0.57 | 0.72 | yes |
| CGMY / KoBoL | 30 / 80 | 0.71 | 1.12 | yes |
| MRS-J (ours) | 34 / 74 | 0.81 | 1.53 | yes |
| single eSSVI | 18 / 48 | 0.54 | 1.22 | yes |
| **eSSVI × 3 mixture (ours)** | 56 / 146 | **0.45** | **0.38** | yes |

![Fit accuracy chart](study_guide_images/s14_fit.png)
*Figure 20. Fit error to real surfaces. Our mixture (orange) beats every family of the base paper on both markets.*

![Calibration by tenor](study_guide_images/fig_bp_calib_tenor.png)
*Figure 21. Calibration error by tenor for every family on NIFTY and SPY; the eSSVI mixture is lowest at every tenor.*

**Why it behaves this way.** A stochastic model ties the whole surface to a few dynamic parameters, so steep, changing equity skews are
hard to match; SPY's dense 32-strike grid exposes this most. The mixture has three independent level-skew-curvature triples per maturity
and needs no dynamics, so it bends to the data. NIFTY's coarse 9-node grid is easier for everyone, so the gap there is smaller.

### 13.2 The base paper's protocol: distance to unseen test surfaces

| Model (best setting) | NIFTY $W_1$ | SPY $W_1$ |
|---|---:|---:|
| Best base model with VIX (CTMC-CVAE) | 8.00 | 65.49 |
| Best base model without VIX | 21.99 (GM-JD-VAE) | 62.63 (GM-JD-VAE) |
| Training set (copy history) | 28.34 | 64.84 |
| Exact LFM (ours) | 29.35 ± 0.46 | 62.51 ± 3.11 |
| **Exact LFM + VIX (ours)** | **7.75 ± 0.04** | **37.67 ± 0.21** |

**Significance (95% bootstrap intervals of ours minus theirs):** with VIX, SPY $[-29.81, -22.95]$ against the CTMC-CVAE, entirely below
zero, so significantly better; NIFTY $[-0.57, +0.55]$, which contains zero, so a tie.

![Base paper protocol results](study_guide_images/s15_bp.png)
*Figure 22. Distance to unseen test surfaces on the base paper's protocol (lower is better).*

![Latent dimension sweep](study_guide_images/fig_bp_w1_latent.png)
*Figure 23. The base paper's models across their latent sizes against Exact LFM (flat lines: one fixed setting). The VIX-conditioned
models sit far below the rest.*

**Why it behaves this way.**
- **Unconditional models do not transfer.** The test periods (after July 2024 for NIFTY, 2022-2023 for SPY) are different volatility
  regimes from training. A model that learns the *training* distribution, however well, generates training-like surfaces, so it scores
  about the same as copying the training set. This holds for every unconditional model of both approaches; it is a property of the task.
- **Conditioning fixes it.** Given today's VIX, the model generates surfaces at the right level, so the distance collapses (29.35 → 7.75
  on NIFTY).
- **Why we win on SPY but tie on NIFTY.** With VIX, both models get the level right; what remains is shape. The CTMC family fits SPY at
  2.62 vol points, our decoder at 0.38, so on SPY the better decoder shows. On NIFTY the CTMC fit is closer (0.79) and the grid is coarse.
- **Why SPY numbers are much bigger than NIFTY's.** The multivariate W1 sums over nodes: 512 for SPY, 54 for NIFTY. It is not worse
  performance, and numbers must never be compared across markets.

### 13.3 Grid generators (SPY)

| Method | Type | $W_1$ | SWD | Valid |
|---|---|---:|---:|---:|
| **Exact LFM (ours)** | unconditional | 0.103 | **0.159** | **100%** |
| Latent FM | unconditional | 0.546 | 0.924 | 0% |
| DDPM | conditional (sees yesterday) | 0.082 | 0.167 | 0% |
| VolGAN | conditional | 0.303 | 0.382 | 0% |
| ASD | conditional | 0.331 | 0.486 | 0% |
| ASD + LoRA | conditional | 0.405 | 0.548 | 0% |
| VolGAN re-weighted | conditional | 0.624 | 0.592 | 0% |
| Noise floor | | 0.080 | 0.094 | 16.6% (real cube) |

On NIFTY, Exact LFM is within noise of the best grid model (SWD 0.178 vs 0.173) while being the only fully valid one.

![SPY grid generators](study_guide_images/s16_grid.png)
*Figure 24. SPY sliced Wasserstein distance and validity. Exact LFM has the lowest distance and is the only method with valid samples.*

![SPY shape factors](study_guide_images/fig_spy_shapes.png)
*Figure 25. Distributions of level, term structure, skew and curvature: real SPY vs Exact LFM, DDPM and latent FM. Ours follows all four;
latent FM collapses term structure and curvature.*

**Why it behaves this way.**
- **0% valid for every baseline.** They learn from a cube in which 83% of surfaces break a rule, and their penalties only discourage
  violations. Every sample keeps some butterfly violations. Fine-tuning for arbitrage (ASD + LoRA) halves its arbitrage reward but still
  leaves violations, and costs fidelity.
- **DDPM has a slightly lower W1.** It is conditioned on yesterday's *real* surface, so it is partly copying. That is why we add the
  persistence reference: "tomorrow = today" reaches SWD 0.199 against the real cube, better than the DDPM's 0.235 in that evaluation.
  Against the arbitrage-free reference, Exact LFM has the smallest distances of all methods (SWD 0.252 vs 0.298 persistence, 0.305 DDPM).
- **Latent FM collapses shapes.** Its decoder is an unconstrained grid network trained with penalties; it averages term structure and
  curvature into narrow modes. Our decoder can only produce shapes from the eSSVI family, which already have realistic structure.

### 13.4 Ablations: what matters

| Configuration | SPY recon. | SPY SWD | NIFTY SWD |
|---|---:|---:|---:|
| $M=1$, $z=6$ | 1.31 | 0.948 | 0.261 |
| $M=2$, $z=6$ | 0.56 | 0.355 | 0.188 |
| $M=3$, $z=4$ | 0.35 | 0.144 | 0.166 |
| **$M=3$, $z=6$ (chosen in advance)** | 0.30 | 0.153 | 0.174 |
| $M=3$, $z=8$ | 0.27 | 0.127 | 0.171 |

**Reading.** The number of mixture components matters most: one component cannot represent SPY; two fix NIFTY; three fix SPY. Latent sizes
4, 6 and 8 differ by less than the spread between independent trainings (about 0.024 on SPY), so they are equivalent. On NIFTY, training the
VAE only on complete days mattered more than any architectural choice (with incomplete days included, $W_1$ of the 2-component
model was 0.27 instead of 0.15).

### 13.5 Risk study: NIFTY, 554 test days, four option books

Books: a short one-month straddle; a one-week risk reversal; a long 3-month / short 1-month calendar straddle spread; short tail puts at
every tenor.

| Model | 99% VaR exceptions (expected ≈ 5.5; Kupiec accepts 2 to 10) | 97.5% |
|---|---|---|
| **Exact LFM, memoryless** | 7, 10, 4, 11 → passes 3 of 4 books (tail puts rejected) | passes all 4 |
| Exact LFM, 21-day history | 187 to 271 → fails every book | fails every book |
| FHS (benchmark) | passes all 4 | |

![VaR exceptions](study_guide_images/s17_risk.png)
*Figure 26. 99% VaR exceptions of the memoryless model on four books against the Kupiec acceptance band (2 to 10).*

![VaR forecasts vs realised P&L](study_guide_images/fig_risk.png)
*Figure 27. 99% VaR forecasts against realised P&L on NIFTY test days for the straddle and calendar books.*

**Why it behaves this way.**
- **Memoryless works.** Conditioning on today's state alone gives scenarios wide enough to cover realised moves on three books.
- **Tail puts fail narrowly (11 exceptions).** Short tail puts lose most in sudden crashes, the rarest and hardest event to forecast.
- **The calendar book is conservative (4 exceptions).** The model over-disperses this book: its scenarios spread the value of the
  3-month/1-month spread more widely than reality, so VaR is a little too large.
- **The 21-day history model fails badly.** With a long history the conditional flow becomes over-confident: its scenario distribution is
  far too narrow, so realised losses exceed VaR on hundreds of days.
- **Exactness is not decisive for risk.** FHS also passes every book, and 99.9989% of our memoryless scenarios pass the battery after IV
  inversion. Exact scenarios are usable and competitive, but validity alone does not improve risk forecasts.

### 13.6 Contributions

1. **Exact LFM**: a generator that is realistic and arbitrage-free by construction.
2. **A full comparison with the base paper**: every model re-implemented (96 networks per market), on its own protocol, on two markets,
   with a VIX-conditioned version for a like-for-like comparison.
3. **A calendar-arbitrage counterexample** for the base paper's regime model, and MRS-J, a martingale alternative.
4. **A common benchmark**: the first generative-surface study on Indian NIFTY options, arbitrage measured in the input, and four published
   grid generators tested under one price-space battery.
5. **Two papers**: a survey submitted to *Computational Economics* (Springer Nature) and a research article in the Springer Nature
   journal format.

### 13.7 Limitations and future work

**Limitations.**
- The no-arbitrage guarantee covers the maturities on the model grid; maturities in between are interpolated.
- Fit has a floor of about 0.38 to 0.45 vol points, because every surface must belong to the mixture family.
- Evaluated on two equity-index markets; SPY on one 2020 to 2023 period.
- The risk model treats each day independently; the history-conditioned version did not work.

**Future work.**
- Arbitrage-free interpolation between maturities, extending the guarantee to every maturity.
- Regime-aware dynamic models for day-to-day forecasting and risk.
- More markets and asset classes: single stocks, currencies, commodities.
- Quantum computing: quantum generative models, and quantum amplitude estimation to price options and compute risk on generated
  scenarios faster.

---

## 14. The codebase and how to run it

This section maps every idea above to the file that implements it. The repository README and `REPORT.md` give the full
reproduction commands; this is the orientation you need first.

### 14.1 Folder map

| Folder / file | What is in it |
|---|---|
| `niftyvol/` | The core Python package: all models, pricing, calibration, metrics and risk code |
| `arbfreeivs/` | Public package name and command-line entry points (`cli.py`) |
| `scripts/` | One script per job: download data, build surfaces, calibrate, train, evaluate, make tables and figures |
| `baselines/` | Wrappers that run the four published grid generators (latent FM, VolGAN, DDPM, ASD) on our SPY cube |
| `data/raw`, `data/processed`, `data/external` | NSE bhavcopies, the built NIFTY grids (`surfaces_NIFTY.npz`), the SPY cube |
| `results/` | Every saved output: calibrations, generated samples, metrics JSON, risk forecasts, base-paper tables |
| `models/` | Exported trained checkpoints (`.pt`) with a hash manifest |
| `notebooks/` | 01 data pipeline, 02 EDA, 03 pricer and calibration, 04 generative models, 05 risk backtest, 06 paper tables, 07 Exact LFM end to end |
| `tests/` | Automated tests (pytest/unittest) and numerical validation scripts |
| `app.py` | The Streamlit web console (dashboard) |
| `report/index.html` | A self-contained HTML report with a live arbitrage validator; open it directly in a browser |
| `paper/` | LaTeX sources: survey, research article (`springer_nature/`), blackbook |

### 14.2 The core modules in `niftyvol/`, mapped to the concepts

| Module | Implements | Section of this guide |
|---|---|---|
| `surface.py` | Builds a day's surface from raw quotes: cleaning, forward from put-call parity, SVI fit per expiry, evaluation on the grid | 11 |
| `black.py` | Black-76 call/put prices and implied-volatility inversion by bisection | 3 |
| `arbitrage.py` | `check()`: the price-space battery (bounds, call spread, butterfly, calendar), plus the Durrleman and IV-calendar tests for comparison | 4, 12.1 |
| `essvi.py` | The `ESSVI` class: Mingone's global eSSVI, maps any vector u to a valid surface | 7 |
| `mixture.py` | The `Mixture` class: M components, softmax weights shared across strikes and maturities, price-space mixing, ordering to avoid label switching | 10.3 |
| `exact_lfm.py` | `ExactVAE` (encoder, decoder network, loss through the exact decoder) and `ExactLFM` (flow over return and code change, optional GRU history) | 10.5, 10.9 |
| `generative.py` | Building blocks: `VAE`, `CFM` (conditional flow matching), velocity network, GRU history encoder, standardisers, the penalty used by grid baselines | 6 |
| `models.py` | Stochastic models for the base-paper comparison: `NJZB`, `MRSJ`, `DEJD`, `GMJD`, `CGMY`, their characteristic functions and the COS pricer | 8, 10.8 |
| `calibrate.py` | Multi-start initialisation and `panel_calibrate()`: fit all days at once on GPU | 10.4 |
| `basepaper.py`, `protocol.py` | The base paper's held-out protocol: splits, generator grid, multivariate W1, bootstrap intervals | 12.3 |
| `metrics.py` | `w1_global`, `sliced_w`, `mmd_rbf`, `quantile_errors`, `shape_factors`, `full_report` | 12.2 |
| `risk.py`, `risk_pipeline.py`, `causal.py` | The four option books, VaR/ES, the Kupiec test, and the time-ordered (causal) risk protocol | 5, 10.9, 13.5 |
| `checkpoints.py`, `training.py` | Saving/restoring trained models with their configuration | 14.3 |
| `dashboard.py`, `eda.py`, `publication.py` | Web console logic, exploratory analysis, tables and figures for the paper | 14.4 |

A good reading order for the code: `black.py` → `arbitrage.py` → `essvi.py` → `mixture.py` → `exact_lfm.py` →
`generative.py` (the `CFM` class) → `metrics.py`. The four rules of Section 4 appear almost line by line in
`arbitrage.check()`, and Proposition 2 (mixing keeps validity) is the 10-line `Mixture.surface_iv()`.

### 14.3 The pipeline, step by step

| Step | Script | Output |
|---|---|---|
| 1. Download NSE files | `scripts/download_nse.py` | raw bhavcopies |
| 2. Build the NIFTY surfaces | `scripts/build_surfaces.py` | `data/processed/surfaces_NIFTY.npz` |
| 3. Audit the input for arbitrage | `scripts/data_audit.py` | `audit_NIFTY.json`, features |
| 4. Panel-calibrate eSSVI × 1, 2, 3 | `scripts/calibrate_essvi.py --mix 3` | `results/calibration/calib_*_ESSVIx3_*.npz` |
| 5. Train Exact LFM (VAE + flow) | `scripts/run_exact_lfm.py` | checkpoint `.pt` + generated samples `gen_*.npz` |
| 6. Base-paper protocol | `scripts/run_basepaper_protocol.py`, `scripts/make_results_basepaper.py` | `results/basepaper/bp_tables.md` |
| 7. Grid baselines (SPY) | `baselines/run_*.py` | `results/spy/<baseline>/` |
| 8. Risk backtest | `scripts/run_risk_v2.py` and the causal pipeline | `results/risk_v2/`, `results/verified/` |
| 9. Tables and figures | `scripts/make_results*.py`, `scripts/make_report_figures.py` | paper tables and figures |

### 14.4 How to see it working

- **Web console:** `python -m streamlit run app.py`. Eight modules: Overview, Surface Generator (live sampling from the saved
  flow and exact decoder), Surface Explorer, Arbitrage Validator (run the battery on any surface), Benchmarks, Model
  Architecture, Risk Engine (VaR backtests and Kupiec verdicts) and System & Artifacts.
- **Notebook 07** (`notebooks/07_exact_latent_flow_matching.ipynb`): loads a trained model, decodes 100 latent samples, runs the
  arbitrage battery and scores the risk forecasts, all from real artifacts.
- **Stage report:** open `report/index.html` in a browser; it has a live JavaScript arbitrage validator.
- **Tests:** `python -m pytest tests -q`. According to the README, the full suite passed 64 tests on 2 November 2026.

### 14.5 Honest caveats recorded in the README (know these before a viva)

- The **21-day history** risk model was trained, but the claim that it passes all four books is **not supported**: the
  original runs had 14, 24, 6 and 23 exceptions. The guide and the paper use the memoryless model's results.
- A **fresh redraw** of the NIFTY model gave SWD 0.202 against the recorded 0.178; the quoted ±0.004 is the spread between
  three training averages, and single sampling seeds vary by about 0.05.
- The real SPY cube passes 16.6% of the battery at tolerance 10⁻⁷ but 94.5% at 10⁻⁴, while the baselines stay near 0% even at
  10⁻³. Tolerance matters when quoting compliance rates.
- The IV-calendar test attributed to the latent-FM paper is our strict reading of their training penalty; their paper does not
  state an evaluation test.
- The panel calibration uses a smoothness term across days, so test-period calibration errors are descriptive, and the risk
  study re-calibrates each day independently to stay causal.

---

## 15. Likely viva questions

**Q: What is an implied volatility surface, in one sentence?**
The volatility that makes Black-Scholes match each option's market price, plotted over strike and maturity; the market's map of
risk.

**Q: What is static arbitrage and why does it matter for generated surfaces?**
Riskless profit from options held to expiry. A surface with it implies negative probabilities or free money, so prices and risk
numbers computed from it are meaningless and pricing engines reject it.

**Q: How is your approach different from the base paper?**
Both guarantee validity structurally. The base paper generates parameters of one stochastic model (rigid; one of its models can
even have calendar arbitrage). We use a mixture of three eSSVI surfaces that is valid for any input and much more flexible,
learned through a surface-trained VAE and a flow-matching density model.

**Q: Why does mixing keep the surface arbitrage-free?**
All four rules are linear inequalities in call prices, and a positive weighted average (weights summing to 1) preserves them,
provided the weights do not depend on strike or maturity.

**Q: Why mix in price space and not in implied-volatility space?**
The rules are linear in prices, not in IV. Averaging IVs does not preserve them.

**Q: Why are your SPY numbers so much bigger than NIFTY's? Is SPY worse?**
No. The base-paper metric is a whole-surface distance that grows with the number of grid nodes (512 vs 54). In relative terms SPY
is where we gain most.

**Q: Why does the unconditional model not beat the base paper on NIFTY?**
The test period is a different volatility regime; no unconditional model of either approach transfers, and even the training set
scores about the same. With VIX conditioning we tie the best base model on NIFTY and beat it clearly on SPY.

**Q: What does "within the noise floor" mean?**
Even a perfect generator that resamples real data scores this much by chance; differences smaller than that are ties.

**Q: Why not just add a penalty for arbitrage, like other generators?**
A penalty only discourages violations; some samples stay invalid (0% valid for every grid generator we ran on SPY). Our
guarantee holds for every sample.

**Q: What is flow matching and why use it instead of the base paper's β-VAE sampling?**
It learns a velocity field that moves noise to data along straight paths; it is a stronger density model, needs no grid
search over β, and works well in a small 6-D latent space.

**Q: What is the calendar-arbitrage flaw you found?**
The base paper normalises each maturity separately. With regimes whose drifts reverse between maturities, the short-maturity
price can exceed the long-maturity price at the same strike. We proved it, found it in 66% of random searches, confirmed it with
the authors' pricer, and fixed it with MRS-J, a true martingale.

**Q: How do you know your pricer is correct?**
It is validated against independent references: Black-Scholes to 10⁻¹⁶, the base paper's pricer to 5.5 × 10⁻¹¹, the Lewis
integral for the Lévy families, and a 400,000-path simulation for MRS-J.

**Q: Walk me through one generated surface, end to end.**
Draw 6 numbers from a standard normal; integrate the learned flow for 128 Heun steps to get a latent code; the decoder network maps it to
56 numbers $u$; these set three eSSVI surfaces (each valid by Mingone's construction) and two mixture logits; the three surfaces are
priced with Black's formula, averaged with the softmax weights, and inverted back to implied volatility.

**Q: What is the size of the latent space and why 6?**
Six, fixed before the experiments; the ablation shows 4, 6 and 8 are equivalent within training noise.

**Q: What does the KL term do, and why is β so small?**
It keeps the codes close to a standard normal so the latent space is smooth; β = 0.01 favours accurate reconstruction, because the flow
(not the VAE prior) is what generates new codes.

**Q: Why flow matching on the latent codes instead of on the surfaces directly?**
The codes are 6-D instead of 54-D or 512-D, smoother, and every code is guaranteed to decode to a valid surface, so the density model
never has to learn the rules.

**Q: What is the Kupiec test, and what does 7 exceptions mean?**
A likelihood-ratio test of whether the number of VaR exceptions matches the confidence level. At 99% over 554 days about 5.5 are
expected and 2 to 10 are accepted, so 7 passes.

**Q: Is your comparison with the base paper fair?**
We re-implemented every model with their architecture and training settings, gave each model its best setting out of 16 chosen on the
test set (which favours them), configured ours in advance, used their split and metric, gave both conditional models the same VIX input,
and report bootstrap intervals.

**Q: What would you do with more time?**
Extend the guarantee between maturities with arbitrage-free interpolation, model day-to-day dynamics that stay calibrated across
regimes, test more markets, and explore quantum generative models and quantum amplitude estimation for faster pricing and risk.

**Q: What are the limitations?**
Guarantee at the modelled maturities, a fit floor from the family, two markets, and a memoryless risk model.

---

## 16. Glossary

| Term | Meaning |
|---|---|
| Additive process | Like a Lévy process, but the increment distribution can change with time |
| Arbitrage | A riskless profit with no net cost |
| ATM / ITM / OTM | At / in / out of the money: strike near / favourable / unfavourable versus the current price |
| Backtest | Checking a risk model against realised outcomes |
| Bhavcopy | NSE's official daily file of traded contracts |
| Black-Scholes / Black-76 | Option pricing formula (spot / forward version) |
| Bootstrap CI | Confidence interval from repeatedly resampling the data |
| Breeden-Litzenberger | Risk-neutral density = second strike-derivative of the call price |
| Butterfly arbitrage | Call prices not convex in strike; implies negative probability |
| Calendar arbitrage | A longer maturity costing less than a shorter one at the same moneyness |
| Calibration | Fitting model parameters to market prices |
| Call / Put | Right to buy / sell at the strike |
| Call-spread arbitrage | A higher strike costing more than a lower one |
| CGMY / KoBoL | Flexible pure-jump Lévy model |
| Characteristic function | Fourier transform of a distribution; enables fast pricing |
| Conditioning | Giving a generator side information (e.g. VIX) |
| COS method | Fourier-cosine option pricing method |
| CTMC | Continuous-time Markov chain (regime switching) |
| CVAE | Conditional variational autoencoder |
| DDPM / diffusion | Generator that learns to denoise step by step |
| Decoder (exact) Σ | Our closed-form map from a parameter vector to an arbitrage-free surface |
| DE-JD (Kou) | Double-exponential jump diffusion |
| Discount factor D | Present value of 1 paid at expiry |
| eSSVI | Extended Surface SVI; arbitrage-free parametric surface with θ, ρ, ψ per maturity |
| Exact LFM | Our model: exact decoder + VAE + latent flow matching |
| Exception (VaR) | A day when the real loss exceeded VaR |
| Expected Shortfall | Average loss beyond VaR |
| FHS | Filtered Historical Simulation, an industry VaR benchmark |
| Flow matching | Generative method learning a velocity field from noise to data |
| Forward price F | Fair price today for delivery at expiry |
| GAN | Generative adversarial network |
| GM-JD | Gaussian-mixture jump diffusion |
| GRU | Small recurrent network for sequences |
| Heun method | ODE solver used to sample from the flow |
| Implied volatility | Volatility that makes Black-Scholes match the market price |
| India VIX / VIX | Fear indices from index options (India / US) |
| Jump diffusion | Diffusion plus random jumps |
| KL divergence | Difference between two distributions |
| Kupiec test | Tests whether the VaR exception count is consistent with the confidence level |
| Latent code z | Compressed representation (6 numbers in our model) |
| Lévy process | Process with independent, identically distributed increments |
| Log-moneyness k | log(K/F) |
| LoRA | Lightweight fine-tuning method |
| Martingale | A fair-game process: expected future value = current value |
| Mingone parameterisation | eSSVI parameterisation valid for every parameter vector |
| MMD | Kernel distance between distributions |
| MRS-J | Our Markov-modulated Merton jump model; a true martingale |
| NIFTY 50 | Index of 50 large Indian companies |
| NJZB | Our name for the base paper's CTMC regime-switching model |
| Noise floor | Score of a perfect resampling generator |
| Panel calibration | Fitting all historical days at once |
| Persistence reference | "Tomorrow = today" baseline |
| Put-call parity | C − P = D(F − K) |
| Risk-neutral density | Distribution of the future price implied by option prices |
| RMSE | Root-mean-square error |
| Skew / smile | Tilt / curve of IV across strikes |
| Slice | All IVs for one maturity |
| Softmax | Turns numbers into positive weights summing to 1 |
| SPY | ETF tracking the S&P 500 |
| Static arbitrage | Arbitrage from options held to expiry |
| Straddle | Call + put at the same strike |
| SVI / SSVI | Parametric smile / surface formulas |
| SWD | Sliced Wasserstein distance |
| Tenor | Time to expiry |
| Term structure | IV across maturities |
| Total variance w | σ² × T |
| VAE / β-VAE | Variational autoencoder / with a weighted KL term |
| VaR | Value-at-Risk: loss not exceeded with given confidence |
| Vol points | Percentage points of implied volatility |
| W1 (Wasserstein-1) | Earth mover's distance between distributions |

---

*Sources: the research article (`paper/springer_nature/sn-article.tex`), the blackbook (`paper/blackbook/`), `README.md`,
`REPORT.md`, the `niftyvol` source code and the result tables in `results/basepaper/bp_tables.md`. Every number in this guide is
taken from those files.*
