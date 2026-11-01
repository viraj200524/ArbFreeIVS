# Classical and mathematical foundations of static no-arbitrage for option surfaces

How to read these notes. Every item carries an evidence tag:

- **[FT]** I read the statement in the full text (arXiv version or author copy; theorem numbers may differ in the journal version).
- **[REC]** I read only an abstract or a publisher/index record.
- **[SEC]** The claim is taken from another paper's description of the source, not from the source.
- **[BIB]** Only the bibliographic data was checked (Crossref unless stated).
- Anything from memory, or not checked at all, is in **Gaps** and marked NOT VERIFIED.

Text-extraction caveat: PDFs were converted with `pdftotext`, which dropped many mathematical symbols (Greek letters, inequalities, square roots). Formulas below were rebuilt from the surrounding text. Two were also checked numerically, as noted under Inferences. Where a lost symbol leaves real doubt, the item says so. Check any formula against the PDF before it goes into the paper.

## 1. Continuum conditions on call surfaces and implied volatility

### Takeaway
The sharpest citable continuum statement is Roper (2010, preprint), Theorems 2.1, 2.9 and 2.15. Call-surface conditions A1-A5 are necessary and sufficient for a non-negative Markov martingale representation. Implied-volatility conditions IV3-IV6 are sufficient, and they are necessary given smoothness and strict positivity. Literature statements differ on four points that the paper must word carefully: true versus local martingale, the value versus the limit at T=0, the strict versus non-strict Lee/Durrleman wing condition, and whether "butterfly" includes the wing limit.

### Cited Findings

**Definitions of static arbitrage (they are not all the same)**
- Roper Definition 1.2 **[FT]**: no static arbitrage means a non-negative martingale X exists on some stochastic basis with X_0 = s and C(K,tau) = E[(X_tau - K)^+ | F_0] for all K, tau >= 0. Setting: zero rates and dividends. Roper insists on true martingales, departing from Cox-Hobson, because implied volatility is ill-defined for strict local martingales — [Roper 2010](https://external.maths.usyd.edu.au/u/pubs/publist/preprints/2010/roper-9.pdf).
- Guo et al. **[FT]** note that Cox-Hobson allow strict local martingales, that Roper does not, and that they themselves restrict "static arbitrage" to true martingales. They also note (citing Pal-Protter) that call prices need not increase in maturity for strict local martingales — [Guo et al., arXiv:1210.7111](https://arxiv.org/abs/1210.7111).
- Gatheral-Jacquier **[FT]** describe the Cox-Hobson definition as "a non-negative martingale". This is looser wording than Guo et al.'s reading of the same source — [GJ, arXiv:1204.0646](https://arxiv.org/abs/1204.0646).
- Davis-Hobson **[FT, author draft of 1 July 2005]** take a trading definition. A model-independent arbitrage is a semi-static portfolio with strictly negative initial value and non-negative later cash flows. Semi-static means fixed option positions at time 0 and underlying rebalanced at finitely many dates. They add a third "weak arbitrage" case, in which exploiting the misspecification needs knowledge of the model's null sets — [Davis-Hobson draft](https://warwick.ac.uk/fac/sci/statistics/staff/academic-research/hobson/publications/range.pdf).

**Roper (2010): call-surface theorem [FT]**
- Status: University of Sydney School of Mathematics and Statistics preprint dated 26 March 2010, on the [departmental preprint list](https://maths.usyd.edu.au/u/pubs/publist/preprints/2010/roper-9.html). Guo et al. cite it as "Preprint, 2010" ([ref. 21](https://arxiv.org/abs/1210.7111)). Crossref returned no journal record, and I found no published version.
- Theorem 2.1(a): let s > 0 and let C on (0,inf) x [0,inf) satisfy these five conditions:
  - A1: C(.,tau) convex for each tau >= 0.
  - A2: C(K,.) non-decreasing for each K > 0.
  - A3: lim_{K->inf} C(K,tau) = 0 for each tau >= 0.
  - A4: (s-K)^+ <= C(K,tau) <= s.
  - A5: C(K,0) = (s-K)^+.

  Then the extension with C(0,tau) = s satisfies the same conditions on K >= 0, and a non-negative Markov martingale X exists with C(K,tau) = E[(X_tau-K)^+ | X_0 = s] for all K, tau >= 0.
- Theorem 2.1(b): all five conditions are necessary for C to be a conditional call expectation under a non-negative martingale.
- Remark 2.2: the constructed martingale need not be cadlag and the filtration need not be right-continuous.
- Proof route: the Breeden-Litzenberger-style density comes from the right derivative in K, the Balayage (convex) order comes from A2, and existence comes from Kellerer. The argument follows Follmer-Schied, Lemma 7.23 and Proposition A.4.

**Roper (2010): implied-volatility theorems [FT]**
- Notation: x = ln(K/s), Theta(x,tau) = sigma(s e^x, tau) sqrt(tau) (so Theta^2 is total variance), d_+(u,v) = -u/v + v/2, d_-(u,v) = -u/v - v/2.
- Theorem 2.9 (sufficiency). If Theta satisfies the following, the resulting C is free of static arbitrage and the same martingale conclusion holds:
  - IV1: Theta(.,tau) twice differentiable for every tau > 0.
  - IV2: Theta(x,tau) > 0 for x real, tau > 0.
  - IV3 (Durrleman's condition): 0 <= (1 - x Theta_x/Theta)^2 - (1/4) Theta^2 Theta_x^2 + Theta Theta_xx.
  - IV4: Theta(x,.) non-decreasing.
  - IV5 (large-moneyness behaviour): lim_{x->inf} d_+(x, Theta(x,tau)) = -inf for each tau > 0.
  - IV6 (value at maturity): Theta(x,0) = 0.
- Theorem 2.15 (necessity): under IV1 and IV2, violating any of IV3-IV6 means C is not a call surface free of static arbitrage. Roper's paper calls this "certain (very mild) conditions"; Guo et al. footnote that the "almost" necessary in Roper refers exactly to the smoothness and strict positivity hypotheses ([arXiv:1210.7111](https://arxiv.org/abs/1210.7111)).
- Proposition 2.11, with U := limsup_{x->inf} Theta/sqrt(2x):
  - U in [0,1) implies d_+ -> -inf.
  - U = 1 is undetermined. For example Theta = sqrt(2x) gives d_+ = 0, while another of Roper's examples does converge.
  - U > 1 or U = inf implies d_+ does not converge to -inf.
- Remark 2.10: Roper summarises Lee as requiring limsup <= 1 and Durrleman as requiring limsup < 1, in this normalisation. Theorem 2.15's proof says IV5 was chosen to differ from Durrleman's version in order to allow the U = 1 case.
- Corollary 2.14: the Gatheral/Hodges-type skew bounds follow from the theorem's conditions: -M(d_+) <= Theta_x <= M(-d_-), where M is the Mills ratio (x-derivative, tau > 0).
- Section 3 of the paper applies the IV3 function to published smile parameterisations and finds that some of them are not arbitrage-free.

**Guo, Jacquier, Martini, Neufcourt (2016) [FT, arXiv v4]**
- Theorem 2.2 restates Roper's Theorem 2.9 in total variance: (i) w(.,t) in C^2(R) for each t >= 0; (ii) w(k,t) > 0 on R x R_+; (iii) w(k,.) non-decreasing; (iv) Lw >= 0 with Lw := (1 - k w_k/(2w))^2 - (w_k^2/4)(1/w + 1/4) + w_kk/2; (v) w(k,0) = 0; (vi) lim_{k->inf} d_+(k, w(k,t)) = -inf for t > 0 — [arXiv:1210.7111](https://arxiv.org/abs/1210.7111).
- Definition 2.3 calls (iii) "free of calendar spread arbitrage" and (iv) alone "free of butterfly arbitrage", and calls these "weaker notions". The wing limit (vi) is kept separate.
- Lemma 2.4 (attributed to Rogers-Tehranchi): for any positive w, d_-(k) -> -inf as k -> +inf and d_+(k) -> +inf as k -> -inf.
- The law of S_t has no mass at zero iff lim_{K->0} dC/dK = -1, which Guo et al. say can be recast in implied-volatility terms; the relevant condition is small-moneyness behaviour (SMB): lim_{k->-inf} d_-(k, w(k)) = +inf. Proposition 2.5: with v in C^2, v > 0, Lv >= 0, SMB and LMB, both p_+ and p_- integrate to 1 and p_+(k) = e^k p_-(k).
- Local volatility relation: sigma_loc^2(k,t) = d_t w(k,t) / Lw(k,t), described as standard.
- Remark 3.2 (citing Rogers-Tehranchi): for a non-negative martingale, total ATM variance tends to infinity as t -> inf iff S_t -> 0 a.s. Hobson gives instances where the limit is finite (SABR with beta = 1).
- Theorem B.1 restates Lee in total-variance form: beta := limsup_{k->inf} w(k,t)/k lies in [0,2], for S_t non-negative with positive finite mean.

**Gatheral-Jacquier (2014) [FT, arXiv version of 21 March 2013]**
- Notation: F_t := E[S_t | F_0], k = ln(K/F_t), w(k,t) = sigma_BS^2(k,t) t — [arXiv:1204.0646](https://arxiv.org/abs/1204.0646).
- Definition 2.1: a surface is free of static arbitrage iff it is free of calendar spread and butterfly arbitrage.
- Lemma 2.1 (calendar): **if dividends are proportional to the stock price**, w is free of calendar spread arbitrage iff d_t w(k,t) >= 0 for all k and t > 0. Proof idea: X_t = S_t/F_t is a martingale, so C/K at constant forward moneyness is non-decreasing in t, and Black-Scholes is strictly increasing in w. GJ note the result also appears in their refs [11] (Fengler) and [13] (Gatheral 2004).
- Equation (2.1): g(k) := (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2. They assume w(.,t) is at least C^2 for all t >= 0.
- Lemma 2.2 (butterfly): a slice is free of butterfly arbitrage iff g(k) >= 0 for all k **and** lim_{k->+inf} d_+(k) = -inf, where d_±(k) = -k/sqrt(w) ± sqrt(w)/2. Density: p(k) = g(k)/sqrt(2 pi w(k)) exp(-d_-(k)^2/2). The d_+ limit is equated with C -> 0 as k -> inf, citing Rogers-Tehranchi.
- SVI raw form (3.1): w(k) = a + b(rho(k-m) + sqrt((k-m)^2 + sigma^2)), with b >= 0, |rho| < 1, sigma > 0, a + b sigma sqrt(1-rho^2) >= 0.
- SSVI (4.1): w(k,t) = (theta_t/2)(1 + rho phi(theta_t) k + sqrt((phi(theta_t) k + rho)^2 + 1 - rho^2)).
- Theorem 4.1 (calendar, iff): d_t theta_t >= 0 for all t, and 0 <= d_theta(theta phi(theta)) <= (1/rho^2)(1 + sqrt(1-rho^2)) phi(theta), with the upper bound infinite at rho = 0.
- Theorem 4.2 (butterfly, sufficient): theta phi(theta)(1+|rho|) < 4 and theta phi(theta)^2 (1+|rho|) <= 4 for all theta > 0. Lemma 4.2 gives near-necessity. Corollary 4.1 combines these into static no-arbitrage.
- Remark 4.3: w = ((1 ± rho)/2) theta_t phi(theta_t) |k| + O(1) in the wings, tying the first condition to Lee's slope bound of 2.
- Lemma 3.3 reduces the two-slice raw-SVI calendar check to a quartic polynomial's roots. Lemma 5.1 interpolates arbitrage-free between two ordered, butterfly-free slices using an explicit combination of normalised call prices (C_t/K_t = alpha_t C_1/K_1 + (1-alpha_t) C_2/K_2), with a monotone interpolation of ATM total variance.
- Equation (4.3): with theta_0 = 0 and psi_0 := lim_{theta->0} theta phi(theta), the SSVI limit at t = 0 is w(k,0) = (1/2) psi_0 (rho k + |k|). GJ describe psi_0 > 0 as a V-shaped time-zero smile characteristic of jump models and of empirical surfaces.

**Lee (2004) moment formula [FT, author copy dated 11 Aug 2003, "forthcoming"]** — [Lee](https://math.uchicago.edu/~rl/moment.pdf), [journal record](https://doi.org/10.1111/j.0960-1627.2004.00200.x)
- Hypotheses: S_T non-negative under the T-forward measure with 0 < F_0 = E[S_T] < inf. Nothing else about the distribution. x = log(K/F_0).
- Lemma 3.1: there is x* > 0 such that for all x > x*, I(x) < sqrt(2|x|/T). The right-wing bound is strict for large x, and always holds.
- Theorem 3.2: with p~ := sup{p : E S_T^{1+p} < inf} and R := limsup_{x->inf} I^2(x)/(|x|/T), we have R in [0,2], p~ = 1/(2R) + R/8 - 1/2, and equivalently R = 2 - 4(sqrt(p~^2 + p~) - p~), read as 0 when p~ = inf.
- Lemma 3.3 (left wing is different): for any beta > 2 there is x* with I(x) < sqrt(beta|x|/T) for x < x*. For beta = 2 the same holds **iff P(S_T = 0) < 1/2**.
- Theorem 3.4: with q~ := sup{q : E S_T^{-q} < inf} and L := limsup_{x->-inf} I^2(x)/(|x|/T), L is in [0,2] with the same formula in q~.
- Theorem 4.1 (symmetry) additionally assumes P(S_T = 0) = 0.
- Section 1: R = 2 iff there are no finite moments of order above 1, and R = 0 iff all positive moments are finite. It is stated with limsup, not lim.

**Rogers-Tehranchi (2010) [FT, author copy]** — [paper](http://www.statslab.cam.ac.uk/~mike/papers/parallel-shifts.pdf), [journal record](https://doi.org/10.1007/s00780-008-0081-9)
- Setting: zero rates (extendable to deterministic rates per their footnote), no dividends, S a non-negative martingale with S_0 = 1. V_t(k,tau) is total implied variance, k = log-moneyness.
- Theorem 5.3: for each tau > 0, lim_{k->inf} (sqrt(2k) - sqrt(V(k,tau))) = +inf, and there is k* > 0 with D_+V(k,tau) < 2 for all k >= k*. They call it a slightly stronger form of Lee's Lemma 3.1.
- Theorem 5.1: one-sided k-derivatives of V satisfy D_+V < 4 and D_-V > -4 on domains I could not read exactly (symbols lost). If S_t -> 0 in distribution, limsup over tau of the sup on [-M,M] of the absolute one-sided derivatives is <= 4, and this is sharp. So the smile flattens at long maturities.
- Theorem 4.2 (attributed to Balland 2002): if the surface does not move and S_t -> 1 in distribution as t -> 0, then S is an exponential Levy process.

**Davis-Hobson (2007) [FT, author draft of 1 July 2005]** — [draft](https://warwick.ac.uk/fac/sci/statistics/staff/academic-research/hobson/publications/range.pdf), [journal record](https://doi.org/10.1111/j.1467-9965.2007.00291.x)
- Setting: finite set of European calls, deterministic dividends, frictionless market, no interest-rate volatility. Normalised: k_ij = K_ij/F_j, r_ij = p_ij/(D_j F_j) with zero-strike point (0,1). The support function of a point set is the largest decreasing convex function lying below the points.
- Theorem 3.1 (single expiry): prices are consistent with no arbitrage iff R is strictly decreasing up to the first zero-price strike, R'(0+) >= -1 and R(k_i) = r_i. If r_n > 0 and R is not strictly decreasing there, it is weak arbitrage. Otherwise it is model-independent arbitrage. The realising model lives on a finite probability space.
- Theorem 4.2 (multiple expiries): the same trichotomy applies, where R^_j is the support function of **all normalised quotes at T_j and every later expiry**.
- Corollary 4.1: only when strikes share common forward-moneyness across expiries (K_ij = K_i1 F_j/F_1) does the intertemporal condition reduce to non-negative calendar spreads C_{i,j+1} - (D_{j+1}F_{j+1}/(D_j F_j)) C_ij. In general the authors state that the intertemporal conditions involve all options jointly.
- Corollary 4.2 gives an algebraic form of the geometric condition. The proof rests on the Sherman-Stein-Blackwell theorem rather than Kellerer.

**Carr-Madan (2005)** **[SEC + BIB]**
- Per Davis-Hobson: the note considers a countably infinite set of strikes with zero rates and dividends and obtains essentially Davis-Hobson's Corollary 4.1. Davis-Hobson cite it as "(2004)" — [draft](https://warwick.ac.uk/fac/sci/statistics/staff/academic-research/hobson/publications/range.pdf). Journal data: [FRL 2(3), 125-130](https://doi.org/10.1016/j.frl.2005.04.005).
- Cohen-Reisinger-Wang describe Carr-Madan's constraints as the "neat" case of options on a rectangular lattice ([arXiv:2105.11053](https://arxiv.org/abs/2105.11053)).

**Tehranchi (2016), Uniform bounds [FT, arXiv v2]** — [arXiv:1512.06812](https://arxiv.org/abs/1512.06812), [journal record](https://doi.org/10.1137/14095248X)
- C_BS(k,y) is the normalised Black-Scholes price with y = total standard deviation, and Y_BS is its inverse in y, on (1-e^k)^+ <= c < 1.
- Theorem 3.1: Y_BS(k,c) = inf_{d1} [d1 - Phi^{-1}(e^{-k}(Phi(d1) - c))] = inf_{d2} [Phi^{-1}(c + e^k Phi(d2)) - d2].
- Proposition 4.3: for k >= 0, -2 Phi^{-1}((1-c)/2) <= Y_BS <= -2 Phi^{-1}((1-c)/(1+e^k)). For k < 0, the lower bound has denominator 2e^k and the upper bound is the same. These hold uniformly in (k,c).
- Theorem 4.2: for fixed k, Y_BS(k,c) = sqrt(-8 log(1-c)) + O(log[-log(1-c)]/sqrt(-log(1-c))) as c -> 1.

**Breeden-Litzenberger (1978)** **[SEC + BIB]**: GJ state that the density is obtained as the second K-derivative of the undiscounted call, citing BL ([GJ](https://arxiv.org/abs/1204.0646)). CRW use BL's analysis for existence of the marginal via the increasing-slope condition, with slopes between -1 and 0 ([CRW](https://arxiv.org/abs/2008.09454)). Journal data: [J. Business 51(4), first page 621](https://doi.org/10.1086/296025); the end page 651 comes only from GJ's reference list.

**Fengler (2009)** **[REC]**: smooths the smile arbitrage-free using natural smoothing splines under shape constraints, motivated by the fact that non-arbitrage-free inputs produce negative transition probabilities in local volatility — [abstract](https://ideas.repec.org/a/taf/quantf/v9y2009i4p417-428.html). GJ credit it for the calendar lemma. ([journal record](https://doi.org/10.1080/14697680802595585))

**Fengler-Hin: the title in the brief does not match a record I can find.**
- Crossref and web search found no paper titled "A simple and general approach to fitting the implied volatility surface". Two real 2015 Fengler-Hin papers exist:
  - [Semi-nonparametric estimation of the call-option price surface under strike and time-to-expiry no-arbitrage constraints, J. Econometrics 184(2), 242-261](https://doi.org/10.1016/j.jeconom.2014.09.003) **[REC]**: a tensor-product B-spline with sufficient linear no-arbitrage conditions on the control net, estimated by quadratic programming, with consistency proved ([abstract](https://ideas.repec.org/a/eee/econom/v184y2015i2p242-261.html)).
  - [A simple and general approach to fitting the **discount curve** under no-arbitrage constraints, Finance Research Letters 15, 78-84](https://doi.org/10.1016/j.frl.2015.08.006) **[REC]**: this is about discount curves, not volatility surfaces ([abstract](https://ideas.repec.org/a/eee/finlet/v15y2015icp78-84.html)).

**Kahale (2004)** **[REC + SEC]**: builds an arbitrage-free, smooth implied-volatility surface from discrete quotes ([Risk abstract](https://www.risk.net/derivatives/equity-derivatives/1530296/arbitrage-free-interpolation-volatilities)). Pages: Risk 17:102-106, per the reference lists of [GJ](https://arxiv.org/abs/1204.0646) and [CRW](https://arxiv.org/abs/2008.09454). CRW note that it needs arbitrage-free input data.

**Durrleman: three distinct works sit behind this name [BIB/SEC].**
- "A note on initial volatility surface", unpublished manuscript, February 2003: this is what Roper cites for IV3/IV4 necessity and the sufficiency proof steps ([Roper](https://external.maths.usyd.edu.au/u/pubs/publist/preprints/2010/roper-9.pdf)).
- "From implied to spot volatilities", Ph.D. dissertation, Princeton, cited with year 2004 by [Rogers-Tehranchi](http://www.statslab.cam.ac.uk/~mike/papers/parallel-shifts.pdf).
- [Finance and Stochastics 14(2), 157-177](https://doi.org/10.1007/s00780-009-0112-1) (online 2009, issue 2010).

**Hobson (2011)** **[BIB]**: [Lecture Notes in Mathematics, pp. 267-318](https://doi.org/10.1007/978-3-642-14660-2_4). Do not confuse it with the Hobson (2010) coupling paper that Guo et al. cite for finite limiting variance (their ref. 16, [arXiv:1210.7111](https://arxiv.org/abs/1210.7111)).

### Inferences

**Where statements differ (for the paper's wording)**
1. **Value versus limit at T=0.**
   - Roper's A5/IV6 and Guo's (v) set the value at tau = 0. Neither imposes right-continuity at 0, and Roper's Remark 2.2 explicitly allows a non-cadlag martingale. Roper's own proof remark says he "simply specif[ies] the expiry value" whereas Durrleman takes it as a small-time limit.
   - Inference: IV6 as written does not force lim_{tau->0+} Theta(x,tau) = 0. A surface with a positive small-time limit can satisfy IV6 by defining the tau = 0 value separately.
   - GJ's (4.3) is exactly such a case: it reports w(k,0) = (1/2) psi_0 (rho k + |k|), nonzero when psi_0 > 0. Read as a limit it is incompatible with "w(k,0) = 0" taken as a limit, and I found no source discussing this tension directly.
   - Rogers-Tehranchi treat S_t -> 1 in distribution as an explicit extra hypothesis (Theorem 4.2), which supports treating the limit as a separate assumption.
   - Recommended wording: "w(k,0) = 0 as a boundary value; continuity at 0 is an additional modelling choice that excludes V-shaped short-maturity limits."
2. **Lee's wing condition.** R <= 2 is necessary (a limsup statement). R = 2 is allowed but does not decide the wing limit. In Roper's normalisation U^2 = R/2, so:
   - R < 2 implies LMB.
   - R = 2 is undetermined.
   - R > 2 is impossible.

   Durrleman's strict version (per Roper) is therefore sufficient, not necessary. Never state "w(k)/|k| <= 2 is sufficient"; the correct wing condition is d_+ -> -inf. Note also the left/right asymmetry: at beta = 2 the left-wing bound depends on P(S_T = 0) < 1/2, whereas the right-wing bound is unconditional.
3. **"Butterfly" terminology.** GJ's Definition 2.3 uses density non-negativity, but their Lemma 2.2 adds the d_+ limit. Guo's Definition 2.3 means Lw >= 0 only. Say explicitly which is meant. Neither requires SMB. Guo et al. note that Roper's framework allows the stock to reach zero with positive probability, and they link the no-atom-at-zero property to small-moneyness behaviour.
4. **Regularity.** Roper has twice differentiable for tau > 0 and Theta > 0 for tau > 0. Guo has C^2 for t >= 0, and prints w > 0 on R x R_+ alongside w(k,0) = 0, so (ii) must be read for t > 0.
5. **Calendar lemma hypothesis.** GJ require proportional dividends and fixed forward moneyness. Roper assumes zero rates and dividends. Davis-Hobson's Corollary 4.1 shows the discrete analogue on a common-moneyness grid only; off that grid the conditions are joint across all options.
6. **Equivalence of conditions.**
   - IV3 is the same as g(k) >= 0. Substituting w = Theta^2 gives g = (1 - k Theta'/Theta)^2 - Theta^2 Theta'^2/4 + Theta Theta''. I also checked this numerically at four points on a test smile, where both forms agreed to 8 decimals.
   - Rogers-Tehranchi's sqrt(2k) - sqrt(V) -> inf is equivalent to d_+ -> -inf. For V <= 2k, d_+ <= -(sqrt(2k) - sqrt(V)); if the difference stayed bounded along a sequence, then V -> inf with sqrt(V)/sqrt(2k) -> 1 and d_+ would stay bounded. This is my derivation, which is consistent with the equivalence GJ and Guo attribute to that paper.
7. The Lee identities p~(R) and R(p~) agree numerically at R = 2, 1, 0.5.

### Gaps
- **NOT VERIFIED (full text unavailable): Merton (1973)**. Only the bibliographic data was confirmed. From memory only: rational-pricing restrictions without a distributional model, such as lower bounds and convexity in strike. Do not attribute a theorem number without checking the original. Crossref gives only first page 141; end page 183 is from memory.
- **NOT VERIFIED: Carr-Madan (2005) exact statement**. The paper was paywalled and only Davis-Hobson's description was available. A commonly stated form (non-negative calendar spreads and butterflies on a countable grid implying an arbitrage-free model) is from secondary memory and needs checking.
- **NOT VERIFIED: Durrleman (2010) theorem content**. Abstract not retrievable (Springer redirect), so I could not confirm its assumptions. The paper's theme of relating implied to spot volatility rests on the title alone. The brief's "2005" date for Durrleman matched nothing I found; Rogers-Tehranchi date the thesis 2004.
- **NOT VERIFIED: Fengler (2009) exact conditions** (strike-grid spline constraints), and the exact calendar statement at forward moneyness. Abstract only, plus GJ's attribution.
- **NOT VERIFIED: Kahale's smoothness class and method details.** Later authors describe piecewise convex polynomials and a requirement of convex inputs, but I saw this only in search summaries. Treat "C^1" as unconfirmed.
- **Rogers-Tehranchi Theorem 5.1 domains** ("for all k ... 0"): the relation symbols were lost in extraction. Check the PDF before quoting.
- Published-version numbering of GJ, Guo, Lee, Davis-Hobson and Rogers-Tehranchi was not compared with what I read. GJ's Theorem 4.2 prints strict "< 4" while Remark 4.3's relation symbol was lost in extraction, so check strictness in the published version.
- Whether GJ's Lemma 2.1 survives discrete cash dividends is not addressed by what I read.
- Whether Roper's thesis (GJ ref. 25, UNSW per search listings) contains the same theorems was not checked.

## 2. Measures in convex order and martingale existence

### Takeaway
Strassen gives the discrete-time result: a martingale with given marginals exists iff the marginals have equal finite means and increase in convex order. Kellerer gives the continuous-index Markov version. Convex order is equivalent to ordered call functions with equal means, which is the bridge from price conditions to martingale existence. I confirmed the Strassen and Kellerer statements only through later papers' restatements, not in the originals.

### Cited Findings
- **Strassen (1965)** **[SEC + BIB]**: Beiglbock et al. state that a martingale measure with marginals mu_1,...,mu_n exists iff the marginals have the same finite first moments and increase in the convex order, citing Strassen — [arXiv:1106.5929](https://arxiv.org/abs/1106.5929). De March-Henry-Labordere use Strassen to build each two-step martingale measure from convex-ordered marginals and glue them into a Markov element of their feasible set — [arXiv:1902.04456](https://arxiv.org/abs/1902.04456). Record: [Ann. Math. Stat. 36(2), 423-439](https://doi.org/10.1214/aoms/1177700153).
- **Kellerer (1972)** **[SEC + BIB]**: Roper Theorem 1.5 quotes Kellerer's Theorem 3: for probability measures (mu_t) on R with finite expectation, indexed by a Borel set T in [0,inf), a Markov sub-martingale with those marginals exists if they are in Balayage order. Corollary 1.6: equal means give a Markov martingale — [Roper](https://external.maths.usyd.edu.au/u/pubs/publist/preprints/2010/roper-9.pdf). CRW use the same result — [arXiv:2008.09454](https://arxiv.org/abs/2008.09454). Record: [Math. Annalen 198(3), 99-122](https://doi.org/10.1007/BF01432281).
- **Convex order and calls**: Roper Lemma 1.4 (Follmer-Schied Corollary 2.63): mu precedes nu in Balayage order iff the integral of (x-K)^+ under mu is at most that under nu for all K in R. CRW state the same with explicit equal means — [Roper](https://external.maths.usyd.edu.au/u/pubs/publist/preprints/2010/roper-9.pdf), [CRW](https://arxiv.org/abs/2008.09454).
- **Beiglbock, Henry-Labordere, Penkner (2013)** **[FT, arXiv v2]**: Theorem 1: for Borel probability measures on R with non-empty set M(mu_1,...,mu_n) of martingale measures and a lower semi-continuous payoff bounded below by -K(1+|s_1|+...+|s_n|), there is no duality gap between the primal (inf of expected payoff over martingale measures) and the semi-static sub-hedging dual, and the primal is attained. Also: the dual value is unchanged with static parts restricted to finite combinations of calls — [arXiv:1106.5929](https://arxiv.org/abs/1106.5929). Published title uses a dash: [Finance Stoch. 17(3), 477-501](https://doi.org/10.1007/s00780-013-0205-8).
- **De March and Henry-Labordere** **[FT, arXiv v3 of 15 July 2023]**: the method builds surfaces from bid-ask quotes using a Sinkhorn-type algorithm with a proven convergence rate (Theorem 3.4), under a non-degeneracy condition (Definition 3.1; condition (ii) is described as a kind of no-arbitrage condition). Their desiderata are no calendar or butterfly arbitrage, a fit within bid-ask, an ability to fit pre-earnings Mexican-hat smiles, and speed. The multi-expiry version (Theorem 3.9) proceeds by recurrence — [arXiv:1902.04456](https://arxiv.org/abs/1902.04456). The arXiv API shows no journal reference. SSRN: [10.2139/ssrn.3326486](https://doi.org/10.2139/ssrn.3326486).
- **Henry-Labordere (2019)** **[REC]**: uses a martingale Schrodinger bridge to build stochastic volatility models calibrated exactly to vanillas, options on realized variance and VIX options, with a dynamic Sinkhorn-like numerical scheme — [arXiv:1904.04554](https://arxiv.org/abs/1904.04554), [SSRN record](https://doi.org/10.2139/ssrn.3353270).
- **Hirsch, Profeta, Roynette, Yor (2011)** **[BIB]**: book-level record found as [Peacocks and Associated Martingales, with Explicit Constructions, Bocconi & Springer Series](https://doi.org/10.1007/978-88-470-1908-9). The full title includes "with Explicit Constructions", which the brief omits.

### Inferences
- The chain of argument the paper can state is: A1, A3 and A4 give a marginal law for each T; A2 with equal means gives convex order; Kellerer (or Strassen for finite T) gives a Markov martingale. This is Roper's proof and CRW's Section 2.3 argument.
- The Markov conclusion means static no-arbitrage constrains marginals only. It does not determine a joint law or dynamics (see Section 5).

### Gaps
- **NOT VERIFIED in the originals**: Strassen's theorem numbering and Kellerer's German original, read only via restatements. Roper's restatement has the "Balayage" name and Theorem 3 number; check it if citing a theorem number.
- NOT VERIFIED: Hirsch et al.'s definition of "peacock" (from memory: an integrable process increasing in convex order, from the French acronym PCOC) and the series volume number.
- Henry-Labordere's journal publication status was not established. I found only SSRN, HAL and arXiv.

## 3. Dupire, discrete local volatility, and numerical structure

### Takeaway
Dupire's continuum identity, written in total variance, is sigma_loc^2 = d_t w / Lw. The Andreasen-Huge and Buehler-Ryskin line replaces it with one implicit step, where an M-matrix structure gives a non-negative, mass- and mean-preserving kernel. So discrete absence of arbitrage is a property of the construction. Several bibliographic items here are not fully confirmable, especially Andreasen-Huge pages.

### Cited Findings
- **Dupire (1994)** **[SEC]**: Risk 7:18-20, per reference lists of [CRW](https://arxiv.org/abs/2008.09454) and [neural-SDE](https://arxiv.org/abs/2105.11053). No DOI. The total-variance form is from [Guo et al.](https://arxiv.org/abs/1210.7111). Dumas et al. summarise the deterministic-volatility idea as Derman-Kani, Dupire and Rubinstein 1994 ([abstract](https://doi.org/10.1111/0022-1082.00083)).
- **Andreasen-Huge** **[SEC + REC]**:
  - Risk describes a non-standard fully implicit finite-difference variant reducing cost by orders of magnitude — [Risk page via search](https://www.risk.net/derivatives/2029822/volatility-interpolation).
  - Le Floc'h: they calibrate a discrete piecewise-constant local volatility on a single-step discretisation of forward Dupire, and the method can show oscillations — [arXiv:2004.08650](https://arxiv.org/abs/2004.08650).
  - **Citation evidence**: Buehler-Ryskin list "WP 2010, published Risk March 2011" with SSRN 1694972 ([short version](https://www.quantitative-research.de/dl/Discrete%20Local%20Volatility%20-%20Short.pdf)). GJ list "Risk, 86-89, March 2011" ([arXiv:1204.0646](https://arxiv.org/abs/1204.0646)). Another paper's reference list gives "Risk Magazine, 03 2010" per a search summary, which conflicts on year. [SSRN record](https://doi.org/10.2139/ssrn.1694972) is dated 2010.
- **Buehler-Ryskin** **[FT, Short Version 1.4, June 2017]** — [PDF](https://www.quantitative-research.de/dl/Discrete%20Local%20Volatility%20-%20Short.pdf):
  - The goal is a state- and time-discrete martingale calibrated globally to prices that may contain arbitrage, plus consistent small steps.
  - Theorem 2.1: a square matrix whose columns [rows] sum to 1 with non-positive off-diagonal elements has a non-negative inverse whose columns [rows] sum to 1. If M has the martingale property from k2 to k1, then the inverse has it from k1 to k2.
  - Theorem 3.1: for a single maturity, convexity-class calls with non-negative Gamma give a density.
  - Theorem 3.3: given bounds on backward local volatility, calls satisfying linear constraints (Gamma >= 0 and Theta bounded by (1/2)*Gamma*dt*k^2*sigma_bound^2) are arbitrage-free, with representation from the implicit operators.
  - SSRN records: [extended, 2015](https://doi.org/10.2139/ssrn.2642630), [short, 2016](https://doi.org/10.2139/ssrn.2783409).
- **Reghai, Boya, Vong (2012)** **[BIB + SEC]**: [SSRN 2008215](https://doi.org/10.2139/ssrn.2008215), "Local Volatility: Smooth Calibration and Fast Usage". A later paper describes it as iteratively updating the level of local volatility ([arXiv:1808.09685](https://arxiv.org/abs/1808.09685), via search summary).
- **Hagan, Kumar, Lesniewski, Woodward (2014)** **[BIB]**: [Wilmott 2014(69), 60-75](https://doi.org/10.1002/wilm.10290).
- **Le Floc'h and Kennedy** **[BIB]**: [J. Computational Finance, DOI 10.21314/JCF.2016.320](https://doi.org/10.21314/JCF.2016.320); Volume 20, Number 3, February 2017, per [Risk's issue page](https://www.risk.net/journal-of-computational-finance/volume-20-number-3-february-2017). [SSRN 2402001](https://doi.org/10.2139/ssrn.2402001).
- **Berman-Plemmons** **[BIB + SEC]**: [SIAM 1994 edition](https://doi.org/10.1137/1.9781611971262), chapter 6 is "M-Matrices" ([Crossref](https://doi.org/10.1137/1.9781611971262.ch6)); original [Academic Press/Elsevier 1979](https://doi.org/10.1016/C2013-0-10361-3). Secondary sources cite the equivalence of Z-matrix, nonsingular M-matrix and non-negative inverse to "Theorem 2.3" of chapter 6 ([Wikipedia M-matrix](https://en.wikipedia.org/wiki/M-matrix), [Higham](https://nhigham.com/2021/03/16/what-is-an-m-matrix/)).
- **Tavella-Randall** **[REC]**: *Pricing Financial Instruments: The Finite Difference Method*, Wiley, April 2000, ISBN 978-0-471-19760-7 ([Wiley](https://gov.wiley.com/WileyCDA/WileyTitle/productCd-0471197602.html)). A later paper names a "Tavella-Randall" graded mesh ([arXiv:1604.05178](https://arxiv.org/abs/1604.05178), via search summary). The book has no book-level DOI that I could find.

### Inferences
- Andreasen-Huge's "Risk 24(3)" is plausible: Kahale's Risk 17 is 2004, so vol. 24 is 2011 and March is issue 3. That is my arithmetic, not a confirmed record. Cite as: Andreasen, J. and Huge, B. (2011), Volatility interpolation, Risk, March, with the SSRN DOI, and verify the pages.
- For the paper's M-matrix argument: if off-diagonals are non-positive and columns sum to 1, each diagonal entry equals 1 plus the sum of absolute off-diagonals in its column. That is strict column diagonal dominance, so the matrix is a nonsingular M-matrix without any further hypothesis (my derivation), and this is why Buehler-Ryskin's Theorem 2.1 needs no extra dominance assumption. Hence one implicit step of forward Dupire gives a valid transition kernel.

### Gaps
- **NOT VERIFIED: Andreasen-Huge volume, issue and pages.** Article paywalled; pages 86-89 rest on GJ's list alone.
- **NOT VERIFIED: Le Floc'h-Kennedy page range** (51-79 is from memory only) and Dupire's issue number (commonly "7(1)", from memory).
- **NOT VERIFIED: Hagan et al. content** (from memory: moment-preserving reduction to a one-dimensional forward equation with absorbing boundaries and conservation). Paywalled.
- **NOT VERIFIED: Tavella-Randall's sinh transformation.** I confirmed a chapter on coordinate transformations and the "Tavella-Randall mesh" naming only, not the sinh formula or a page. Do not attach a page or equation number.
- **NOT VERIFIED: Berman-Plemmons theorem number and page.** Secondary sources only; numbering of the 1994 edition not inspected.
- Buehler-Ryskin Theorem 2.1 was read in the theorem statement only, not its appendix proof.
- Reghai et al. full text not read.

## 4. Discrete and LP tests, and shape-constrained estimation

### Takeaway
Cohen-Reisinger-Wang (2020) is the definitive sparse LP reference. It reduces Cousot's test strategies from O(N^3) to O(m^2 N) linear constraints on normalised prices, treats bid-ask only through the objective (soft bounds), and repairs with a minimal perturbation. It was published in Applied Mathematical Finance 27(5), 345-373.

### Cited Findings
**Cohen, Reisinger, Wang (2020)** **[FT, arXiv v1]** — [arXiv:2008.09454](https://arxiv.org/abs/2008.09454); bibliographic data from [Crossref](https://doi.org/10.1080/1350486X.2020.1846573) and [Oxford ORA](https://ora.ox.ac.uk/objects/uuid:77110176-4528-42c1-85eb-2f78b94514e8), both giving vol. 27, issue 5, pp. 345-373. A search-tool summary gave "27(4), 288-316"; that is contradicted by both and should not be used.
- Setting: European calls, non-zero deterministic rates and dividends, liquid bonds and forwards. Normalise c = C/(D F), k = K/F, M_T = S_T/F_T.
- Augment each expiry with k_0 = 0, c_0 = 1 to capture the forward.
- Definition: static arbitrage uses fixed option positions at time 0 and underlying trades at finitely many dates. Everything else is dynamic arbitrage. Static constraints are stated as prerequisites at time 0 for admitting a dynamically arbitrage-free model.
- Test strategies (revising Cousot): vertical spread, calendar spread and calendar vertical spread; vertical butterfly and calendar butterfly.
- Proposition 1 (Cousot): all test strategies non-negative and all vertical spreads at most 1 iff risk-neutral marginals exist that are non-decreasing in convex order with mean 1. With Kellerer this is sufficient for no static arbitrage, and it is necessary if semi-static strategies are allowed (Cousot's Appendix A).
- Table 1, reduced constraints:

| Category | Requirement | Count |
|---|---|---|
| C1 Outright | c at last strike >= 0 | m |
| C2 Vertical spread | adjacent VS >= 0, first VS <= 1 | N+m |
| C3 Vertical butterfly | adjacent VB >= 0 | N-m |
| C4 Calendar spread | same k across expiries | O(mN) |
| C5 Calendar vertical spread | across expiries | O(mN) |
| C6.1 Calendar butterfly I | absolute location convexity | O(m^2 N) |
| C6.2 Calendar butterfly II | relative location convexity | O(m^2 N) |

- Proposition 2: C1-C6 imply all test-strategy conditions. Total R is in O(m^2 N), down from O(N^3), and is a system A c >= b of inequalities in at most three prices each. Feasible by construction, because Black-Scholes prices satisfy it.
- Repair: min_eps f(eps) subject to A eps >= b - A c.
- Objectives:
  - The l1 objective is sparse and is an LP.
  - The l1-BA objective is f_j(x) = max(-x - delta_b + delta_0, -(delta_0/delta_b) x, (delta_0/delta_a) x, x - delta_a + delta_0), with delta_0 <= min(delta_a, delta_b) for each j, and the choice in eq. (8) is delta_0 = (1/N) min_j min(delta_a_j, delta_b_j). The inner minimum symbol was lost in extraction and is reconstructed from the stated constraint, so check it in the PDF.
- **Bid-ask**: treated as **soft** bounds through the objective, because hard bounds can make the problem infeasible. Marginal cost is at most 1 inside the band and 1 outside.
- Executable arbitrage: if l1-BA repair leaves any price outside its band, an executable arbitrage exists, built by buying at ask and selling at bid.

**Cohen, Reisinger, Wang (2023)** **[FT sections + BIB]**: option prices are affine in latent factors, static no-arbitrage gives a convex polytope state space, and an HJM-type drift condition removes dynamic arbitrage. Neural networks are constrained to keep the process in the polytope — [arXiv:2105.11053](https://arxiv.org/abs/2105.11053), [AMF 30(1), 1-46](https://doi.org/10.1080/1350486X.2023.2257217). It contrasts Carr-Madan's rectangular-lattice constraints with arbitrary lattices, and builds on Davis-Hobson and Cousot.

**Other discrete and estimation sources**
- **Cousot (2007)** **[SEC + BIB]**: [J. Banking & Finance 31(11), 3377-3397](https://doi.org/10.1016/j.jbankfin.2007.04.006).
- **Bertsimas-Popescu (2002)** **[REC]**: semidefinite optimisation gives best-possible option bounds from moments of the underlying, and conversely bounds on moments from observed option prices — [Oper. Res. 50(2), 358-374](https://doi.org/10.1287/opre.50.2.358.424).
- **Hodges (1996)** **[SEC + BIB]**: bounds on the slope of the skew from strike-monotonicity of call and put prices, per Lee's description — [Lee](https://math.uchicago.edu/~rl/moment.pdf). **Crossref title reads "Arbitrage Bounds **of** the Implied Volatility Strike and Term Structures of European-Style Options"**, J. Derivatives 3(4), 23-35 ([record](https://doi.org/10.3905/jod.1996.407950)); the brief's implied "on" is not what the record shows.
- **Laurent-Leisen** **[SEC + BIB]**: book chapter [in *Quantitative Analysis in Financial Markets*, 2001, pp. 216-238](https://doi.org/10.1142/9789812810663_0008); [SSRN 145370, 1999](https://doi.org/10.2139/ssrn.145370). Davis-Hobson cite it as 2000 and describe it as a finite option set and when a consistent model can be built, similar in spirit to their Theorem 4.2.
- **Ait-Sahalia-Duarte (2003)** **[REC]**: constrained local polynomial estimator with monotonicity and convexity for the state price density. Unconstrained estimators violated the constraints on more than half the trading days in 1999 — [abstract](https://ideas.repec.org/a/eee/econom/v116y2003i1-2p9-47.html), [J. Econometrics 116(1-2), 9-47](https://doi.org/10.1016/S0304-4076(03)00102-7).
- **Yatchew-Hardle (2006)** **[BIB]**: [J. Econometrics 133(2), 579-599](https://doi.org/10.1016/j.jeconom.2005.06.031).
- **Bondarenko (2003)** **[BIB]**: [J. Econometrics 116(1-2), 85-112](https://doi.org/10.1016/S0304-4076(03)00104-0).

### Inferences
- Testing only adjacent-strike butterflies and same-moneyness calendars is insufficient on a non-rectangular lattice. That is the content of categories C5 and C6 and of Davis-Hobson's remark that intertemporal conditions involve all options jointly.
- On a common forward-moneyness grid, C5 and C6 should become redundant by Davis-Hobson's Corollary 4.1. I did not see CRW state this, so it is my inference.

### Gaps
- Published-versus-arXiv differences in CRW Table 1 were not checked. The table's extraction was garbled, so category wording above is reconstructed; verify it before quoting.
- **NOT VERIFIED: Yatchew-Hardle and Bondarenko content.** No abstract available. From titles: constrained least squares with bootstrap, and positive convolution approximation.
- Laurent-Leisen and Cousot full texts not read.

## 5. Volatility surface dynamics, stylised facts, and what dynamics add

### Takeaway
Static conditions constrain a single surface; they do not constrain how it moves. For a dynamic model, every traded option must be a martingale under a common measure, which gives HJM-type drift and consistency restrictions. Rogers-Tehranchi and Schweizer-Wissel show that naive implied-volatility dynamics can fail. Kallsen-Kruehner state plainly that absence of static arbitrage does not imply absence of arbitrage altogether.

### Cited Findings
- **Kallsen-Kruehner (2015)** **[FT, arXiv v2]**:
  - The paper transfers HJM to the call surface with a time-inhomogeneous Levy codebook, in contrast to Carmona-Nadtochiy's local-volatility codebook.
  - Static constraints hold automatically if the codebook is well chosen, and the authors state directly that static no-arbitrage does not imply no arbitrage overall.
  - Theorem 3.7: for an option surface model, strongly risk neutral, risk neutral, the conditional expectation condition, and the consistency plus drift conditions are all equivalent — [arXiv:1305.5621](https://arxiv.org/abs/1305.5621), [Finance Stoch. 19(3), 583-615](https://doi.org/10.1007/s00780-015-0263-1).
- **Rogers-Tehranchi (2010)** **[FT]**: Ross's conjecture: if Sigma_t(k,tau) = Sigma_0(k,tau) + xi_t for all t, tau, k, then xi_t = 0 a.s.
  - Section 3 (Theorem 3.1, under S_t > 0 a.s.) shows long implied volatilities cannot fall.
  - Section 4 (Theorem 4.1) proves the conjecture under a growth condition (10) on g_p(t) = log E(S_t^p)/(p(p-1)).
  - They warn that blindly imposing dynamics on the surface may be inconsistent.
  - Remark 3 gives a cautionary example with V_t(k,tau) = (t+tau)^2 - t^2, so squared implied volatility shifts in parallel (Sigma_t^2 = tau + 2t). The conjecture is therefore false for implied average variance. The authors say this is not a counterexample to Ross's conjecture, and that it falls outside Theorem 4.1 because log E(S_t^p) grows quadratically — [paper](http://www.statslab.cam.ac.uk/~mike/papers/parallel-shifts.pdf).
- **Schweizer-Wissel (2008a)** **[REC]**: all maturities with a fixed payoff; no-arbitrage is characterised as drift conditions on forward implied volatilities; existence and uniqueness are studied for the resulting infinite SDE system — [Math. Finance 18(1), 77-114](https://doi.org/10.1111/j.1467-9965.2007.00323.x).
- **Schweizer-Wissel (2008b)** **[SEC + BIB]**: [Finance Stoch. 12(4), 469-505](https://doi.org/10.1007/s00780-008-0068-6). CRW's neural-SDE paper describes a parameterisation by "local implied volatilities X(K) and price level Y", free of static arbitrage if X(K) > 0 for all K ([arXiv:2105.11053](https://arxiv.org/abs/2105.11053), which cites its Definitions 4.1 and 4.4).
- **Carmona-Nadtochiy (2009)** **[SEC + BIB]**: [Finance Stoch. 13(1), 1-48](https://doi.org/10.1007/s00780-008-0078-4), with a local-volatility codebook per [Kallsen-Kruehner](https://arxiv.org/abs/1305.5621).
- **Cont-da Fonseca (2002)** **[REC]**: SP500 and FTSE surfaces fluctuate with a small number of orthogonal factors; factor shapes, dynamics and correlation with the index are studied — [abstract](https://ideas.repec.org/a/taf/quantf/v2y2002i1p45-60.html), [QF 2(1), 45-60](https://doi.org/10.1088/1469-7688/2/1/304).
- **Dumas, Fleming, Whaley (1998)** **[REC]**: S&P 500 options June 1988-December 1993. The deterministic volatility function model predicts and hedges no better than an ad hoc smoothing of Black-Scholes implied volatilities — [JF 53(6), 2059-2106](https://doi.org/10.1111/0022-1082.00083).
- **Carr-Wu (2016)** **[REC]**: starts from near-term surface dynamics, derives no-arbitrage constraints on the current shape, and finds the extracted risk premium predicts future stock returns — [abstract](https://ideas.repec.org/a/eee/jfinec/v120y2016i1p1-20.html), [JFE 120(1), 1-20](https://doi.org/10.1016/j.jfineco.2016.01.004).
- **Buehler** **[BIB]**: "Volatility Markets: Consistent Modelling, Hedging and Practical Implementation", [SSRN 1118245](https://doi.org/10.2139/ssrn.1118245), dated 2008 in Crossref; [Consistent variance curve models, Finance Stoch. 10(2), 178-203](https://doi.org/10.1007/s00780-006-0008-2); [Expensive martingales, QF 6(3), 207-218](https://doi.org/10.1080/14697680600668071). Roper describes the latter as treating a finite family of strikes and maturities.
- **Gatheral (2006)** **[BIB]**: [Wiley, DOI 10.1002/9781119202073](https://doi.org/10.1002/9781119202073); Crossref shows an issued date of 2012-01-02 and no author for this DOI, while Roper cites Wiley 2006. I use 2006.
- **Rebonato** **[BIB]**: [Volatility and Correlation: The Perfect Hedger and the Fox, Wiley 2004](https://doi.org/10.1002/9781118673539). Davis-Hobson cite Rebonato (1999), section 6.6, for arbitrage being discussed without precise conditions; that earlier edition is a separate citation.

### Inferences
- What is needed beyond static constraints is at least: (a) a joint measure making all discounted options martingales (CRW's eq. (1) expresses this as FFTAP), and (b) a drift restriction determined by the diffusive part, plus (c) a consistency condition linking the surface to the underlying's dynamics. This synthesises Kallsen-Kruehner, CRW and Schweizer-Wissel.
- A generative model that samples surfaces satisfying static constraints alone makes no claim about dynamic arbitrage. Papers should state that limit explicitly.

### Gaps
- **NOT VERIFIED: Schweizer-Wissel (2008b) and Carmona-Nadtochiy abstracts** (Springer access redirect). Their exact theorems were not read.
- **NOT VERIFIED: Buehler's thesis status** (from memory: TU Berlin, 2006). Crossref shows SSRN 2008 only.
- **NOT VERIFIED: stylised-fact claims from Gatheral's book and Rebonato.** Not read; page-level citations are not available from me.
- The extraction of Rogers-Tehranchi Theorem 4.1 lost the relation symbols in condition (10) and in the sign of its first conclusion, so read it directly before quoting.

## 6. Pricing and structural models

### Takeaway
Bibliographic data for this group are well confirmed; content notes are mostly abstract-level. A Sato process has a self-decomposable law at unit time and additive self-similar dynamics, which is the structural link to surfaces. I could not read Sato (1991) itself, so that link is second-hand. "Mijatovic-Pistorius 2013" resolves to a barrier-option Markov-chain paper, so confirm that it is the one intended.

### Cited Findings
- **Heston (1993)** **[BIB]**: [RFS 6(2), 327-343](https://doi.org/10.1093/rfs/6.2.327).
- **Bates (1996)** **[BIB]**: [RFS 9(1), 69-107](https://doi.org/10.1093/rfs/9.1.69). Published title: "Jumps and Stochastic Volatility: Exchange Rate Processes Implicit in Deutsche Mark Options".
- **Fang-Oosterlee (2008)** **[REC]**: COS method. It exploits the link between the characteristic function and Fourier-cosine coefficients of the density, usually with exponential convergence and linear complexity — [SISC 31(2), 826-848](https://doi.org/10.1137/080718061).
- **Carr-Madan (1999)** **[BIB]**: [JCF 2(4), 61-73](https://doi.org/10.21314/JCF.1999.043).
- **Lewis (2001)** **[BIB]**: [SSRN 282110](https://doi.org/10.2139/ssrn.282110), "A Simple Option Formula for General Jump-Diffusion and Other Exponential Levy Processes".
- **Jackel (2015)** **[BIB]**: [Wilmott 2015(75), 40-53](https://doi.org/10.1002/wilm.10395).
- **Bayer, Friz, Gatheral (2016)** **[BIB]**: [QF 16(6), 887-904](https://doi.org/10.1080/14697688.2015.1099717). Online 2015. The rough Bergomi name is not confirmed from what I read.
- **El Euch-Rosenbaum (2019)** **[REC]**: uses a link between nearly unstable Hawkes processes and fractional volatility models to compute the characteristic function of rough Heston — [arXiv:1609.02108](https://arxiv.org/abs/1609.02108), [Math. Finance 29(1), 3-38](https://doi.org/10.1111/mafi.12173).
- **Carr, Geman, Madan, Yor (2007)** **[REC]**: a four-parameter self-similar additive process with a self-decomposable unit-time law; six models adequately fit European prices across strikes and maturities at a point in time — [Math. Finance 17(1), 31-57](https://doi.org/10.1111/j.1467-9965.2007.00293.x).
- **Sato** **[SEC]**: later papers report that a law is self-decomposable iff, for each H > 0, a unique additive H-self-similar process has that law at time 1, attributed to Sato (1991), [Probab. Theory Relat. Fields 89(3), 285-300](https://doi.org/10.1007/BF01198788). Seen via a search summary of [arXiv:2106.10175](https://arxiv.org/abs/2106.10175) and [arXiv:1003.0552](https://arxiv.org/abs/1003.0552); I did not open the exact page. Book: *Levy Processes and Infinitely Divisible Distributions*, known via a [review record](https://doi.org/10.2307/3621820).
- **Mijatovic-Pistorius (2013)** **[REC]**: continuous-time Markov chain approximation for barrier options in one-dimensional Markov models, including a local Levy process and local-volatility jump-diffusion, with a convergence proof and error estimates — [Math. Finance 23(1), 1-38](https://doi.org/10.1111/j.1467-9965.2011.00486.x).

### Inferences
- A model-based surface (Heston, Bates, Levy or Sato with a true-martingale price) is statically arbitrage-free by construction up to numerical pricing and inversion error, by the Roper-type representation. The caveat is the strict-local-martingale case. This is inference, not a theorem from one of these sources.

### Gaps
- **NOT VERIFIED: content of Heston, Bates, Carr-Madan FFT, Lewis, Jackel, and Bayer-Friz-Gatheral.** Only well-known summaries from memory; none read for these notes.
- **NOT VERIFIED: Sato's book publisher data** (from memory: Cambridge University Press, 1999, ISBN 0-521-55302-4). No book-level DOI found.
- Whether the brief's "Mijatovic-Pistorius 2013" is the intended paper is unknown. Other papers by those authors exist; this record is the one matching the year.

## BibTeX

Notes on this block: I resolved every DOI below against the Crossref API, and all 61 returned the expected title and authors, except that Crossref lists no author for Gatheral's book. Five entries have no DOI (Roper, Kahale, Dupire, Tavella-Randall, Sato's book), and each says so in its `note`. Some fields came from another paper's reference list or a publisher page rather than Crossref; the `note` marks these. `year` is the volume year, which can differ from Crossref's online date. arXiv and SSRN DOIs are used only where no journal version was confirmed.

```bibtex
@article{breeden1978prices,
  author  = {Breeden, Douglas T. and Litzenberger, Robert H.},
  title   = {Prices of State-Contingent Claims Implicit in Option Prices},
  journal = {The Journal of Business}, year = {1978}, volume = {51}, number = {4}, pages = {621--651},
  doi     = {10.1086/296025}, note = {End page from Gatheral-Jacquier reference list; Crossref gives first page only}
}
@article{merton1973theory,
  author  = {Merton, Robert C.},
  title   = {Theory of Rational Option Pricing},
  journal = {The Bell Journal of Economics and Management Science}, year = {1973}, volume = {4}, number = {1}, pages = {141--183},
  doi     = {10.2307/3003143}, note = {End page NOT VERIFIED; Crossref gives first page only}
}
@article{carr2005note,
  author  = {Carr, Peter and Madan, Dilip B.},
  title   = {A Note on Sufficient Conditions for No Arbitrage},
  journal = {Finance Research Letters}, year = {2005}, volume = {2}, number = {3}, pages = {125--130},
  doi     = {10.1016/j.frl.2005.04.005}
}
@article{davis2007range,
  author  = {Davis, Mark H. A. and Hobson, David G.},
  title   = {The Range of Traded Option Prices},
  journal = {Mathematical Finance}, year = {2007}, volume = {17}, number = {1}, pages = {1--14},
  doi     = {10.1111/j.1467-9965.2007.00291.x}
}
@techreport{roper2010arbitrage,
  author      = {Roper, Michael},
  title       = {Arbitrage Free Implied Volatility Surfaces},
  institution = {School of Mathematics and Statistics, The University of Sydney}, year = {2010}, type = {Preprint},
  url         = {https://maths.usyd.edu.au/u/pubs/publist/preprints/2010/roper-9.html},
  note        = {Dated 26 March 2010. No DOI; no journal version found}
}
@article{lee2004moment,
  author  = {Lee, Roger W.},
  title   = {The Moment Formula for Implied Volatility at Extreme Strikes},
  journal = {Mathematical Finance}, year = {2004}, volume = {14}, number = {3}, pages = {469--480},
  doi     = {10.1111/j.0960-1627.2004.00200.x}
}
@incollection{lee2005implied,
  author    = {Lee, Roger W.},
  title     = {Implied Volatility: Statics, Dynamics, and Probabilistic Interpretation},
  booktitle = {Recent Advances in Applied Probability}, year = {2005}, pages = {241--268}, publisher = {Springer},
  doi       = {10.1007/0-387-23394-6_11}, note = {Year and publisher from Roper reference list}
}
@article{gatheral2014arbitrage,
  author  = {Gatheral, Jim and Jacquier, Antoine},
  title   = {Arbitrage-Free {SVI} Volatility Surfaces},
  journal = {Quantitative Finance}, year = {2014}, volume = {14}, number = {1}, pages = {59--71},
  doi     = {10.1080/14697688.2013.819986}
}
@article{durrleman2010from,
  author  = {Durrleman, Valdo},
  title   = {From Implied to Spot Volatilities},
  journal = {Finance and Stochastics}, year = {2010}, volume = {14}, number = {2}, pages = {157--177},
  doi     = {10.1007/s00780-009-0112-1}
}
@article{fengler2009arbitrage,
  author  = {Fengler, Matthias R.},
  title   = {Arbitrage-Free Smoothing of the Implied Volatility Surface},
  journal = {Quantitative Finance}, year = {2009}, volume = {9}, number = {4}, pages = {417--428},
  doi     = {10.1080/14697680802595585}
}
@article{fengler2015semi,
  author  = {Fengler, Matthias R. and Hin, Lin-Yee},
  title   = {Semi-Nonparametric Estimation of the Call-Option Price Surface under Strike and Time-to-Expiry No-Arbitrage Constraints},
  journal = {Journal of Econometrics}, year = {2015}, volume = {184}, number = {2}, pages = {242--261},
  doi     = {10.1016/j.jeconom.2014.09.003}
}
@article{fengler2015simple,
  author  = {Fengler, Matthias R. and Hin, Lin-Yee},
  title   = {A Simple and General Approach to Fitting the Discount Curve under No-Arbitrage Constraints},
  journal = {Finance Research Letters}, year = {2015}, volume = {15}, pages = {78--84},
  doi     = {10.1016/j.frl.2015.08.006}, note = {About discount curves, not implied volatility surfaces}
}
@article{kahale2004arbitrage,
  author  = {Kahal{\'e}, Nabil},
  title   = {An Arbitrage-Free Interpolation of Volatilities},
  journal = {Risk}, year = {2004}, volume = {17}, pages = {102--106},
  note    = {No DOI. Volume and pages from reference lists of Gatheral-Jacquier and Cohen et al.}
}
@article{guo2016generalized,
  author  = {Guo, Gaoyue and Jacquier, Antoine and Martini, Claude and Neufcourt, Leo},
  title   = {Generalized Arbitrage-Free {SVI} Volatility Surfaces},
  journal = {SIAM Journal on Financial Mathematics}, year = {2016}, volume = {7}, number = {1}, pages = {619--641},
  doi     = {10.1137/120900320}
}
@article{rogers2010can,
  author  = {Rogers, L. C. G. and Tehranchi, M. R.},
  title   = {Can the Implied Volatility Surface Move by Parallel Shifts?},
  journal = {Finance and Stochastics}, year = {2010}, volume = {14}, number = {2}, pages = {235--248},
  doi     = {10.1007/s00780-008-0081-9}
}
@article{tehranchi2016uniform,
  author  = {Tehranchi, Michael R.},
  title   = {Uniform Bounds for {Black--Scholes} Implied Volatility},
  journal = {SIAM Journal on Financial Mathematics}, year = {2016}, volume = {7}, number = {1}, pages = {893--916},
  doi     = {10.1137/14095248X}
}
@incollection{hobson2011skorokhod,
  author    = {Hobson, David},
  title     = {The {Skorokhod} Embedding Problem and Model-Independent Bounds for Option Prices},
  booktitle = {Lecture Notes in Mathematics}, year = {2011}, pages = {267--318}, publisher = {Springer},
  doi       = {10.1007/978-3-642-14660-2_4}, note = {Series volume number NOT VERIFIED}
}
@article{cox2005local,
  author  = {Cox, Alexander M. G. and Hobson, David G.},
  title   = {Local Martingales, Bubbles and Option Prices},
  journal = {Finance and Stochastics}, year = {2005}, volume = {9}, number = {4}, pages = {477--492},
  doi     = {10.1007/s00780-005-0162-y}
}
@article{strassen1965existence,
  author  = {Strassen, V.},
  title   = {The Existence of Probability Measures with Given Marginals},
  journal = {The Annals of Mathematical Statistics}, year = {1965}, volume = {36}, number = {2}, pages = {423--439},
  doi     = {10.1214/aoms/1177700153}
}
@article{kellerer1972markov,
  author  = {Kellerer, Hans G.},
  title   = {{Markov-Komposition} und eine Anwendung auf {Martingale}},
  journal = {Mathematische Annalen}, year = {1972}, volume = {198}, number = {3}, pages = {99--122},
  doi     = {10.1007/BF01432281}
}
@book{hirsch2011peacocks,
  author    = {Hirsch, Francis and Profeta, Christophe and Roynette, Bernard and Yor, Marc},
  title     = {Peacocks and Associated Martingales, with Explicit Constructions},
  publisher = {Springer}, series = {Bocconi \& Springer Series}, year = {2011},
  doi       = {10.1007/978-88-470-1908-9}
}
@article{beiglbock2013model,
  author  = {Beiglb{\"o}ck, Mathias and Henry-Labord{\`e}re, Pierre and Penkner, Friedrich},
  title   = {Model-Independent Bounds for Option Prices---A Mass Transport Approach},
  journal = {Finance and Stochastics}, year = {2013}, volume = {17}, number = {3}, pages = {477--501},
  doi     = {10.1007/s00780-013-0205-8}
}
@misc{henrylabordere2019from,
  author = {Henry-Labord{\`e}re, Pierre},
  title  = {From (Martingale) {Schr{\"o}dinger} Bridges to a New Class of Stochastic Volatility Models},
  year   = {2019}, eprint = {1904.04554}, archivePrefix = {arXiv},
  doi    = {10.2139/ssrn.3353270}, note = {SSRN DOI; SSRN title has singular "Model". No journal version confirmed}
}
@misc{demarch2019building,
  author = {De March, Hadrien and Henry-Labord{\`e}re, Pierre},
  title  = {Building Arbitrage-Free Implied Volatility: {Sinkhorn's} Algorithm and Variants},
  year   = {2019}, eprint = {1902.04456}, archivePrefix = {arXiv},
  doi    = {10.2139/ssrn.3326486}, note = {SSRN DOI. No journal version confirmed}
}
@article{dupire1994pricing,
  author  = {Dupire, Bruno},
  title   = {Pricing with a Smile},
  journal = {Risk}, year = {1994}, volume = {7}, pages = {18--20},
  note    = {No DOI. Volume and pages from reference lists of Cohen et al.}
}
@article{andreasen2011volatility,
  author  = {Andreasen, Jesper and Huge, Brian},
  title   = {Volatility Interpolation},
  journal = {Risk}, year = {2011}, month = mar, pages = {86--89},
  doi     = {10.2139/ssrn.1694972},
  note    = {DOI is the 2010 SSRN working paper. Month from Buehler-Ryskin; pages from Gatheral-Jacquier only; volume 24(3) NOT VERIFIED}
}
@misc{buehler2015discrete,
  author = {Buehler, Hans and Ryskin, Evgeny},
  title  = {Discrete Local Volatility for Large Time Steps (Extended Version)},
  year   = {2015}, doi = {10.2139/ssrn.2642630}
}
@misc{buehler2016discrete,
  author = {Buehler, Hans and Ryskin, Evgeny},
  title  = {Discrete Local Volatility for Large Time Steps (Short Version)},
  year   = {2016}, doi = {10.2139/ssrn.2783409}, note = {Author-hosted version 1.4 is dated June 2017}
}
@misc{reghai2012local,
  author = {Reghai, Adil and Boya, Gilles and Vong, Ghislain},
  title  = {Local Volatility: Smooth Calibration and Fast Usage},
  year   = {2012}, doi = {10.2139/ssrn.2008215}
}
@article{lefloch2017finite,
  author  = {Le Floc'h, Fabien and Kennedy, Gary},
  title   = {Finite Difference Techniques for Arbitrage-Free {SABR}},
  journal = {The Journal of Computational Finance}, year = {2017}, volume = {20}, number = {3},
  doi     = {10.21314/JCF.2016.320}, note = {Page range NOT VERIFIED; volume and issue from Risk.net issue page}
}
@article{hagan2014arbitrage,
  author  = {Hagan, Patrick S. and Kumar, Deep and Lesniewski, Andrew and Woodward, Diana},
  title   = {Arbitrage-Free {SABR}},
  journal = {Wilmott}, year = {2014}, volume = {2014}, number = {69}, pages = {60--75},
  doi     = {10.1002/wilm.10290}
}
@book{berman1994nonnegative,
  author    = {Berman, Abraham and Plemmons, Robert J.},
  title     = {Nonnegative Matrices in the Mathematical Sciences},
  publisher = {Society for Industrial and Applied Mathematics}, year = {1994},
  doi       = {10.1137/1.9781611971262}, isbn = {9780898713213}, note = {Original: Academic Press, 1979, doi 10.1016/C2013-0-10361-3}
}
@book{tavella2000pricing,
  author    = {Tavella, Domingo and Randall, Curt},
  title     = {Pricing Financial Instruments: The Finite Difference Method},
  publisher = {Wiley}, year = {2000}, isbn = {9780471197607}, note = {No DOI found; data from publisher page}
}
@article{cohen2020detecting,
  author  = {Cohen, Samuel N. and Reisinger, Christoph and Wang, Sheng},
  title   = {Detecting and Repairing Arbitrage in Traded Option Prices},
  journal = {Applied Mathematical Finance}, year = {2020}, volume = {27}, number = {5}, pages = {345--373},
  doi     = {10.1080/1350486X.2020.1846573}
}
@article{cohen2023arbitrage,
  author  = {Cohen, Samuel N. and Reisinger, Christoph and Wang, Sheng},
  title   = {Arbitrage-Free Neural-{SDE} Market Models},
  journal = {Applied Mathematical Finance}, year = {2023}, volume = {30}, number = {1}, pages = {1--46},
  doi     = {10.1080/1350486X.2023.2257217}
}
@article{cousot2007conditions,
  author  = {Cousot, Laurent},
  title   = {Conditions on Option Prices for Absence of Arbitrage and Exact Calibration},
  journal = {Journal of Banking \& Finance}, year = {2007}, volume = {31}, number = {11}, pages = {3377--3397},
  doi     = {10.1016/j.jbankfin.2007.04.006}
}
@article{bertsimas2002relation,
  author  = {Bertsimas, Dimitris and Popescu, Ioana},
  title   = {On the Relation Between Option and Stock Prices: A Convex Optimization Approach},
  journal = {Operations Research}, year = {2002}, volume = {50}, number = {2}, pages = {358--374},
  doi     = {10.1287/opre.50.2.358.424}
}
@article{hodges1996arbitrage,
  author  = {Hodges, Hardy M.},
  title   = {Arbitrage Bounds of the Implied Volatility Strike and Term Structures of European-Style Options},
  journal = {The Journal of Derivatives}, year = {1996}, volume = {3}, number = {4}, pages = {23--35},
  doi     = {10.3905/jod.1996.407950}
}
@incollection{laurent2001building,
  author    = {Laurent, Jean-Paul and Leisen, Dietmar P. J.},
  title     = {Building a Consistent Pricing Model from Observed Option Prices},
  booktitle = {Quantitative Analysis in Financial Markets}, year = {2001}, pages = {216--238}, publisher = {World Scientific},
  doi       = {10.1142/9789812810663_0008}, note = {Volume and editor NOT VERIFIED. SSRN 1999 doi 10.2139/ssrn.145370; Davis-Hobson cite as 2000}
}
@article{aitsahalia2003nonparametric,
  author  = {A{\"i}t-Sahalia, Yacine and Duarte, Jefferson},
  title   = {Nonparametric Option Pricing under Shape Restrictions},
  journal = {Journal of Econometrics}, year = {2003}, volume = {116}, number = {1--2}, pages = {9--47},
  doi     = {10.1016/S0304-4076(03)00102-7}
}
@article{yatchew2006nonparametric,
  author  = {Yatchew, Adonis and H{\"a}rdle, Wolfgang},
  title   = {Nonparametric State Price Density Estimation Using Constrained Least Squares and the Bootstrap},
  journal = {Journal of Econometrics}, year = {2006}, volume = {133}, number = {2}, pages = {579--599},
  doi     = {10.1016/j.jeconom.2005.06.031}
}
@article{bondarenko2003estimation,
  author  = {Bondarenko, Oleg},
  title   = {Estimation of Risk-Neutral Densities Using Positive Convolution Approximation},
  journal = {Journal of Econometrics}, year = {2003}, volume = {116}, number = {1--2}, pages = {85--112},
  doi     = {10.1016/S0304-4076(03)00104-0}
}
@article{cont2002dynamics,
  author  = {Cont, Rama and da Fonseca, Jos{\'e}},
  title   = {Dynamics of Implied Volatility Surfaces},
  journal = {Quantitative Finance}, year = {2002}, volume = {2}, number = {1}, pages = {45--60},
  doi     = {10.1088/1469-7688/2/1/304}
}
@article{dumas1998implied,
  author  = {Dumas, Bernard and Fleming, Jeff and Whaley, Robert E.},
  title   = {Implied Volatility Functions: Empirical Tests},
  journal = {The Journal of Finance}, year = {1998}, volume = {53}, number = {6}, pages = {2059--2106},
  doi     = {10.1111/0022-1082.00083}
}
@article{carr2016analyzing,
  author  = {Carr, Peter and Wu, Liuren},
  title   = {Analyzing Volatility Risk and Risk Premium in Option Contracts: A New Theory},
  journal = {Journal of Financial Economics}, year = {2016}, volume = {120}, number = {1}, pages = {1--20},
  doi     = {10.1016/j.jfineco.2016.01.004}
}
@book{gatheral2006volatility,
  author    = {Gatheral, Jim},
  title     = {The Volatility Surface: A Practitioner's Guide},
  publisher = {Wiley}, year = {2006},
  doi       = {10.1002/9781119202073}, note = {Crossref shows issued 2012 and no author for this DOI; author and 2006 from Roper reference list}
}
@book{rebonato2004volatility,
  author    = {Rebonato, Riccardo},
  title     = {Volatility and Correlation: The Perfect Hedger and the Fox},
  publisher = {Wiley}, year = {2004},
  doi       = {10.1002/9781118673539}, isbn = {9780470091395}
}
@article{schweizer2008term,
  author  = {Schweizer, Martin and Wissel, Johannes},
  title   = {Term Structures of Implied Volatilities: Absence of Arbitrage and Existence Results},
  journal = {Mathematical Finance}, year = {2008}, volume = {18}, number = {1}, pages = {77--114},
  doi     = {10.1111/j.1467-9965.2007.00323.x}
}
@article{schweizer2008arbitrage,
  author  = {Schweizer, Martin and Wissel, Johannes},
  title   = {Arbitrage-Free Market Models for Option Prices: The Multi-Strike Case},
  journal = {Finance and Stochastics}, year = {2008}, volume = {12}, number = {4}, pages = {469--505},
  doi     = {10.1007/s00780-008-0068-6}
}
@article{carmona2009local,
  author  = {Carmona, Ren{\'e} and Nadtochiy, Sergey},
  title   = {Local Volatility Dynamic Models},
  journal = {Finance and Stochastics}, year = {2009}, volume = {13}, number = {1}, pages = {1--48},
  doi     = {10.1007/s00780-008-0078-4}
}
@article{kallsen2015heath,
  author  = {Kallsen, Jan and Kr{\"u}hner, Paul},
  title   = {On a {Heath--Jarrow--Morton} Approach for Stock Options},
  journal = {Finance and Stochastics}, year = {2015}, volume = {19}, number = {3}, pages = {583--615},
  doi     = {10.1007/s00780-015-0263-1}
}
@misc{buehler2008volatility,
  author = {Buehler, Hans},
  title  = {Volatility Markets: Consistent Modelling, Hedging and Practical Implementation},
  year   = {2008}, doi = {10.2139/ssrn.1118245}, note = {SSRN record; thesis status NOT VERIFIED}
}
@article{buehler2006consistent,
  author  = {Buehler, Hans},
  title   = {Consistent Variance Curve Models},
  journal = {Finance and Stochastics}, year = {2006}, volume = {10}, number = {2}, pages = {178--203},
  doi     = {10.1007/s00780-006-0008-2}
}
@article{buehler2006expensive,
  author  = {Buehler, Hans},
  title   = {Expensive Martingales},
  journal = {Quantitative Finance}, year = {2006}, volume = {6}, number = {3}, pages = {207--218},
  doi     = {10.1080/14697680600668071}
}
@article{heston1993closed,
  author  = {Heston, Steven L.},
  title   = {A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options},
  journal = {The Review of Financial Studies}, year = {1993}, volume = {6}, number = {2}, pages = {327--343},
  doi     = {10.1093/rfs/6.2.327}
}
@article{bates1996jumps,
  author  = {Bates, David S.},
  title   = {Jumps and Stochastic Volatility: Exchange Rate Processes Implicit in {Deutsche Mark} Options},
  journal = {The Review of Financial Studies}, year = {1996}, volume = {9}, number = {1}, pages = {69--107},
  doi     = {10.1093/rfs/9.1.69}
}
@article{fang2008novel,
  author  = {Fang, F. and Oosterlee, C. W.},
  title   = {A Novel Pricing Method for {European} Options Based on {Fourier}-Cosine Series Expansions},
  journal = {SIAM Journal on Scientific Computing}, year = {2008}, volume = {31}, number = {2}, pages = {826--848},
  doi     = {10.1137/080718061}
}
@article{carr1999option,
  author  = {Carr, Peter and Madan, Dilip},
  title   = {Option Valuation Using the Fast {Fourier} Transform},
  journal = {The Journal of Computational Finance}, year = {1999}, volume = {2}, number = {4}, pages = {61--73},
  doi     = {10.21314/JCF.1999.043}
}
@misc{lewis2001simple,
  author = {Lewis, Alan L.},
  title  = {A Simple Option Formula for General Jump-Diffusion and Other Exponential {L{\'e}vy} Processes},
  year   = {2001}, doi = {10.2139/ssrn.282110}
}
@article{jackel2015lets,
  author  = {J{\"a}ckel, Peter},
  title   = {Let's Be Rational},
  journal = {Wilmott}, year = {2015}, volume = {2015}, number = {75}, pages = {40--53},
  doi     = {10.1002/wilm.10395}
}
@article{bayer2016pricing,
  author  = {Bayer, Christian and Friz, Peter and Gatheral, Jim},
  title   = {Pricing under Rough Volatility},
  journal = {Quantitative Finance}, year = {2016}, volume = {16}, number = {6}, pages = {887--904},
  doi     = {10.1080/14697688.2015.1099717}
}
@article{eleuch2019characteristic,
  author  = {El Euch, Omar and Rosenbaum, Mathieu},
  title   = {The Characteristic Function of Rough {Heston} Models},
  journal = {Mathematical Finance}, year = {2019}, volume = {29}, number = {1}, pages = {3--38},
  doi     = {10.1111/mafi.12173}
}
@article{carr2007self,
  author  = {Carr, Peter and Geman, H{\'e}lyette and Madan, Dilip B. and Yor, Marc},
  title   = {Self-Decomposability and Option Pricing},
  journal = {Mathematical Finance}, year = {2007}, volume = {17}, number = {1}, pages = {31--57},
  doi     = {10.1111/j.1467-9965.2007.00293.x}
}
@article{sato1991self,
  author  = {Sato, Ken-iti},
  title   = {Self-Similar Processes with Independent Increments},
  journal = {Probability Theory and Related Fields}, year = {1991}, volume = {89}, number = {3}, pages = {285--300},
  doi     = {10.1007/BF01198788}
}
@book{sato1999levy,
  author    = {Sato, Ken-iti},
  title     = {L{\'e}vy Processes and Infinitely Divisible Distributions},
  publisher = {Cambridge University Press}, year = {1999},
  note      = {No DOI. Publisher and year from memory, NOT VERIFIED against a primary record}
}
@article{mijatovic2013continuously,
  author  = {Mijatovi{\'c}, Aleksandar and Pistorius, Martijn},
  title   = {Continuously Monitored Barrier Options under {Markov} Processes},
  journal = {Mathematical Finance}, year = {2013}, volume = {23}, number = {1}, pages = {1--38},
  doi     = {10.1111/j.1467-9965.2011.00486.x}
}
```
