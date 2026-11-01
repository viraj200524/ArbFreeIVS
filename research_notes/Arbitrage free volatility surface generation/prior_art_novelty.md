# Prior art and defensible novelty for "Discrete Dupire coordinates" (Candidate A) and "Arbitrage capacity" (Candidate B)

Search date: 2026-11-01. Conventions used below:
- **Cited Findings** report what the source states, as read in the PDF text unless marked otherwise.
- **Inferences** are my own reasoning and are not attributable to any source.
- Passages marked "extraction garbled" came from `pdftotext`, where mathematical symbols were damaged. Check them against the PDF before quoting.

**Bottom line**
- **Candidate A:** claims (1), (2) and (4) are already published. They cannot be claimed as novel. The nearest work is Wiese et al. (2019, 2021), Wiese and Murray (2022), SANOS, DYSANOS and GROMM, all building on Buehler and Ryskin. Only the explicit log-determinant in claim (3), and a tidier formal statement of the chart, were not found in print.
- **Candidate B:** each ingredient exists. The repair LP is in Buehler-Ryskin and Cohen et al., the capped-position maximum-profit problem is in Neufeld-Sester, and the duality is textbook. I did not find them joined, or used as a score for generators. That application and interpretation is defensible; a new theorem is not.

---

## Who has used Andreasen-Huge / discrete local volatility lattices, and has anyone used them as a decoder or latent coordinate in ML or generative models?

### Takeaway
Yes, directly and since 2019. The J.P. Morgan and Oxford line (Wiese, Buehler and co-authors) uses discrete local volatilities (DLVs), built on the Andreasen-Huge implicit scheme, as the coordinate for GANs, autoencoder-plus-normalizing-flow simulators and hidden-state generative models. Wiese et al. (2021) use log-DLV specifically so that any decoder output is arbitrage-free.

### Cited Findings

**Origin of the lattice**
- Andreasen and Huge's method uses a non-standard variant of the fully implicit finite-difference scheme to fit option markets (abstract level only; the full text was not accessible) — [Risk.net listing](https://www.risk.net/derivatives/2029822/volatility-interpolation); [SSRN record DOI](https://doi.org/10.2139/ssrn.1694972).
- Buehler and Ryskin state their method extends Buehler (2006) "using the idea of Andreasen and Huge to utilize implicit FD operators to construct transition operators". They describe it as a "sparse" version of Dupire's local volatility — [Short v1.4, June 2017](https://www.quantitative-research.de/dl/Discrete%20Local%20Volatility%20-%20Short.pdf); [Extensive v2.401, Nov 2016](https://www.quantitative-research.de/dl/Discrete%20Local%20Volatility%20-%20Extensive.pdf).
- Buehler and Ryskin define Backward Local Volatility as a closed-form ratio of the calendar difference to one half of Gamma times dt. Their Theorem 3.3 states that a surface C meeting the linear constraints is arbitrage-free, with a marginal representation via the implicit operator. They add that "the most complex operation required is taking the inverse of a tri-band matrix" — same PDFs (extraction garbled in the formulas).
- Their Remark 4.1 states that on a constant grid the Andreasen-Huge boundaries "become absorbing and pile up probabilities". This is the same boundary assumption as Candidate A — [Extensive version](https://www.quantitative-research.de/dl/Discrete%20Local%20Volatility%20-%20Extensive.pdf).
- Their Remark 3.1 warns that positivity of forward theta on a time-inhomogeneous grid is not sufficient to exclude arbitrage — [Short version](https://www.quantitative-research.de/dl/Discrete%20Local%20Volatility%20-%20Short.pdf).

**DLVs as generative coordinates (the core threat to Candidate A)**
- **Wiese, Bai, Wood, Buehler (arXiv, 5 Nov 2019):** GAN option-market simulators. They transform prices to DLVs, "for which the absence of arbitrage corresponds to a simple requirement of positivity. In the absence of arbitrage, this mapping is bijective" — [arXiv:1911.01700](https://arxiv.org/abs/1911.01700).
- **Wiese et al. (arXiv, 13 Dec 2021):** forward-normalised strikes with intrinsic boundary values. They define the DLV in closed form from the calendar difference and the butterfly, and state "the mapping from the arbitrage-free surface C to the DLVs ... is bijective" — [arXiv:2112.06823](https://arxiv.org/abs/2112.06823).
- The same paper states: "The only requirement ... to ensure no static arbitrage in the reconstructed call prices ... is that the reconstructed DLVs are non-negative. We therefore preprocess DLVs to log-DLVs". It then trains a normalizing flow on the autoencoder's compressed state. The authors explicitly claim that learning "nonlinear and arbitrage-free representations ... by means of autoencoders and DLVs is novel" — [arXiv:2112.06823](https://arxiv.org/abs/2112.06823).
- **Wiese and Murray (arXiv, 28 Feb 2022):** "the mapping from non-negative DLVs to the call price grid is a bijective map" (the displayed domain extracts as R_{>0}^{mn}; extraction garbled), used with neural spline flows and a manifold-flow density — [arXiv:2202.13996](https://arxiv.org/abs/2202.13996).
- **SANOS (Buehler, Horvath, Kratsios, Limmer, Saqur; 14 Jan 2026, v4 22 May 2026):** proposes DLVs specifically for generative models, and says they have been "used to great effect" in simulators "albeit on discrete grids of strikes". It also says: "The only constraint on the discrete local volatilities is non-negativity, making them unique suitable for simulation and descriptive statistics" — [arXiv:2601.11209](https://arxiv.org/abs/2601.11209).
- **DYSANOS (Buehler, Horvath, Kratsios, Wiese; v4 15 Oct 2026):** states "any statistical generative model of Dupire's local volatility gives rise to a dynamic model of option surfaces which are by construction free of static arbitrage". It works with raw log-DLV coordinates, with squared DLV apparently capped as min(max, min + exp(u)) (extraction garbled). It says the Wiese simulators and Cohen et al. (2023) use "in essence" the Buehler-Ryskin representation — [arXiv:2608.12587](https://arxiv.org/abs/2608.12587). A search-index listing omitted Wiese as an author, but the v4 PDF lists him.
- DYSANOS also states that restricting to a discrete floating grid is a limitation, and that linear interpolation between grid prices "yields the most expensive possible arbitrage-free price for any option off the grid" — [arXiv:2608.12587](https://arxiv.org/abs/2608.12587).
- **GROMM (Wiese, Buehler, Horvath; v2 21 Oct 2026):** q^{j-1} = M^j q^j with M^j tridiagonal and an M-matrix. Densities are "uniquely determined ... for any given initial density" and non-negative squared DLV surface. It works in log squared-DLV and credits Andreasen-Huge and Buehler-Ryskin — [arXiv:2610.16732](https://arxiv.org/abs/2610.16732).
- **Continuous analogue (Noguer i Alonso, 4 Aug 2026):** Theorem 13.1 composes a conditional flow with a = exp(u) and the inverse Dupire map, producing "a statically arbitrage-free price surface for every latent draw and every parameter value" — [arXiv:2608.05198](https://arxiv.org/abs/2608.05198).
- Carmona and Nadtochiy (2012) are credited in DYSANOS for the "code book" concept. I read this only through DYSANOS and did not inspect the original — [arXiv:2608.12587](https://arxiv.org/abs/2608.12587).

**Named items with no DLV-coordinate usage found (abstract or snippet level unless noted)**
- Deep Local Volatility uses hard shape constraints or soft penalties on neural networks, with a Dupire penalty — [Chataigner, Crépey, Dixon 2020](https://doi.org/10.3390/risks8030082). Follow-up: [Chataigner et al. 2021](https://doi.org/10.1137/20M1381538).
- Zheng, Yang and Chen use a smile-shaped activation with no-arbitrage conditions on an IV network. Note the author list is Zheng, Yang, Chen — [KDD 2021](https://doi.org/10.1145/3447548.3467115).
- Ackerer et al. use soft penalties — [arXiv:1906.05065](https://arxiv.org/abs/1906.05065).
- Zhang's Proof-Carrying paper uses PCA-Smolyak, diffusion and c-EMOT certificates. Its abstract page has no DLV or arbitrage-metric content — [arXiv:2511.09175](https://arxiv.org/abs/2511.09175).
- Zhang's ARBITER is a neural operator with constrained decoders. Its abstract introduces metrics named NAS, CNAS and NI, whose definitions I did not read — [arXiv:2511.06451](https://arxiv.org/abs/2511.06451).
- Recent generators that do not use DLV coordinates: latent flow matching with penalties and 90.8% passing all tests — [Bajalica et al., arXiv:2608.00616](https://arxiv.org/abs/2608.00616); latent diffusion — [Buchegger and Gonon, arXiv:2608.22478](https://arxiv.org/abs/2608.22478); fine-tuning penalties — [Han et al., arXiv:2609.13402](https://arxiv.org/abs/2609.13402); residual refinement — [Hao and Ji, arXiv:2607.29220](https://arxiv.org/abs/2607.29220).
- Cohen, Reisinger and Wang's neural-SDE model uses a constrained factor polytope and is not itself a DLV parametrisation by my reading, although DYSANOS groups it with the discrete arbitrage-free simulators — [Applied Math Finance 2023](https://doi.org/10.1080/1350486X.2023.2257217).

### Inferences
- Candidate A's b_{j,i} = (c_{j,i} - c_{j-1,i})/(delta^2 c_j)_i equals one half of sigma^2 x^2 dtau in Wiese et al.'s notation. So theta = log b is log-DLV plus a known constant shift. "Discrete Dupire coordinates" is a renaming of existing log-DLV coordinates, and a referee in this area will see that immediately.
- Using a fully uncompressed (N-1)M-dimensional coordinate, rather than compressed DLVs, is a modelling choice inside the same framework, not a new idea.
- Lattice-only surfaces already sit behind the frontier described by SANOS, DYSANOS and GROMM, which target smooth surfaces off-grid.
- I found no paper running specifically a VAE, DDPM or flow-matching model directly on log-DLV. This is a small gap, because DYSANOS's "any statistical generative model" sentence (for continuous local volatility) and SANOS's recommendation pre-empt the generality claim.

### Gaps
- Andreasen-Huge full text was not accessible, so details are through Buehler-Ryskin and SANOS.
- Not inspected for content: Lipton-Sepp "Filling the gaps", Antonov et al., Itkin's books. "Birth-death chain and neural IVS" and "chain of martingale kernels" returned no separate neural source. By my reading the tridiagonal operators of Buehler-Ryskin, SANOS Theorem 3.4 and GROMM are exactly such chains.
- Two papers citing Andreasen-Huge appeared in Semantic Scholar but could not be located for reading: "Dimension-Reduced Modeling for Local Volatility Surface via Unsupervised Learning" (2024) and "Bias-reduced nonparametric local volatility" (2026). **Read the first manually before submitting**; its title suggests a latent local-volatility representation.

---

## Has anyone proved a bijection or diffeomorphism between the non-negative local-variance lattice and the discrete arbitrage-free call-price set, or built a flow with exact likelihood on it?

### Takeaway
Bijectivity and the closed-form inverse are published, though the sources I read mostly assert it or prove it as separate constructive directions. I did not find it stated as a smooth diffeomorphism onto the polytope interior. I did not find the closed-form O(NM) log-determinant of the DLV-to-price map written out; Noguer (2026) says that term is needed, and Wiese and Murray write it only abstractly for a compressed decoder.

### Cited Findings

**Verdict per Candidate A claim**

| Claim | Status | Nearest source |
|---|---|---|
| (1) Bijection and closed-form inverse | Published as a statement and as a constructive formula. Smooth or diffeomorphism form not found. | Buehler-Ryskin Thm 3.3 and eq. 11; Wiese 2019, 2021; Wiese-Murray 2022; SANOS Thm 3.4 and 3.7; GROMM eq. 2 |
| (2) Any generative model gives exactly zero static arbitrage | Published | Wiese 2021; SANOS; DYSANOS; Noguer Thm 13.1 |
| (3) Closed-form O(NM) log-determinant | Formula not found; need for it stated | Wiese-Murray eq. 2; Noguer §13.1 |
| (4) Closed-form inverse replaces heavy calibration | Published in substance, and needs an LP step first | Buehler-Ryskin ("Every step is explicit"); SANOS Thm 3.7 |

**Supporting statements**
- SANOS Theorem 3.4: for non-negative DLVs, the inverse of a tri-band matrix gives a martingale transition operator. SANOS Theorem 3.7: for arbitrage-free discrete call prices, the implied DLVs defined with the convention "0/0 := 0" give an operator that reproduces the input calls — [arXiv:2601.11209](https://arxiv.org/abs/2601.11209).
- Buehler and Ryskin: "Every step is explicit: finding a globally best fit uses the simplest of all optimization techniques: linear programming. Once done, assuming a market is arbitrage-free, one may construct the transition operators ... using just simple matrix operations", in "stark contrast to numerically heavy calibration schemes" — [Short version](https://www.quantitative-research.de/dl/Discrete%20Local%20Volatility%20-%20Short.pdf).
- Wiese and Murray write the manifold-flow density with f = det(J^T J)^{-1/2} (J the Jacobian of the decoder map), and then note the change of measure coincides on the reduced space. In the sections I read, no explicit evaluation of J appears — [arXiv:2202.13996](https://arxiv.org/abs/2202.13996).
- Noguer: "A likelihood assigned directly to the resulting price grid must also include the Jacobian of the discrete parabolic solution map; omitting it changes the statistical model." The theorem gives exact likelihood in local-variance coordinates only, and the excerpted section gives no such Jacobian — [arXiv:2608.05198](https://arxiv.org/abs/2608.05198).
- Noguer also proves a second competing chart: a stick-breaking flow that is a diffeomorphism onto the relative interior of a convex hull of arbitrage-free anchor surfaces, with a closed-form volume factor. So exact likelihood on a subset of the price polytope is already published — [arXiv:2608.05198](https://arxiv.org/abs/2608.05198).
- Noguer on the log chart: "positivity can be coordinatized away, but only by placing the boundary at infinite log-distance" — [arXiv:2608.05198](https://arxiv.org/abs/2608.05198).
- Yang and Hospedales build a normalizing flow for the risk-neutral density that meets static no-arbitrage by design. It is a density model, not a lattice chart — [UAI 2023, PMLR 216](https://proceedings.mlr.press/v216/yang23b/yang23b.pdf).
- Buehler (2006), "Expensive Martingales", is the earlier LP and transition-kernel work that Buehler-Ryskin extend (content read only through that citation) — [Quantitative Finance](https://doi.org/10.1080/14697680600668071).

### Inferences

**Independent numerical check** (my own script, one seed, 9-node non-uniform-capable lattice, M=4, not a proof; `C:/Users/kavya/AppData/Local/Temp/claude/c--Users-kavya-Downloads-VJTI-fyp/b68a8671-eb1e-4780-902b-cf591d862326/scratchpad/priorart/check.py`):
- Round-trip theta to c to theta error was 1.4e-13, and all butterflies and calendars were strictly positive.
- A convex mix of two feasible surfaces was reproduced to 1e-16 after inversion, which is consistent with surjectivity onto the interior.
- My derived formula matched finite differences (-164.347359 for both):

  log|det dc/dtheta| = sum_j [ sum_i theta_{j,i} + sum_i log (delta^2 c_j)_i - log det (I - D_j delta^2)_interior ]

  The Jacobian is block lower-triangular in j, and each diagonal block needs one tridiagonal determinant, which gives O(NM). This is an elementary implicit-function calculation, so any novelty is modest.

**Mathematical limits on Candidate A**
- **Strict interior is required.** On the closed non-negative orthant the map is not injective. With b_1 = 0 at the ATM node, changing all other b_1 by up to 0.49 left c_1 unchanged to 5.6e-17, because intrinsic c_0 has zero butterfly away from ATM. This is why SANOS needs the 0/0 := 0 convention. Do not present this as correcting Wiese-Murray, since their displayed domain appears to be strictly positive.
- **"No restriction of expressiveness" is conditional.** It holds only on the polytope with c_{j,0} = 1 - x_0 and c_{j,N} = 0, a fixed forward-moneyness grid and intrinsic c_0. Surfaces with mass outside [x_0, x_N] are not representable.
- **Claim (4) is overstated.** Market quotes generally lie on or outside the polytope, as Cohen et al. document arbitrage in historical data. Inverting them needs LP repair first, and zero wing prices produce 0/0 cells. The closed-form inverse therefore removes non-convex optimisation only after that LP step.
- **"Exactly zero static arbitrage" applies on the lattice** and up to floating point. Off-grid pricing needs an interpolation, per DYSANOS.

### Gaps
- I did not read every page of the SANOS, DYSANOS, GROMM or Noguer proofs. A log-determinant could appear in an appendix; keyword searches for "Jacobian", "log-det" and "normalizing" found none in DYSANOS or in the GROMM hits reviewed (GROMM output was limited to the first 36 matches).
- I could not verify the "bijection" assertion's proof in Wiese et al.; they cite Buehler-Ryskin rather than proving it.
- Searches for "arbitrage-free normalizing flow", "flow on polytope option" and "convex order chain parametrisation" surfaced no separate work beyond the above.

---

## Has anyone used LP duality between the L1 distance to the arbitrage polytope and the arbitrage portfolio profit?

### Takeaway
I did not find this identity stated for option surfaces. Every part of it exists, however, and the duality is a textbook fact. The closest analogue is in prediction markets, where maximum guaranteed profit equals a Bregman distance to the no-arbitrage polytope. I found no paper using the LP value as a generator evaluation score.

### Cited Findings

**The primal already exists**
- Buehler and Ryskin find a globally closest arbitrage-free surface and state "The L1 version is an efficient linear program". They favour a "weighting inversely proportional to the bid/ask spread" — [Extensive version](https://www.quantitative-research.de/dl/Discrete%20Local%20Volatility%20-%20Extensive.pdf).
- Cohen, Reisinger and Wang write the static constraints as Ac >= b and minimise the l1 norm of perturbations as an LP, plus an l1-BA objective using bid and ask as soft bounds. Propositions 1-2 connect the constraints to test strategies, citing Cousot — [arXiv:2008.09454](https://arxiv.org/abs/2008.09454); [Applied Math Finance 27(5)](https://doi.org/10.1080/1350486X.2020.1846573).
- Cohen et al. on executability: if the l1-BA repair moves a price outside its bid-ask bounds, "then there must exist executable arbitrages", and they derive the portfolio from a violated inequality. This is close to one direction of the rho<=1 claim. In the arXiv text, a keyword search found no use of "dual", and "profit" appears only in the immediate-profit portfolio argument, not as an LP value identity — [arXiv:2008.09454](https://arxiv.org/abs/2008.09454).
- In the Extensive Buehler-Ryskin text, keyword search found no "profit", and "duality" refers only to forward and backward FD schemes — [Extensive version](https://www.quantitative-research.de/dl/Discrete%20Local%20Volatility%20-%20Extensive.pdf).

**Maximum profit under position limits already exists, without the L1 link**
- **Neufeld and Sester (2024)** cap "the maximal amount of shares of options one can buy or sell" by H, price strategies at bid and ask, and focus "on maximizing the profit if arbitrage exists", with H = 1 in experiments. They cite Cohen et al. separately as a minimal l1 change approach. The passages I read draw no duality between the two — [arXiv:2306.16422](https://arxiv.org/abs/2306.16422); [Appl. Math. Optim. 90(2)](https://doi.org/10.1007/s00245-024-10184-9).
- **Neufeld, Papapantoleon and Xiang (2023)** give an FTAP and superhedging duality with bid-ask, and algorithms that "detect arbitrage opportunities and identify the corresponding arbitrage strategies". Their "no-arbitrage gap" means the width of price bounds, not distance from the polytope — [arXiv:2006.14288](https://arxiv.org/abs/2006.14288); [Management Science](https://doi.org/10.1287/mnsc.2022.4456).

**Closest conceptual precedents (distance equals profit)**
- **Kroer, Dudík, Lahaie, Balakrishnan (2016)**, Proposition 2.4, described as a "standard result": "the guaranteed profit of any trader is at most D(mu*||theta) where mu* is the Bregman projection" on the marginal polytope, and it is achieved by the projecting trade — [arXiv:1606.02825](https://arxiv.org/abs/1606.02825); framework attributed there to [Abernethy et al.](https://doi.org/10.1145/2465769.2465777). **Must cite.**
- **Hansen-Jagannathan distances** are described as "the maximum pricing error on all static portfolios", with the second distance also imposing arbitrage-freeness — [Wang and Zhang, NY Fed Staff Report 265](https://www.newyorkfed.org/research/staff_reports/sr265.pdf); original [Hansen and Jagannathan 1997](https://doi.org/10.1111/j.1540-6261.1997.tb04813.x). A distance with a dual reading as worst pricing error over normalised portfolios has a long history in asset pricing.
- **Boyd and Vandenberghe**, §8.1.1-8.1.2: distance from a point to a convex set and its dual as a separating hyperplane, including general norms (Exercise 8.4 is referenced for non-Euclidean norms) — [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf). Possibly related: [Mangasarian 1999](https://doi.org/10.1016/S0167-6377(98)00049-2), on arbitrary-norm projection onto a plane (bibliography verified; content from my memory only, so read it before citing).

**Other distance or duality framings (search-digest level; not read in full)**
- Singh and Zhang formulate a minimal Wasserstein distance to classical no-arbitrage conditions. This is a distance-to-no-arbitrage idea, but on probability measures, not an L1 price distance with position limits — [arXiv:2004.09432](https://arxiv.org/abs/2004.09432).
- Bertsimas and Popescu use convex optimisation and duality to bound option prices — [Operations Research 2002](https://doi.org/10.1287/opre.50.2.358.424). Guo and Obłój was verified at bibliography level only — [Annals of Applied Probability 2019](https://doi.org/10.1214/19-AAP1481).

**Bid-ask consistency**
- Gerhold and Gülüm ask how large a bid-ask spread on the underlying must be to explain call prices. This is a spread-size threshold on the underlying rather than a scaling of option quotes — [arXiv:1608.05585](https://arxiv.org/abs/1608.05585).

**How generators are currently scored (the gap Candidate B would fill)**
- Cont and Vuletić define an arbitrage penalty as the sum of three positive-part terms in finite differences, zero if and only if no violations — [Oxford ORA preprint](https://ora.ox.ac.uk/objects/uuid:77eb224d-55b8-4b39-bd79-306f469a1159/files/s9306t071z); [Applied Math Finance](https://doi.org/10.1080/1350486X.2023.2277960).
- **Buchegger and Gonon** are nearest on spread scaling: "the required IV repair averages only 15% of the median half bid-ask spread". Their footnote calls this "a local proxy": for each violated constraint they compute the minimum RMS adjustment to the involved ordinary-IV values — [arXiv:2608.22478](https://arxiv.org/abs/2608.22478).
- Rodriguez Manzi's thesis uses violation rate times mean size as "expected severity" — [arXiv:2605.24031](https://arxiv.org/abs/2605.24031).
- Wang, Liu and Vuik use a scalar no-arbitrage margin per latent code — [arXiv:2609.00332](https://arxiv.org/abs/2609.00332). Han et al. report fewer and less severe violations — [arXiv:2609.13402](https://arxiv.org/abs/2609.13402).
- The LP is used for correction rather than scoring by Cohen et al. on simulated secondary factors — [arXiv:2202.07148](https://arxiv.org/abs/2202.07148) — and by Láza's thesis on neural IV surfaces — [Erasmus thesis](https://thesis.eur.nl/pub/72884/JakubLaza_MScThesis_final3.pdf).
- Kratsios and Hyndman's "arbitrage-regularization" title is relevant to penalty-style correction, but I checked only its bibliography — [Risks 2020](https://doi.org/10.3390/risks8020040).

### Inferences

**The identity holds and is elementary.** min sum w_i|d_i| s.t. A(c+d) >= b has dual max y'(b - Ac) s.t. y >= 0, |A'y| <= w componentwise.
- With q = A'y as the option position and w as position limits, the dual is the maximum locked-in profit, provided Ac >= b is necessary and sufficient on that grid (Cohen Prop. 2 and Cousot).
- My numeric check with a random perturbation gave primal 0.00635868, dual 0.00635868, max |q_i|/w_i = 1.0 (one seed; same script as above).

**The spread-scaled version.** min t s.t. |d_i| <= t s_i, A(c+d) >= b has dual max y'(b - Ac) s.t. y >= 0, sum s_i|q_i| <= 1. So rho > 1 holds exactly when some portfolio's mid-price profit exceeds its half-spread crossing cost. This requires s_i to be half-spreads about the mid, otherwise an asymmetric version is needed.

**Limitations a referee will raise**
- The capacity is identically zero for every hard-constrained generator (DLV, SANOS, Candidate A), so it discriminates only among soft-constrained models.
- Its value scales with grid size and depends on w, so it needs normalising for cross-paper comparison.
- L1 minimisers are non-unique. The Hölder bound holds for each minimiser, but it is one line and should not be presented as a contribution.
- Cash and forward legs in b are uncapped under the per-option limit.
- Profit computed at generated mids is not executable. It measures static arbitrage only, not the dynamic arbitrage that DYSANOS and GROMM test.

### Gaps
- Searches for "degree of arbitrage", "maximal arbitrage profit" and "arbitrage mispricing distance", plus the named Aurell, Herdegen and Lo leads, found nothing on point. I am not asserting that those authors have nothing relevant; I could not identify the works intended. Cont and Tankov, Cuchiero, and Davis-Hobson were not found to address this, at bibliography or citation level only.
- ARBITER's NAS and CNAS metrics were not read. **Check whether they coincide with a profit or distance measure.**
- Cohen et al. was read through sections 3-3.2 and by keyword on the arXiv version, not line by line, and not in the published version.
- Papers citing Cohen et al. not read: "Observation-Anchored Arbitrage Repair for Sparse Implied Volatility Surface Completion" (2026; not locatable) and "A Variational Autoencoder Approach to Conditional Generation of Possible Future Volatility Surfaces" (2025). **Read the first manually** since it may use repair magnitude as a metric.
- Citing chains: Semantic Scholar returned only 30 citations for Cohen, 54 for Andreasen-Huge's SSRN record, 29 for Wiese 2021 and 74 for Wiese 2019. I filtered these by title keywords, so coverage is partial. Google Scholar could not be queried directly, and paywalled Risk articles or bank notes could contain unseen prior art.

---

## What precise novelty statements remain defensible?

### Takeaway
Do not claim a novel coordinate system, bijection or arbitrage-free generator. Claim a formalisation, an explicit Jacobian (to our knowledge), and a new use and reading of a known LP value as a generator score, with full attribution.

### Cited Findings
- Attribution anchors for any such statement are [Buehler and Ryskin](https://www.quantitative-research.de/dl/Discrete%20Local%20Volatility%20-%20Extensive.pdf), [Wiese et al. 2021](https://arxiv.org/abs/2112.06823), [SANOS](https://arxiv.org/abs/2601.11209), [Noguer 2026](https://arxiv.org/abs/2608.05198), [Cohen et al. 2020](https://arxiv.org/abs/2008.09454), [Neufeld and Sester 2024](https://arxiv.org/abs/2306.16422) and [Kroer et al. 2016](https://arxiv.org/abs/1606.02825).

### Inferences

**Candidate A: suggested wording (all my drafting)**
- A1: "Following Buehler and Ryskin and the log-DLV simulators of Wiese et al., we state and prove that, on a fixed forward-moneyness lattice with absorbing boundaries, the log-DLV map is a smooth diffeomorphism from R^{(N-1)M} onto the interior of the discrete static-arbitrage polytope. Bijectivity is known; our contribution is the formal chart statement with its domain conditions."
- A2: "To the best of our knowledge, the explicit O(NM) log-determinant of the DLV-to-price map has not been written out in the works we reviewed, which yields exact likelihood on the polytope for full-rank flows. It is an elementary consequence of the block-triangular structure." This is the most defensible claim; it must be checked against the appendix gap above, and Noguer's simplex flow must be cited as an alternative.
- A3 (empirical, only if you actually run it): "We compare log-DLV coordinates against penalty-based implied-volatility generators for [named architectures] on [dataset]." The contribution is evidence, not a method.

**Candidate A: do not write**
- "novel coordinate system" or new name without noting it equals log-DLV
- "first" arbitrage-free-by-construction generator
- "replaces calibration" without stating the required LP repair
- "no restriction of expressiveness" without the boundary and grid conditions

**Candidate B: suggested wording**
- B1: "We use the optimal value of the weighted l1 repair LP (Buehler and Ryskin; Cohen et al.) as a distribution-level evaluation score for generators. By standard LP duality it equals the maximum static-arbitrage profit under per-option position limits, the problem studied in capped form by Neufeld and Sester, and it parallels the profit-distance identity known for prediction markets (Kroer et al.). To our knowledge this reading has not previously been used to evaluate implied volatility surface generators."
- B2: "We report a spread-normalised L-infinity version, for which rho <= 1 characterises arbitrage-free consistency with the quoted bid-ask box. This extends the executability observation of Cohen et al. and the local spread-relative proxy of Buchegger and Gonon to a global LP."
- B3: state the Hölder bound as a remark.

**Candidate B: do not write**
- "new theorem", "new metric of arbitrage" without attribution
- any claim of priority over the LP itself

**Paper-level caution:** because the project's manuscript is a survey, attributing DLV coordinates to these sources is also necessary for the survey's accuracy, separately from any novelty claim. If it currently omits Wiese et al. and SANOS from the taxonomy, a specialist referee would likely notice. (I did not read the `paper` or `output` folders, per instruction, so I do not know its current content.)

### Gaps
- Whether A2 and B1 survive depends on the manual checks flagged above and on any work appearing after this search date. The DLV area is moving very quickly, with GROMM v2 dated 21 Oct 2026, so re-run the search immediately before submission.

---

## What is the verified bibliography?

### Takeaway
Records below were verified through Crossref or the source PDF first page, unless flagged. Items in the unverified list must not be cited as they stand.

### Cited Findings

**Bibliographic conflicts and flags**
- **Andreasen and Huge pages conflict or are unverified:** Buehler-Ryskin cite "Risk March 2011"; SANOS cites "Risk, pages 86-89, 2011". My memory suggests pp. 76-79, but I could not confirm any page range because the Risk.net page did not load. Verify before citing. The SSRN DOI is verified via Crossref.
- **Cohen et al. 2020:** Crossref gives 27(5), 345-373, 2020. A search digest suggested other details (2021; 27(4), 288-316), which Crossref does not support.
- **Davis-Hobson:** Crossref's issued year is 2006, but volume 17(1) is conventionally cited as 2007.
- **Gerhold-Gülüm:** Crossref's issued year is 2019 (online), while [IDEAS](https://ideas.repec.org/a/bla/mathfi/v30y2020i2p377-402.html) lists v30, 2020.
- **Buehler-Ryskin:** self-hosted, not peer-reviewed in the versions found. Dates vary across citations (2015, 2016, 2017).
- **Venue unverified:** arXiv versions are verified, but venues for Wiese 2019, Wiese 2021, and Wiese-Murray 2022 are not (the last PDF is in a conference format). Ackerer's NeurIPS 2020 venue is from memory only.
- **VolGAN:** only the SSRN record was verified. Journal details, cited elsewhere as Vuletić and Cont 2024 or 2025, were not checked.
- **Cohen et al. "Estimating risks":** only arXiv and SSRN verified.
- **Bajalica et al. 2608.00616 author order conflicts:** the arXiv PDF layout reads Bajalica first and Buchegger-Gonon cite "Bajalica et al.", while DYSANOS cites it as Brooks, Bajalica, Liu, Ben Tahar. Check the arXiv listing.
- **Yang-Hospedales:** PMLR volume 216 inferred from the URL; pages unverified.
- **Wang-Zhang NY Fed report:** year not extracted, so it is omitted from the BibTeX.
- **Not verified at all, excluded from BibTeX:** Lipton and Sepp, "Filling the gaps" (Risk 2011); Antonov et al.; Carmona and Nadtochiy 2012 (seen only via citations); Cousot's journal version (SSRN record [10.2139/ssrn.1699003](https://doi.org/10.2139/ssrn.1699003) verified only); d'Aspremont and El Ghaoui's journal version (SSRN record [10.2139/ssrn.563443](https://doi.org/10.2139/ssrn.563443) verified only).

### Inferences
- None. The block below contains only fields I observed in Crossref or on source PDFs, except the Davis-Hobson year, which is flagged above. Where a field is missing, it was not verified.

### Gaps
- Author initials and diacritics should be normalised against publisher pages at final typesetting.

```bibtex
@misc{AndreasenHuge2010,
  author = {Andreasen, Jesper and Huge, Brian Norsk},
  title  = {Volatility Interpolation},
  year   = {2010},
  howpublished = {SSRN working paper; also Risk, March 2011 (pages unverified)},
  doi    = {10.2139/ssrn.1694972}
}
@unpublished{BuehlerRyskinShort,
  author = {Buehler, Hans and Ryskin, Evgeny},
  title  = {Discrete Local Volatility for Large Time Steps (Short Version)},
  note   = {Version 1.4, June 2017. Self-hosted},
  url    = {https://www.quantitative-research.de/dl/Discrete%20Local%20Volatility%20-%20Short.pdf}
}
@unpublished{BuehlerRyskinExtensive,
  author = {Buehler, Hans and Ryskin, Evgeny},
  title  = {Discrete Local Volatility for Large Time Steps (Extensive Version)},
  note   = {Version 2.401, January 2015 - November 2016. Self-hosted},
  url    = {https://www.quantitative-research.de/dl/Discrete%20Local%20Volatility%20-%20Extensive.pdf}
}
@article{Buehler2006,
  author  = {Buehler, Hans},
  title   = {Expensive Martingales},
  journal = {Quantitative Finance},
  volume  = {6}, number = {3}, pages = {207--218}, year = {2006},
  doi     = {10.1080/14697680600668071}
}
@misc{Wiese2019,
  author = {Wiese, Magnus and Bai, Lianjun and Wood, Ben and Buehler, Hans},
  title  = {Deep Hedging: Learning to Simulate Equity Option Markets},
  year   = {2019},
  eprint = {1911.01700}, archivePrefix = {arXiv}
}
@misc{Wiese2021,
  author = {Wiese, Magnus and Wood, Ben and Pachoud, Alexandre and Korn, Ralf and Buehler, Hans and Murray, Phillip and Bai, Lianjun},
  title  = {Multi-Asset Spot and Option Market Simulation},
  year   = {2021},
  eprint = {2112.06823}, archivePrefix = {arXiv}
}
@misc{WieseMurray2022,
  author = {Wiese, Magnus and Murray, Phillip},
  title  = {Risk-Neutral Market Simulation},
  year   = {2022},
  eprint = {2202.13996}, archivePrefix = {arXiv}
}
@misc{SANOS2026,
  author = {Buehler, Hans and Horvath, Blanka and Kratsios, Anastasis and Limmer, Yannick and Saqur, Raeid},
  title  = {{SANOS}: Smooth strictly Arbitrage-free Non-parametric Option Surfaces},
  year   = {2026},
  eprint = {2601.11209}, archivePrefix = {arXiv}
}
@misc{DYSANOS2026,
  author = {Buehler, Hans and Horvath, Blanka and Kratsios, Anastasis and Wiese, Magnus},
  title  = {{DYSANOS}: Generative Dynamic Smooth Arbitrage-free Non-parametric Option Surfaces},
  year   = {2026},
  eprint = {2608.12587}, archivePrefix = {arXiv}
}
@misc{GROMM2026,
  author = {Wiese, Magnus and Buehler, Hans and Horvath, Blanka},
  title  = {{GROMM}: Generative Risk-neutral Option Market Models},
  year   = {2026},
  eprint = {2610.16732}, archivePrefix = {arXiv}
}
@misc{Noguer2026,
  author = {Noguer i Alonso, Miquel},
  title  = {The Mathematics of Volatility Surfaces: Arbitrage Geometry, Local Volatility, Stochastic Fields, Neural Operators, Normalizing Flows, and Signatures},
  year   = {2026},
  eprint = {2608.05198}, archivePrefix = {arXiv}
}
@misc{ZhangProofCarrying2025,
  author = {Zhang, Jian'an},
  title  = {Proof-Carrying No-Arbitrage Surfaces: Constructive {PCA}-{S}molyak Meets Chain-Consistent Diffusion with c-{EMOT} Certificates},
  year   = {2025},
  eprint = {2511.09175}, archivePrefix = {arXiv}
}
@misc{ZhangARBITER2025,
  author = {Zhang, Jian'an},
  title  = {A Risk-Neutral Neural Operator for Arbitrage-Free {SPX}-{VIX} Term Structures},
  year   = {2025},
  eprint = {2511.06451}, archivePrefix = {arXiv}
}
@article{Cohen2020,
  author  = {Cohen, Samuel N. and Reisinger, Christoph and Wang, Sheng},
  title   = {Detecting and Repairing Arbitrage in Traded Option Prices},
  journal = {Applied Mathematical Finance},
  volume  = {27}, number = {5}, pages = {345--373}, year = {2020},
  doi     = {10.1080/1350486X.2020.1846573}
}
@article{Cohen2023,
  author  = {Cohen, Samuel N. and Reisinger, Christoph and Wang, Sheng},
  title   = {Arbitrage-Free Neural-{SDE} Market Models},
  journal = {Applied Mathematical Finance},
  volume  = {30}, number = {1}, pages = {1--46}, year = {2023},
  doi     = {10.1080/1350486X.2023.2257217}
}
@misc{CohenRisk2022,
  author = {Cohen, Samuel N. and Reisinger, Christoph and Wang, Sheng},
  title  = {Estimating Risks of Option Books Using Neural-{SDE} Market Models},
  year   = {2022},
  eprint = {2202.07148}, archivePrefix = {arXiv},
  doi    = {10.2139/ssrn.4035044}
}
@article{NeufeldSester2024,
  author  = {Neufeld, Ariel and Sester, Julian},
  title   = {Neural Networks Can Detect Model-Free Static Arbitrage Strategies},
  journal = {Applied Mathematics \& Optimization},
  volume  = {90}, number = {2}, year = {2024},
  doi     = {10.1007/s00245-024-10184-9}
}
@article{NeufeldSesterTIT2023,
  author  = {Neufeld, Ariel and Sester, Julian},
  title   = {A Deep Learning Approach to Data-Driven Model-Free Pricing and to Martingale Optimal Transport},
  journal = {IEEE Transactions on Information Theory},
  volume  = {69}, number = {5}, pages = {3172--3189}, year = {2023},
  doi     = {10.1109/TIT.2022.3229845}
}
@article{NeufeldPapapantoleonXiang2023,
  author  = {Neufeld, Ariel and Papapantoleon, Antonis and Xiang, Qikun},
  title   = {Model-Free Bounds for Multi-Asset Options Using Option-Implied Information and Their Exact Computation},
  journal = {Management Science},
  volume  = {69}, number = {4}, pages = {2051--2068}, year = {2023},
  doi     = {10.1287/mnsc.2022.4456}
}
@inproceedings{Kroer2016,
  author    = {Kroer, Christian and Dud{\'\i}k, Miroslav and Lahaie, S{\'e}bastien and Balakrishnan, Sivaraman},
  title     = {Arbitrage-Free Combinatorial Market Making via Integer Programming},
  booktitle = {Proceedings of the 2016 ACM Conference on Economics and Computation},
  pages     = {161--178}, year = {2016},
  doi       = {10.1145/2940716.2940767}
}
@article{Abernethy2013,
  author  = {Abernethy, Jacob and Chen, Yiling and Vaughan, Jennifer Wortman},
  title   = {Efficient Market Making via Convex Optimization, and a Connection to Online Learning},
  journal = {ACM Transactions on Economics and Computation},
  volume  = {1}, number = {2}, pages = {1--39}, year = {2013},
  doi     = {10.1145/2465769.2465777}
}
@article{HansenJagannathan1997,
  author  = {Hansen, Lars Peter and Jagannathan, Ravi},
  title   = {Assessing Specification Errors in Stochastic Discount Factor Models},
  journal = {The Journal of Finance},
  volume  = {52}, number = {2}, pages = {557--590}, year = {1997},
  doi     = {10.1111/j.1540-6261.1997.tb04813.x}
}
@book{BoydVandenberghe,
  author    = {Boyd, Stephen and Vandenberghe, Lieven},
  title     = {Convex Optimization},
  publisher = {Cambridge University Press},
  note      = {Sections 8.1.1--8.1.2},
  url       = {https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf}
}
@article{Mangasarian1999,
  author  = {Mangasarian, O. L.},
  title   = {Arbitrary-Norm Separating Plane},
  journal = {Operations Research Letters},
  volume  = {24}, number = {1-2}, pages = {15--23}, year = {1999},
  doi     = {10.1016/S0167-6377(98)00049-2}
}
@article{GerholdGulum2020,
  author  = {Gerhold, Stefan and G{\"u}l{\"u}m, Ismail Cetin},
  title   = {Consistency of Option Prices under Bid-Ask Spreads},
  journal = {Mathematical Finance},
  volume  = {30}, number = {2}, pages = {377--402}, year = {2020},
  doi     = {10.1111/mafi.12230}
}
@article{DavisHobson,
  author  = {Davis, Mark H. A. and Hobson, David G.},
  title   = {The Range of Traded Option Prices},
  journal = {Mathematical Finance},
  volume  = {17}, number = {1}, pages = {1--14}, year = {2007},
  doi     = {10.1111/j.1467-9965.2007.00291.x}
}
@article{BertsimasPopescu2002,
  author  = {Bertsimas, Dimitris and Popescu, Ioana},
  title   = {On the Relation Between Option and Stock Prices: A Convex Optimization Approach},
  journal = {Operations Research},
  volume  = {50}, number = {2}, pages = {358--374}, year = {2002},
  doi     = {10.1287/opre.50.2.358.424}
}
@article{GuoObloj2019,
  author  = {Guo, Gaoyue and Ob{\l}{\'o}j, Jan},
  title   = {Computational Methods for Martingale Optimal Transport Problems},
  journal = {The Annals of Applied Probability},
  volume  = {29}, number = {6}, pages = {3311--3347}, year = {2019},
  doi     = {10.1214/19-AAP1481}
}
@article{KratsiosHyndman2020,
  author  = {Kratsios, Anastasis and Hyndman, Cody},
  title   = {Deep Arbitrage-Free Learning in a Generalized {HJM} Framework via Arbitrage-Regularization},
  journal = {Risks},
  volume  = {8}, number = {2}, pages = {40}, year = {2020},
  doi     = {10.3390/risks8020040}
}
@article{Chataigner2020,
  author  = {Chataigner, Marc and Cr{\'e}pey, St{\'e}phane and Dixon, Matthew},
  title   = {Deep Local Volatility},
  journal = {Risks},
  volume  = {8}, number = {3}, pages = {82}, year = {2020},
  doi     = {10.3390/risks8030082}
}
@article{Chataigner2021,
  author  = {Chataigner, Marc and Cousin, Areski and Cr{\'e}pey, St{\'e}phane and Dixon, Matthew and Gueye, Djibril},
  title   = {Short Communication: Beyond Surrogate Modeling: Learning the Local Volatility via Shape Constraints},
  journal = {SIAM Journal on Financial Mathematics},
  volume  = {12}, number = {3}, pages = {SC58--SC69}, year = {2021},
  doi     = {10.1137/20M1381538}
}
@inproceedings{Zheng2021,
  author    = {Zheng, Yu and Yang, Yongxin and Chen, Bowei},
  title     = {Incorporating Prior Financial Domain Knowledge into Neural Networks for Implied Volatility Surface Prediction},
  booktitle = {Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery \& Data Mining},
  pages     = {3968--3975}, year = {2021},
  doi       = {10.1145/3447548.3467115}
}
@misc{Ackerer2019,
  author = {Ackerer, Damien and Tagasovska, Natasa and Vatter, Thibault},
  title  = {Deep Smoothing of the Implied Volatility Surface},
  year   = {2019},
  eprint = {1906.05065}, archivePrefix = {arXiv},
  doi    = {10.2139/ssrn.3402942}
}
@article{Ning2023,
  author  = {Ning, Brian (Xin) and Jaimungal, Sebastian and Zhang, Xiaorong and Bergeron, Maxime},
  title   = {Arbitrage-Free Implied Volatility Surface Generation with Variational Autoencoders},
  journal = {SIAM Journal on Financial Mathematics},
  volume  = {14}, number = {4}, pages = {1004--1027}, year = {2023},
  doi     = {10.1137/21M1443546}
}
@article{ContVuletic2023,
  author  = {Cont, Rama and Vuleti{\'c}, Milena},
  title   = {Simulation of Arbitrage-Free Implied Volatility Surfaces},
  journal = {Applied Mathematical Finance},
  volume  = {30}, number = {2}, pages = {94--121}, year = {2023},
  doi     = {10.1080/1350486X.2023.2277960}
}
@misc{VolGAN2023,
  author = {Vuleti{\'c}, Milena and Cont, Rama},
  title  = {{VolGAN}: A Generative Model for Arbitrage-Free Implied Volatility Surfaces},
  year   = {2023},
  doi    = {10.2139/ssrn.4617536}
}
@article{WangShaaPrivaultGuet2025,
  author  = {Wang, Zhe and Shaa, Ameir and Privault, Nicolas and Guet, Claude},
  title   = {Deep Self-Consistent Learning of Local Volatility},
  journal = {The Journal of Computational Finance},
  year    = {2025},
  doi     = {10.21314/JCF.2025.007}
}
@article{Bayer2025,
  author  = {Bayer, Christian and Horvath, Blanka and Muguruza, Aitor and Stemper, Benjamin and Tomas, Mehdi},
  title   = {On Deep Calibration of (Rough) Stochastic Volatility Models},
  journal = {The Journal of FinTech},
  volume  = {5}, number = {1}, year = {2025},
  doi     = {10.1142/S2705109925500051}
}
@article{ItkinLipton2018,
  author  = {Itkin, Andrey and Lipton, Alexander},
  title   = {Filling the Gaps Smoothly},
  journal = {Journal of Computational Science},
  volume  = {24}, pages = {195--208}, year = {2018},
  doi     = {10.1016/j.jocs.2017.02.003}
}
@misc{Bajalica2026,
  author = {Bajalica, Dusica and Brooks, Oscar and Ben Tahar, Imen and Liu, Yating},
  title  = {Latent Flow Matching for Arbitrage-Aware Implied Volatility Surface Generation},
  year   = {2026},
  eprint = {2608.00616}, archivePrefix = {arXiv},
  note   = {Author order as extracted from the PDF layout; check against the listing}
}
@misc{BucheggerGonon2026,
  author = {Buchegger, Dominik Manuel and Gonon, Lukas},
  title  = {Arbitrage-Aware Probabilistic Multi-Step Forecasting of Implied Volatility Surfaces: Joint Generation of Surface-Return Trajectories Using Latent Diffusion},
  year   = {2026},
  eprint = {2608.22478}, archivePrefix = {arXiv},
  note   = {PDF metadata lists ICAIF '26 as venue; title differs between arXiv versions}
}
@misc{Han2026,
  author = {Han, Yinbin and Zhang, Jack Yuxiang and Torres, Manuel and Acero, Fernando and Xu, Renyuan},
  title  = {Diffusion Models for Dynamic Volatility Surface Generation and Data-Driven Hedging},
  year   = {2026},
  eprint = {2609.13402}, archivePrefix = {arXiv}
}
@misc{HaoJi2026,
  author = {Hao, Lifeng and Ji, Shaolin},
  title  = {Decoupled Probabilistic Forecasting and Arbitrage-Aware Refinement of Implied Volatility Surfaces},
  year   = {2026},
  eprint = {2607.29220}, archivePrefix = {arXiv}
}
@misc{WangLiuVuik2026,
  author = {Wang, Jing and Liu, Shuaiqiang and Vuik, Cornelis},
  title  = {Latent-Space No-Arbitrage Geometry of Generative Models for Implied Volatility Surfaces},
  year   = {2026},
  eprint = {2609.00332}, archivePrefix = {arXiv}
}
@misc{RodriguezManzi2026,
  author = {Rodriguez Manzi, Pablo},
  title  = {Volatility Surface Reconstruction Using Deep Learning Under No-Arbitrage Constraints},
  year   = {2026},
  eprint = {2605.24031}, archivePrefix = {arXiv},
  note   = {Electronic Engineering Thesis, Universidad de Buenos Aires}
}
@mastersthesis{Laza,
  author = {L{\'a}za, Jakub},
  title  = {Correcting Static Arbitrage in Machine Learning-Derived Implied Volatility Surfaces},
  school = {Erasmus University Rotterdam},
  url    = {https://thesis.eur.nl/pub/72884/JakubLaza_MScThesis_final3.pdf},
  note   = {Year not verified}
}
@inproceedings{YangHospedales,
  author    = {Yang, Yongxin and Hospedales, Timothy M.},
  title     = {Mixture of Normalizing Flows for European Option Pricing},
  booktitle = {Proceedings of Machine Learning Research, vol. 216},
  url       = {https://proceedings.mlr.press/v216/yang23b/yang23b.pdf},
  note      = {Pages unverified; SSRN record 10.2139/ssrn.4187325}
}
@misc{SinghZhang2020,
  author = {Singh, Derek and Zhang, Shuzhong},
  title  = {Robust Arbitrage Conditions for Financial Markets},
  year   = {2020},
  eprint = {2004.09432}, archivePrefix = {arXiv},
  note   = {Year inferred from the arXiv identifier}
}
@article{AitSahaliaDuarte2003,
  author  = {A{\"\i}t-Sahalia, Yacine and Duarte, Jefferson},
  title   = {Nonparametric Option Pricing under Shape Restrictions},
  journal = {Journal of Econometrics},
  volume  = {116}, number = {1-2}, pages = {9--47}, year = {2003},
  doi     = {10.1016/S0304-4076(03)00102-7}
}
@article{Fengler2009,
  author  = {Fengler, Matthias R.},
  title   = {Arbitrage-Free Smoothing of the Implied Volatility Surface},
  journal = {Quantitative Finance},
  volume  = {9}, number = {4}, pages = {417--428}, year = {2009},
  doi     = {10.1080/14697680802595585}
}
@article{FenglerHin2015,
  author  = {Fengler, Matthias R. and Hin, Lin-Yee},
  title   = {Semi-Nonparametric Estimation of the Call-Option Price Surface under Strike and Time-to-Expiry No-Arbitrage Constraints},
  journal = {Journal of Econometrics},
  volume  = {184}, number = {2}, pages = {242--261}, year = {2015},
  doi     = {10.1016/j.jeconom.2014.09.003}
}
@article{CarrMadan2005,
  author  = {Carr, Peter and Madan, Dilip B.},
  title   = {A Note on Sufficient Conditions for No Arbitrage},
  journal = {Finance Research Letters},
  volume  = {2}, number = {3}, pages = {125--130}, year = {2005},
  doi     = {10.1016/j.frl.2005.04.005}
}
```
