"""Numerical verification of every proposition stated in the manuscript.

Run with: python test_theory.py
Each check prints PASS or FAIL with the worst observed error; any FAIL exits non-zero.
"""
import json
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

import lattice as L

rng = np.random.default_rng(20261101)
report, failed = {}, False


def check(name, value, limit):
    global failed
    ok = bool(value <= limit)
    failed = failed or not ok
    report[name] = {"worst": float(value), "limit": limit, "pass": ok}
    print(f"{'PASS' if ok else 'FAIL'}  {name}: worst={value:.3e} limit={limit:.1e}")


x = L.sinh_lattice(xmin=0.5, xmax=1.8, n=41, density=0.2)
M = 5
n_int = len(x) - 2


def random_theta(n, scale, centre=-3.5):
    """Common level plus node noise; large scales are deliberately hostile."""
    base = rng.normal(centre, 0.5, (n, 1, 1))
    rough = rng.normal(0.0, scale, (n, M, n_int))
    return base + rough


# Theorem 1(a): every theta decodes into the polytope.
theta = np.concatenate([random_theta(400, s) for s in (0.1, 1.0, 3.0, 6.0)])
u = L.decode_time_value(theta, x)
c = u + L.payoff(x)
worst = max(L.arbitrage_violations(s, x)[1] for s in c)
check("T1a max static-arbitrage violation over random theta", worst, 1e-12)
check("T1a share outside the open polytope", 1.0 - L.in_open_polytope(u, x).mean(), 0.0)

# Theorem 1(b): encode inverts decode.
theta_ok = np.concatenate([random_theta(400, s) for s in (0.1, 1.0, 3.0)])
back = L.encode_time_value(L.decode_time_value(theta_ok, x), x)
check("T1b round trip theta -> u -> theta", np.abs(back - theta_ok).max(), 1e-6)


# Theorem 1(c): surjectivity. Surfaces built independently of the recursion
# (lognormal mixtures with increasing total variance) must be recovered.
def black_mixture(xg, n):
    out = []
    for _ in range(n):
        w = np.sort(rng.uniform(0.002, 0.06, M))
        lam = rng.uniform(0.2, 0.8)
        v = rng.uniform(1.2, 2.5)
        rows = [np.zeros_like(xg)]
        for wj in w:
            rows.append(lam * L.black_time_value(xg, wj) + (1 - lam) * L.black_time_value(xg, v * wj))
        s = np.array(rows)
        s[:, 0] = 0.0
        s[:, -1] = 0.0
        out.append(s)
    return np.array(out)


x_wide = L.sinh_lattice(xmin=0.3, xmax=3.0, n=31, density=0.2)
mix = black_mixture(x_wide, 300)
mask = L.in_open_polytope(mix, x_wide)
print("      independent surfaces inside the open polytope:", int(mask.sum()), "of 300")
recon = L.decode_time_value(L.encode_time_value(mix[mask], x_wide), x_wide)
check("T1c decode(encode(u)) = u on independent surfaces", np.abs(recon - mix[mask]).max(), 1e-11)
check("T1c share of mixtures not testable", 1.0 - mask.mean(), 0.1)
report["T1c tested surfaces"] = int(mask.sum())

# Lemma 1: kernels are stochastic, martingale, and propagate the measure.
th = random_theta(1, 1.0)[0]
c0 = L.decode(th, x)
worst_stoch = worst_mart = worst_prop = worst_mean = worst_neg = 0.0
for j in range(M):
    P = L.kernels(th[j], x)
    worst_neg = max(worst_neg, max(0.0, -P.min()))
    worst_stoch = max(worst_stoch, np.abs(P.sum(1) - 1).max())
    worst_mart = max(worst_mart, np.abs(P @ x - x).max())
    mu_prev = L.lattice_measure(c0[j], x)
    mu_next = L.lattice_measure(c0[j + 1], x)
    worst_prop = max(worst_prop, np.abs(mu_prev @ P - mu_next).max())
    worst_mean = max(worst_mean, abs(mu_next @ x - 1.0), abs(mu_next.sum() - 1.0))
check("L1 kernel non-negativity", worst_neg, 1e-11)
check("L1 kernel rows sum to one", worst_stoch, 1e-10)
check("L1 kernel preserves x (martingale)", worst_mart, 1e-10)
check("L1 mu_j = mu_{j-1} P_j", worst_prop, 1e-9)
check("L1 total mass and mean equal one", worst_mean, 1e-9)

# Theorem 1(d): the piecewise bilinear extension is arbitrage-free on a fine grid.
fine_x = np.linspace(x[0], x[-1], 2001)
tfrac = np.linspace(0, 1, 7)
slices = []
for j in range(M):
    for t in tfrac[:-1]:
        slices.append((1 - t) * np.interp(fine_x, x, c0[j]) + t * np.interp(fine_x, x, c0[j + 1]))
slices.append(np.interp(fine_x, x, c0[M]))
slices = np.array(slices)
slope = np.diff(slices, axis=1) / np.diff(fine_x)
check("T1d continuum convexity", max(0.0, -np.diff(slope, axis=1).min()), 1e-10)
check("T1d continuum calendar", max(0.0, -np.diff(slices, axis=0).min()), 1e-11)
check("T1d slope bounds", max(0.0, slope.max(), -1 - slope.min()), 1e-9)

# Proposition 2: closed-form log determinant against dense numerical Jacobian.
x_small = L.sinh_lattice(xmin=0.5, xmax=1.8, n=9, density=0.3)
th_small = rng.normal(-3.0, 0.5, (2, 7))
Jn = np.zeros((14, 14))
eps = 1e-6
for k in range(14):
    d = np.zeros(14)
    d[k] = eps
    up = L.decode(th_small + d.reshape(2, 7), x_small)[1:, 1:-1].ravel()
    dn = L.decode(th_small - d.reshape(2, 7), x_small)[1:, 1:-1].ravel()
    Jn[:, k] = (up - dn) / (2 * eps)
num = np.linalg.slogdet(Jn)[1]
check("P2 closed-form log det vs numerical", abs(num - L.log_abs_det_jacobian(th_small, x_small)), 1e-5)

# Proposition 3: the decoder is order preserving.
check("P3 every Jacobian entry is non-negative", max(0.0, -Jn.min()), 1e-7)
worst_order = 0.0
for _ in range(2000):
    t1 = rng.normal(-3.5, 1.0, (M, n_int))
    t2 = t1 + np.abs(rng.normal(0.0, 1.0, (M, n_int))) * rng.integers(0, 2, (M, n_int))
    worst_order = max(worst_order, -(L.decode_time_value(t2, x) - L.decode_time_value(t1, x)).min())
check("P3 theta1 <= theta2 implies c1 <= c2", max(0.0, worst_order), 1e-13)

# Corollary: a theta box decodes inside the box between its decoded corners.
worst_box = 0.0
for _ in range(500):
    mid = rng.normal(-3.5, 0.7, (M, n_int))
    rad = rng.uniform(0.01, 1.0, (M, n_int))
    lo, hi = L.decode(mid - rad, x), L.decode(mid + rad, x)
    for _ in range(10):
        c_in = L.decode(mid + rad * rng.uniform(-1, 1, (M, n_int)), x)
        worst_box = max(worst_box, (lo - c_in).max(), (c_in - hi).max())
check("P3 envelope contains every surface decoded from the box", max(0.0, worst_box), 1e-13)

# Theorem 3: LP duality between distance and arbitrage profit, with distorted surfaces.
x3 = L.sinh_lattice(xmin=0.5, xmax=1.8, n=21, density=0.25)
M3 = 3
A3, b3, _ = L.constraint_matrix(x3, M3)
gaps, holder_ratio, limits = [], [], []
for _ in range(60):
    th3 = rng.normal(-4.0, 0.6, (M3, len(x3) - 2))
    clean = L.decode(th3, x3)[1:].ravel()
    cv = clean + rng.normal(0, 10 ** rng.uniform(-5, -2.5), clean.size)
    w = rng.uniform(0.5, 2.0, cv.size)
    primal, proj, dual, lam = L.arbitrage_capacity(cv, A3, b3, w, solve_dual=True)
    gaps.append(abs(primal - dual) / (1e-9 + 1e-6 * primal))
    limits.append(max(0.0, (np.abs(A3.T @ lam) - w).max()))
    for _ in range(20):
        book = rng.normal(0, 1, cv.size)
        lhs = abs(book @ (proj - cv))
        rhs = np.max(np.abs(book) / w) * primal
        holder_ratio.append(lhs / max(rhs, 1e-300))
check("T3 duality gap in units of (1e-9 + 1e-6 x primal)", max(gaps), 1.0)
check("T3 dual holdings respect limits", max(limits), 1e-8)
check("C4 repair bound exceeded by", max(0.0, max(holder_ratio) - 1.0), 1e-9)
report["C4 largest observed ratio"] = float(max(holder_ratio))

# Corollary: a quote within its spread box of a valid surface has rho <= 1.
vals = []
for _ in range(40):
    th3 = rng.normal(-4.0, 0.6, (M3, len(x3) - 2))
    clean = L.decode(th3, x3)[1:].ravel()
    s = rng.uniform(1e-4, 1e-3, clean.size)
    inside = clean + s * rng.uniform(-0.95, 0.95, clean.size)
    vals.append(L.spread_gap(inside, A3, b3, s))
check("C5 surface within box of a valid one has rho <= 1", max(max(vals) - 1.0, 0.0), 1e-8)

# Theorem 4: Pythagorean Wasserstein inequality for Euclidean repair, with exact assignment.
x4 = L.sinh_lattice(xmin=0.5, xmax=1.8, n=15, density=0.25)
M4 = 3
A4, b4, _ = L.constraint_matrix(x4, M4)


def w22(a, q):
    d = ((a[:, None] - q[None]) ** 2).sum(2)
    r, s = linear_sum_assignment(d)
    return d[r, s].mean()


worst_pyth, worst_lower, worst_l2 = -np.inf, -np.inf, -np.inf
for trial in range(8):
    n_s = 150
    Q = L.decode(rng.normal(-3.5, 0.5, (n_s, 1, 1)) + rng.normal(0, 0.3, (n_s, M4, 13)), x4)[:, 1:].reshape(n_s, -1)
    Pc = L.decode(rng.normal(-3.3, 0.5, (n_s, 1, 1)) + rng.normal(0, 0.3, (n_s, M4, 13)), x4)[:, 1:].reshape(n_s, -1)
    Pn = Pc + rng.normal(0, 10 ** rng.uniform(-4, -2.3), Pc.shape)
    proj = np.array([L.project_l2(p, A4, b4) for p in Pn])
    assert ((A4 @ proj.T).T - b4).min() > -1e-7
    dist2 = ((Pn - proj) ** 2).sum(1)
    w_before, w_after = w22(Pn, Q), w22(proj, Q)
    worst_pyth = max(worst_pyth, w_after + dist2.mean() - w_before)
    worst_lower = max(worst_lower, dist2.mean() - w_before)
    worst_l2 = max(worst_l2, w_after - w_before)
check("T4 W2^2(proj,Q) + E d^2 <= W2^2(P,Q)", max(0.0, worst_pyth), 1e-7)
check("T4 E d^2 lower-bounds W2^2(P,Q)", max(0.0, worst_lower), 1e-7)
check("T4 projection never increases W2", max(0.0, worst_l2), 1e-7)

# Complexity: time decode and log-det at two lattice sizes.
timing = {}
for nn, mm in ((61, 6), (121, 12)):
    xt = L.sinh_lattice(n=nn)
    tht = rng.normal(-5.0, 0.5, (1000, mm, nn - 2))
    t0 = time.perf_counter()
    L.decode(tht, xt)
    t1 = time.perf_counter()
    L.log_abs_det_jacobian(tht, xt)
    t2 = time.perf_counter()
    timing[f"{nn}x{mm}"] = {"decode_ms_per_surface": t1 - t0, "logdet_ms_per_surface": t2 - t1}
report["timing"] = timing
print(json.dumps(timing, indent=1))

with open("../results/theory_checks.json", "w") as f:
    json.dump(report, f, indent=1)
sys.exit(1 if failed else 0)
