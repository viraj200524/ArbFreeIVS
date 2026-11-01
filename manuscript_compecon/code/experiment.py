"""Illustrative experiment for the manuscript (Section 7).

Usage: python experiment.py ../results/spy_panel.npz ../results

Arms, all with the same encoder/decoder widths and latent size:
  G0, G10, G1000  VAE on log total variance at the lattice nodes, soft static-arbitrage
                  penalty with weight 0, 10, 1000 (mechanism M1).
  G0+R            G0 samples repaired by the weighted L1 projection (mechanism M2).
  C               VAE on the log-DLV chart theta (mechanism M3/M4 by construction).
Evaluation: arbitrage incidence, arbitrage capacity, spread-scaled gap, energy distance
to held-out surfaces, an option-book value check, the Hoelder repair bound, exact
held-out likelihood through the chart, and order-preserving price envelopes.
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import lattice as L

torch.set_num_threads(8)
SEEDS = (0, 1, 2)
N_GEN = 400
LATENT = 6
EPOCHS = 3000


def load(path):
    z = np.load(path, allow_pickle=True)
    dates = z["dates"].astype("datetime64[D]")
    return {k: z[k] for k in z.files} | {"dates": dates}


# --------------------------------------------------------------- torch helpers
def t_black_time_value(x, w):
    s = torch.sqrt(torch.clamp(w, min=1e-12))
    d1 = (-torch.log(x) + 0.5 * w) / s
    d2 = d1 - s
    nd = torch.special.ndtr
    put = x * nd(-d2) - nd(-d1)
    call = nd(d1) - x * nd(d2)
    return torch.where(x < 1.0, put, call)


class Penalty:
    """Hinge penalty on lattice butterflies and calendars of time values."""

    def __init__(self, x):
        a, g = L.stencil(x)
        self.a = torch.tensor(a)
        self.g = torch.tensor(g)
        self.spike = torch.tensor(L.payoff_second_difference(x))

    def __call__(self, u_int):  # (B, M, N-1) interior time values, boundaries zero
        z = torch.zeros(u_int.shape[:-1] + (1,), dtype=u_int.dtype)
        u = torch.cat([z, u_int, z], -1)
        bf = self.a * u[..., :-2] - (self.a + self.g) * u[..., 1:-1] + self.g * u[..., 2:] + self.spike
        cal = torch.diff(torch.cat([torch.zeros_like(u_int[:, :1]), u_int], 1), dim=1)
        return torch.relu(-bf).sum((1, 2)) + torch.relu(-cal).sum((1, 2))


class VAE(nn.Module):
    def __init__(self, dim, latent=LATENT, width=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, 2 * latent))
        self.dec = nn.Sequential(nn.Linear(latent, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, dim))
        self.latent = latent

    def forward(self, y):
        mu, logv = self.enc(y).chunk(2, -1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logv)
        kl = 0.5 * (mu ** 2 + logv.exp() - 1 - logv).sum(-1)
        return self.dec(z), kl

    def sample(self, n):
        return self.dec(torch.randn(n, self.latent, dtype=torch.float64))


def train_vae(y, seed, to_u=None, penalty=None, lam=0.0, beta=0.02):
    torch.manual_seed(seed)
    mean, std = y.mean(0), y.std(0) + 1e-8
    yt = torch.tensor((y - mean) / std)
    model = VAE(y.shape[1]).double()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    for _ in range(EPOCHS):
        rec, kl = model(yt)
        loss = ((rec - yt) ** 2).sum(-1).mean() + beta * kl.mean()
        if lam > 0:
            loss = loss + lam * penalty(to_u(rec * torch.tensor(std) + torch.tensor(mean))).mean() * 1e4
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model, mean, std


# ---------------------------------------------------------------- evaluation
def energy_distance(a, b):
    def mean_dist(p, q):
        return np.sqrt(((p[:, None] - q[None]) ** 2).sum(-1)).mean()
    return 2 * mean_dist(a, b) - mean_dist(a, a) - mean_dist(b, b)


def iv_features(u, x, tenors):
    """Implied vol on the liquid band |log x| <= 0.4, flattened, for distances."""
    band = np.abs(np.log(x)) <= 0.4
    w = L.implied_total_variance(u[..., band], x[band])
    return np.sqrt(w / tenors[:, None]).reshape(len(u), -1)


def book(x, tenors):
    """Fixed option book on the lattice: holdings per node, in forward units.

    Long an at-the-money straddle at every tenor, short 2 units of the 0.8-strike
    put at 3 months, long a 1.1/1.2 call spread at 1 year. Holdings are applied to
    time values; intrinsic parts are constant across scenarios and cancel.
    """
    q = np.zeros((len(tenors), len(x)))
    i_atm = L.atm_index(x)
    q[:, i_atm] += 2.0
    q[2, int(np.argmin(np.abs(x - 0.8)))] -= 2.0
    q[5, int(np.argmin(np.abs(x - 1.1)))] += 1.0
    q[5, int(np.argmin(np.abs(x - 1.2)))] -= 1.0
    return q


def evaluate(name, u_gen, ctx):
    x, tenors, A, b = ctx["x"], ctx["tenors"], ctx["A"], ctx["b"]
    M = len(tenors)
    c_gen = u_gen + L.payoff(x)
    full = np.concatenate([np.tile(L.payoff(x), (len(c_gen), 1, 1)), c_gen], 1)
    viol, cap, rho, moved, proj_u = [], [], [], [], []
    w = np.ones(M * len(x))
    s = ctx["half_profile"].ravel()
    for cg in full:
        n_v, _ = L.arbitrage_violations(cg, x, tol=1e-10)
        viol.append(n_v > 0)
        vec = cg[1:].ravel()
        if n_v > 0:
            val, pr = L.arbitrage_capacity(vec, A, b, w)
            cap.append(val)
            rho.append(L.spread_gap(vec, A, b, s))
            proj_u.append(pr.reshape(M, len(x)) - L.payoff(x))
        else:
            cap.append(0.0)
            rho.append(0.0)
            proj_u.append(cg[1:] - L.payoff(x))
    cap, rho, proj_u = np.array(cap), np.array(rho), np.array(proj_u)
    feats = iv_features(u_gen, x, tenors)
    ok = np.isfinite(feats).all(1)
    q = ctx["book"]
    pv_gen = (u_gen * q).sum((1, 2))
    pv_rep = (proj_u * q).sum((1, 2))
    bound = np.abs(q).max() * cap  # Hoelder bound with unit weights
    out = {
        "arm": name,
        "share_with_arbitrage": float(np.mean(viol)),
        "capacity_mean_bp": float(cap.mean() * 1e4),
        "capacity_p99_bp": float(np.quantile(cap, 0.99) * 1e4),
        "share_rho_gt_1": float(np.mean(rho > 1.0)),
        "rho_median_if_arb": float(np.median(rho[rho > 0])) if (rho > 0).any() else 0.0,
        "share_iv_undefined": float(1 - ok.mean()),
        "energy_vs_test": float(energy_distance(feats[ok], ctx["test_feats"])),
        "book_q01_gen": float(np.quantile(pv_gen, 0.01)),
        "book_q99_gen": float(np.quantile(pv_gen, 0.99)),
        "repair_pnl_max": float(np.abs(pv_rep - pv_gen).max()),
        "repair_bound_max": float(bound.max()),
        "repair_bound_holds": bool((np.abs(pv_rep - pv_gen) <= bound + 1e-12).all()),
    }
    return out, proj_u


def ppca_logpdf(train, test, k):
    """Probabilistic PCA (Tipping and Bishop 1999) fitted by closed form."""
    mu = train.mean(0)
    d = train.shape[1]
    cov = np.cov(train - mu, rowvar=False)
    ev, evec = np.linalg.eigh(cov)
    ev, evec = ev[::-1], evec[:, ::-1]
    s2 = ev[k:].mean()
    W = evec[:, :k] * np.sqrt(np.maximum(ev[:k] - s2, 1e-300))
    C = W @ W.T + s2 * np.eye(d)
    sign, logdet = np.linalg.slogdet(C)
    diff = test - mu
    sol = np.linalg.solve(C, diff.T).T
    return -0.5 * (d * np.log(2 * np.pi) + logdet + (diff * sol).sum(1))


def main(panel, outdir):
    D = load(panel)
    x, tenors = D["x"], D["tenors"]
    M = len(tenors)
    dates = D["dates"]
    split = np.datetime64("2022-01-01")
    tr, te = dates < split, dates >= split
    theta, u = D["theta"], D["u"]
    print("train", tr.sum(), "test", te.sum(), flush=True)

    summary = {
        "n_dates_raw": int(D["n_dates_raw"]), "n_dates_used": int(len(dates)),
        "n_train": int(tr.sum()), "n_test": int(te.sum()),
        "first_date": str(dates[0]), "last_date": str(dates[-1]),
        "svi_median_rel_error": float(np.median(D["fit"])),
        "projection_l1_median": float(np.median(D["moved"])),
        "projection_l1_p95": float(np.quantile(D["moved"], 0.95)),
        "lattice_nodes": int(len(x)), "tenors_days": (tenors * 365).round().tolist(),
    }
    A, b, _ = L.constraint_matrix(x, M)
    half = np.where(D["band"], D["half"], np.nan)
    half_profile = np.nanmedian(half[te], 0)
    half_profile = np.where(np.isfinite(half_profile), half_profile, np.nanmax(half_profile))
    ctx = {"x": x, "tenors": tenors, "A": A, "b": b, "half_profile": np.maximum(half_profile, 1e-6),
           "book": book(x, tenors)}
    ctx["test_feats"] = iv_features(u[te], x, tenors)
    ctx["test_feats"] = ctx["test_feats"][np.isfinite(ctx["test_feats"]).all(1)]

    # Raw market surfaces before projection: how much arbitrage do the data carry?
    raw_caps = []
    for ur in D["u_raw"]:
        cg = np.concatenate([L.payoff(x)[None], ur + L.payoff(x)], 0)
        n_v, _ = L.arbitrage_violations(cg, x, tol=1e-10)
        raw_caps.append(L.arbitrage_capacity(cg[1:].ravel(), A, b)[0] if n_v else 0.0)
    raw_caps = np.array(raw_caps)
    summary["raw_share_with_arbitrage"] = float((raw_caps > 0).mean())
    summary["raw_capacity_mean_bp"] = float(raw_caps.mean() * 1e4)

    # Test-set book distribution, for reference
    pv_test = (u[te] * ctx["book"]).sum((1, 2))
    summary["book_q01_test"] = float(np.quantile(pv_test, 0.01))
    summary["book_q99_test"] = float(np.quantile(pv_test, 0.99))

    x_int = torch.tensor(x[1:-1])
    tt = torch.tensor(tenors)[:, None]
    pen = Penalty(x)
    logw_tr = np.log(L.implied_total_variance(u[tr][:, :, 1:-1], x[1:-1])).reshape(tr.sum(), -1)

    def logw_to_u(y):
        return t_black_time_value(x_int, torch.exp(y.view(-1, M, len(x) - 2)))

    results, timings = [], {}
    for seed in SEEDS:
        rng_t = torch.Generator().manual_seed(100 + seed)
        for lam in (0.0, 10.0, 1000.0):
            t0 = time.perf_counter()
            mdl, mean, std = train_vae(logw_tr, seed, logw_to_u, pen, lam)
            timings[f"G{int(lam)}_train_s"] = time.perf_counter() - t0
            with torch.no_grad():
                torch.manual_seed(1000 + seed)
                y = mdl.sample(N_GEN).numpy() * std + mean
            ug = np.zeros((N_GEN, M, len(x)))
            ug[:, :, 1:-1] = L.black_time_value(x[1:-1], np.exp(y.reshape(N_GEN, M, -1)))
            r, proj = evaluate(f"G{int(lam)}", ug, ctx)
            r["seed"] = seed
            results.append(r)
            print(json.dumps(r), flush=True)
            if lam == 0.0:
                r2, _ = evaluate("G0+R", proj, ctx)
                r2["seed"] = seed
                r2["repair_l1_mean_bp"] = r["capacity_mean_bp"]
                results.append(r2)
                print(json.dumps(r2), flush=True)
        t0 = time.perf_counter()
        th_tr = theta[tr].reshape(tr.sum(), -1)
        mdl, mean, std = train_vae(th_tr, seed)
        timings["C_train_s"] = time.perf_counter() - t0
        with torch.no_grad():
            torch.manual_seed(1000 + seed)
            th = mdl.sample(N_GEN).numpy() * std + mean
        t0 = time.perf_counter()
        uc = L.decode_time_value(th.reshape(N_GEN, M, -1), x)[:, 1:]
        timings["C_decode_us_per_surface"] = (time.perf_counter() - t0) / N_GEN * 1e6
        r, _ = evaluate("C", uc, ctx)
        r["seed"] = seed
        results.append(r)
        print(json.dumps(r), flush=True)

    # Exact held-out likelihood in price coordinates (Proposition 2).
    dim = M * (len(x) - 2)
    lik = {}
    th_tr, th_te = theta[tr].reshape(tr.sum(), -1), theta[te].reshape(te.sum(), -1)
    c_tr = u[tr][:, :, 1:-1].reshape(tr.sum(), -1)
    c_te = u[te][:, :, 1:-1].reshape(te.sum(), -1)
    logdet_te = L.log_abs_det_jacobian(theta[te], x)
    logdet_tr = L.log_abs_det_jacobian(theta[tr], x)
    for k in (2, 4, 8, 16):
        chart_te = ppca_logpdf(th_tr, th_te, k) - logdet_te
        chart_tr = ppca_logpdf(th_tr, th_tr, k) - logdet_tr
        price_te = ppca_logpdf(c_tr, c_te, k)
        price_tr = ppca_logpdf(c_tr, c_tr, k)
        rng = np.random.default_rng(k)
        # share of the price-space Gaussian's mass that violates static arbitrage
        mu = c_tr.mean(0)
        cov = np.cov(c_tr - mu, rowvar=False)
        ev, evec = np.linalg.eigh(cov)
        ev, evec = ev[::-1], evec[:, ::-1]
        s2 = ev[k:].mean()
        draws = mu + (rng.normal(size=(2000, k)) * np.sqrt(np.maximum(ev[:k] - s2, 0))) @ evec[:, :k].T \
            + rng.normal(size=(2000, dim)) * np.sqrt(s2)
        dr = np.zeros((2000, M, len(x)))
        dr[:, :, 1:-1] = draws.reshape(2000, M, -1)
        inside = L.in_open_polytope(np.concatenate([np.zeros((2000, 1, len(x))), dr], 1), x)
        lik[k] = {"chart_test_nats_per_dim": float(chart_te.mean() / dim),
                  "price_test_nats_per_dim": float(price_te.mean() / dim),
                  "chart_train_nats_per_dim": float(chart_tr.mean() / dim),
                  "price_train_nats_per_dim": float(price_tr.mean() / dim),
                  "price_gaussian_mass_inside_polytope": float(inside.mean())}
    print(json.dumps(lik, indent=1), flush=True)

    # Order-preserving envelopes (Proposition 3): coordinatewise theta quantiles on a
    # trailing window decode to arbitrage-free lower/upper surfaces that contain the
    # decoded image of the whole box. Compare coverage of the next 20 trading days.
    env = {}
    idx_te = np.where(te)[0]
    for q in (0.05, 0.10):
        cover_chart, cover_iv, width_chart, width_iv = [], [], [], []
        for start in range(idx_te[0], len(dates) - 20, 20):
            hist = theta[start - 250:start]
            lo_t, hi_t = np.quantile(hist, q, 0), np.quantile(hist, 1 - q, 0)
            lo_u = L.decode_time_value(lo_t, x)[1:]
            hi_u = L.decode_time_value(hi_t, x)[1:]
            hist_u = u[start - 250:start]
            lo_i, hi_i = np.quantile(hist_u, q, 0), np.quantile(hist_u, 1 - q, 0)
            fut = u[start:start + 20]
            mask = np.zeros_like(lo_u, dtype=bool)
            mask[:, 1:-1] = True
            cover_chart.append(((fut >= lo_u - 1e-15) & (fut <= hi_u + 1e-15))[:, mask].mean())
            cover_iv.append(((fut >= lo_i) & (fut <= hi_i))[:, mask].mean())
            width_chart.append((hi_u - lo_u)[mask].mean())
            width_iv.append((hi_i - lo_i)[mask].mean())
        env[q] = {"coverage_chart_box": float(np.mean(cover_chart)),
                  "coverage_pointwise_price_quantiles": float(np.mean(cover_iv)),
                  "mean_width_chart_bp": float(np.mean(width_chart) * 1e4),
                  "mean_width_pointwise_bp": float(np.mean(width_iv) * 1e4),
                  "windows": len(cover_chart)}
    print(json.dumps(env, indent=1), flush=True)

    # Aggregate across seeds
    agg = {}
    for arm in ("G0", "G10", "G1000", "G0+R", "C"):
        rows = [r for r in results if r["arm"] == arm]
        keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
        agg[arm] = {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in keys}
        agg[arm]["repair_bound_holds_all"] = all(r["repair_bound_holds"] for r in rows)
    json.dump({"summary": summary, "per_seed": results, "aggregate": agg, "likelihood": lik,
               "envelopes": env, "timings": timings},
              open(f"{outdir}/experiment.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
