"""Regime-switching characteristic functions and a batched, differentiable COS pricer (PyTorch).

Two model families share one engine. X_T = log(S_T / F_T) and a CTMC alpha_t with d states and a
piecewise-constant (per tenor segment) generator. By Feynman-Kac,

    E[exp(iuX_T)] = pi' * prod_s expm(Delta_s * (Q_s + diag(psi_s(u)))) * 1

where psi_{s,j} is the Levy exponent of X while alpha is in state j during segment s.

* MRSJ  (proposed) — Markov-modulated Merton jump diffusion. Every state's exponent is compensated,
  psi_j(-i) = 0, so E[e^{X_T} | alpha_0 = j] = 1 for every j and exp(X_t) is a true martingale in the
  joint filtration. Every parameter vector therefore decodes to a surface free of butterfly,
  call-spread AND calendar arbitrage. Skew comes from state-dependent jump intensity.
* NJZB  (Ning, Jaimungal, Zhang & Bergeron 2023, re-implemented) — regime-switching diffusion with
  state drifts mu_j and a per-maturity normalisation X_T - log E[e^{X_T}]. Each maturity slice is a
  valid distribution with mean one (so no butterfly / call-spread arbitrage), but exp(X_t) is not a
  martingale when mu_j varies across states, so calendar arbitrage is not excluded by construction.

Parameters are handled as unconstrained vectors u in R^D; `unpack` maps u -> admissible theta.
Every u is admissible, which is what lets a generative model work directly in u-space.
"""
import math
from dataclasses import dataclass

import torch
import torch.utils.checkpoint

CDT = torch.complex128
RDT = torch.float64


def _exp(x, lo=-12.0, hi=5.0):
    return torch.exp(torch.clamp(x, lo, hi))


@dataclass
class Spec:
    name: str
    n_states: int
    tenors: torch.Tensor          # (n_seg,) years, increasing; segment s = [tenors[s-1], tenors[s]]

    @property
    def n_seg(self):
        return len(self.tenors)


# ------------------------------------------------------------------------------ MRS-J

class MRSJ:
    """d=3 ordered states. Parameter blocks (unconstrained):
         pi logits (d-1) | birth-death rates (2(d-1)) | jump mean, log jump std (2)
         | log state intensities (d) | ordered state vols per segment (n_seg * d)
         | log segment jump-intensity multipliers (n_seg - 1)
    """

    def __init__(self, tenors, n_states=3):
        self.spec = Spec("MRSJ", n_states, torch.as_tensor(tenors, dtype=RDT))
        d, S = n_states, self.spec.n_seg
        self.blocks = dict(pi=d - 1, q=2 * (d - 1), jump=2, lam=d, sig=S * d, kap=S - 1)
        self.dim = sum(self.blocks.values())
        names = [f"pi_logit{j}" for j in range(1, d)]
        names += [f"q_up{j}{j+1}" for j in range(d - 1)] + [f"q_dn{j+1}{j}" for j in range(d - 1)]
        names += ["jump_mean", "jump_logstd"] + [f"log_lam{j}" for j in range(d)]
        names += [f"sig_s{s}_{j}" for s in range(S) for j in range(d)]
        names += [f"log_kap{s}" for s in range(1, S)]
        self.names = names

    def split(self, u):
        out, i = {}, 0
        for k, n in self.blocks.items():
            out[k] = u[..., i:i + n]
            i += n
        return out

    def unpack(self, u):
        """u (B, D) -> dict of admissible parameters."""
        d, S = self.spec.n_states, self.spec.n_seg
        b = self.split(u)
        B = u.shape[0]
        pi = torch.softmax(torch.cat([torch.zeros(B, 1, dtype=u.dtype, device=u.device), b["pi"]], -1), -1)
        rates = _exp(b["q"], -8, 6)
        up, dn = rates[:, :d - 1], rates[:, d - 1:]
        Q = torch.zeros(B, d, d, dtype=u.dtype, device=u.device)
        idx = torch.arange(d - 1, device=u.device)
        Q[:, idx, idx + 1] = up
        Q[:, idx + 1, idx] = dn
        Q = Q - torch.diag_embed(Q.sum(-1))
        mJ = 0.5 * torch.tanh(b["jump"][:, 0])
        sJ = _exp(b["jump"][:, 1], -6, 0)
        lam = _exp(b["lam"], -10, 5)
        sig = 0.01 + torch.cumsum(_exp(b["sig"].view(B, S, d), -8, 1.5), -1)  # ordered, >= 1% vol
        kap = torch.cat([torch.ones(B, 1, dtype=u.dtype, device=u.device), _exp(b["kap"], -6, 4)], -1)
        return dict(pi=pi, Q=Q, mJ=mJ, sJ=sJ, lam=lam, sig=sig, kap=kap)

    def exponent(self, th, u):
        """psi (B, S, d, N) at per-sample complex frequencies u (B, N)."""
        u = u.to(CDT)[:, None, None, :]
        sig2 = th["sig"].to(CDT)[..., None] ** 2                                  # (B,S,d,1)
        lam = (th["lam"][:, None, :] * th["kap"][:, :, None]).to(CDT)[..., None]  # (B,S,d,1)
        mJ = th["mJ"].to(CDT)[:, None, None, None]
        sJ = th["sJ"].to(CDT)[:, None, None, None]
        comp = torch.exp(mJ + 0.5 * sJ ** 2) - 1
        jump = torch.exp(1j * u * mJ - 0.5 * sJ ** 2 * u ** 2) - 1 - 1j * u * comp
        return -0.5 * sig2 * (u ** 2 + 1j * u) + lam * jump

    def generators(self, th):
        S = self.spec.n_seg
        return th["Q"][:, None].expand(-1, S, -1, -1)

    def normalise(self, logphi, logphi_mi):
        return logphi  # true martingale: E[e^X_T] = 1 already

    def var_bound(self, th):
        """Upper bound on per-segment variance rate and 4th-cumulant rate (for COS truncation)."""
        lam = th["lam"][:, None, :] * th["kap"][:, :, None]
        mJ, sJ = th["mJ"][:, None, None], th["sJ"][:, None, None]
        v = th["sig"] ** 2 + lam * (mJ ** 2 + sJ ** 2)
        c4 = lam * (mJ ** 4 + 6 * mJ ** 2 * sJ ** 2 + 3 * sJ ** 4)
        return v.amax(-1), c4.amax(-1)


# ------------------------------------------------------------------------------ NJZB (baseline)

class NJZB:
    """Ning et al. CTMC: per segment and state a drift mu, a vol sigma and a switching rate lambda,
    circulant generator (jump to either neighbour at rate lambda/2), uniform initial law, drifts
    ordered for identifiability (as in the original repo)."""

    def __init__(self, tenors, n_states=3, ordered=True):
        self.ordered = ordered
        self.spec = Spec("NJZB" if ordered else "NJZB_unordered", n_states, torch.as_tensor(tenors, dtype=RDT))
        d, S = n_states, self.spec.n_seg
        self.blocks = dict(mu=S * d, sig=S * d, lam=S * d)
        self.dim = 3 * S * d
        self.names = [f"{p}_s{s}_{j}" for p in ("mu", "logsig", "loglam") for s in range(S) for j in range(d)]

    def unpack(self, u):
        d, S = self.spec.n_states, self.spec.n_seg
        B = u.shape[0]
        mu_raw = u[:, :S * d].view(B, S, d)
        if self.ordered:
            mu = torch.cat([mu_raw[..., :1], mu_raw[..., :1] + torch.cumsum(_exp(mu_raw[..., 1:], -8, 2), -1)], -1)
        else:
            mu = mu_raw
        sig = 0.01 + _exp(u[:, S * d:2 * S * d].view(B, S, d), -8, 1.5)
        lam = _exp(u[:, 2 * S * d:].view(B, S, d), -8, 3)
        pi = torch.full((B, d), 1.0 / d, dtype=u.dtype, device=u.device)
        return dict(pi=pi, mu=mu, sig=sig, lam=lam)

    def exponent(self, th, u):
        u = u.to(CDT)[:, None, None, :]
        mu = th["mu"].to(CDT)[..., None]
        s2 = th["sig"].to(CDT)[..., None] ** 2
        return 1j * u * (mu - 0.5 * s2) - 0.5 * s2 * u ** 2

    def generators(self, th):
        lam = th["lam"]
        d = lam.shape[-1]
        eye = torch.eye(d, dtype=lam.dtype, device=lam.device)
        shift = torch.roll(eye, 1, -1) + torch.roll(eye, -1, -1)
        return lam[..., None] * (0.5 * shift - eye)

    def normalise(self, logphi, logphi_mi):
        # X_T - log E[e^{X_T}]  =>  log phi(u) - i u log phi(-i)
        return logphi

    def var_bound(self, th):
        v = th["sig"] ** 2 + th["mu"] ** 2 * 0.25
        return v.amax(-1), torch.zeros_like(v.amax(-1))


# ------------------------------------------------------------------------------ CF engine

def char_fn(model, th, u):
    """phi_{T_i}(u) for every tenor i at per-sample frequencies u (B, N). Returns (B, n_seg, N).

    One cumulative pass: S matrix exponentials per (sample, frequency).
    """
    tau = model.spec.tenors.to(th["pi"].device)
    dt = torch.diff(tau, prepend=torch.zeros(1, dtype=RDT, device=tau.device))
    psi = model.exponent(th, u)                                        # (B,S,d,N)
    G = model.generators(th).to(CDT)                                   # (B,S,d,d)
    B, S, d, N = psi.shape
    M = G[:, :, None] + torch.diag_embed(psi.permute(0, 1, 3, 2))       # (B,S,N,d,d)
    E = torch.linalg.matrix_exp(M * dt.to(CDT)[None, :, None, None, None])
    v = th["pi"].to(CDT)[:, None, None, :].expand(B, N, 1, d)          # (B,N,1,d)
    out = []
    for s in range(S):
        v = v @ E[:, s]
        out.append(v.sum(-1)[..., 0])                                  # (B,N)
    return torch.stack(out, 1)


def _mean_exp(model, th):
    """E[e^{X_T}] per tenor = phi(-i)."""
    B = th["pi"].shape[0]
    u = torch.full((B, 1), -1j, dtype=CDT, device=th["pi"].device)
    return char_fn(model, th, u)[..., 0].real                          # (B,S)


def cos_range(model, th, k, L=10.0):
    """Per-sample truncation [a, b] shared by all tenors, and the narrowest core std-dev.

    The range covers every tenor's c1 +/- L sqrt(c2 + sqrt(c4)) (Fang & Oosterlee 2008) and every
    strike; the core width is the diffusive std-dev of the calmest state at the first tenor, which
    sets how many cosine terms are needed to resolve the density."""
    dev = th["pi"].device
    tau = model.spec.tenors.to(dev)
    dt = torch.diff(tau, prepend=torch.zeros(1, dtype=RDT, device=dev))
    with torch.no_grad():
        vrate, c4rate = model.var_bound(th)
        vmax = torch.cumsum(vrate * dt, -1)
        c4 = torch.cumsum(c4rate * dt, -1)
        h = (1e-3 / torch.sqrt(vmax[:, -1:]))                           # (B,1)
        lp = torch.log(char_fn(model, th, torch.cat([-h, h], -1).to(CDT)))   # (B,S,2)
        shift = torch.log(_mean_exp(model, th)) if isinstance(model, NJZB) else 0.0
        c1 = (lp[..., 1] - lp[..., 0]).imag / (2 * h) - shift
        c2 = torch.clamp(-(lp[..., 1] + lp[..., 0]).real / h ** 2, min=1e-10)
        width = L * torch.sqrt(c2 + torch.sqrt(c4 + 1e-20))
        a = torch.minimum((c1 - width).amin(-1), k.min() - 0.05)
        b = torch.maximum((c1 + width).amax(-1), k.max() + 0.05)
        core = torch.sqrt(dt[0] * th["sig"][:, 0].amin(-1) ** 2)
    return a, b, core


def cos_otm(model, th, k, N=None, Nmin=128, Nmax=1024, terms_per_core=3.0):
    """Forward-normalised OTM prices on log-moneyness nodes k (n_seg, nK). Returns (B, n_seg, nK).

    If N is None it is chosen adaptively as terms_per_core * (b - a) / core (worst case in the
    batch), rounded up to a multiple of 32 and clipped to [Nmin, Nmax]."""
    dev = th["pi"].device
    a, b, core = cos_range(model, th, k)
    if N is None:
        need = float((terms_per_core * (b - a) / core).max())
        N = int(min(Nmax, max(Nmin, 32 * math.ceil(need / 32))))
    n = torch.arange(N, dtype=RDT, device=dev)
    ba = (b - a)[:, None]                                              # (B,1)
    un = n[None] * math.pi / ba                                        # (B,N)
    phi = char_fn(model, th, un.to(CDT))                               # (B,S,N)
    if isinstance(model, NJZB):
        lm = torch.log(_mean_exp(model, th))                           # (B,S)
        phi = phi * torch.exp(-1j * un.to(CDT)[:, None] * lm[..., None].to(CDT))
    re = (phi * torch.exp(-1j * (un * a[:, None]).to(CDT))[:, None]).real   # (B,S,N)
    re = torch.cat([0.5 * re[..., :1], re[..., 1:]], -1)

    # put payoff coefficients on [a, k]: V_n = 2/(b-a) (K psi_n - chi_n)
    kk = k[None, :, None, :]                                           # (1,S,1,K)
    A = a[:, None, None, None]
    U = un[:, None, :, None]                                           # (B,1,N,1)
    arg_k = U * (kk - A)
    ek = torch.exp(kk)
    chi = (torch.cos(arg_k) * ek - torch.exp(A) + U * torch.sin(arg_k) * ek) / (1 + U ** 2)
    Us = torch.where(U == 0, torch.ones_like(U), U)
    psi_ = torch.where(U == 0, kk - A, torch.sin(arg_k) / Us)
    V = 2.0 / ba[:, None, :, None] * (ek * psi_ - chi)                   # (B,S,N,K)
    put = (re[..., None] * V).sum(-2)                                  # (B,S,K)
    call = put + 1.0 - torch.exp(k)[None]
    return torch.where(k[None] >= 0, call, put)


# ------------------------------------------------------------------------------ Black / IV in torch

def _ncdf(x):
    return 0.5 * torch.erfc(-x / math.sqrt(2.0))


def black_otm_t(k, v):
    kap = torch.exp(k)
    d1 = -k / v + 0.5 * v
    d2 = d1 - v
    call = _ncdf(d1) - kap * _ncdf(d2)
    put = kap * _ncdf(-d2) - _ncdf(-d1)
    return torch.where(k >= 0, call, put)


def implied_vol_t(p, k, tau, iters=80):
    """Bisection IV (no grad) plus one Newton step attached to the graph, which makes the result
    differentiable with the exact implicit-function gradient d sigma / d p = 1 / vega."""
    sq = torch.sqrt(tau)[..., None]
    with torch.no_grad():
        lo = torch.full_like(p, 1e-5)
        hi = torch.full_like(p, 6.0)
        pd = p.detach()
        for _ in range(iters):
            m = 0.5 * (lo + hi)
            f = black_otm_t(k, m) - pd
            lo = torch.where(f < 0, m, lo)
            hi = torch.where(f < 0, hi, m)
        v0 = 0.5 * (lo + hi)
        d1 = -k / v0 + 0.5 * v0
        vega = torch.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi)
    # nodes whose price sits at the numerical floor carry no information: no gradient through them
    live = (vega > 1e-10) & (pd > 1e-13)
    step = (p - black_otm_t(k, v0).detach()) / torch.where(live, vega, torch.ones_like(vega))
    v = v0 + torch.where(live, step, torch.zeros_like(step))
    return v / sq


def surface_iv(model, u, k, N=None, Nmax=1024, checkpoint=False):
    """u (B,D) -> IV (B, n_seg, nK) on nodes k (n_seg, nK). N=None -> adaptive.

    checkpoint=True recomputes the pricer in the backward pass instead of storing the matrix
    exponential intermediates, which cuts training memory by an order of magnitude."""
    def price(uu):
        return cos_otm(model, model.unpack(uu), k, N=N, Nmax=Nmax)
    if checkpoint and u.requires_grad:
        p = torch.utils.checkpoint.checkpoint(price, u, use_reentrant=False)
    else:
        p = price(u)
    p = torch.clamp(p, min=1e-14)
    return implied_vol_t(p, k[None].expand_as(p), model.spec.tenors.to(u.device)[None].expand(p.shape[0], -1))
