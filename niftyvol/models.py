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


# ------------------------------------------------------------------------------ Levy additive (Ning et al. Sec. 3.2)

class _LevyAdditive:
    """Additive process with per-segment Levy triplet (Ning et al. 2023, eq. 3.3): within maturity
    segment s the log-forward has diffusion sigma_s and Levy measure nu_s. The exponent is compensated,
    psi_s(-i) = 0, so exp(X_t) is a true martingale and every parameter vector decodes to a surface
    free of butterfly, call-spread and calendar arbitrage. Implemented as a one-state CTMC with a zero
    generator, so the shared COS engine prices it (char_fn takes the closed-form d == 1 fast path).

    Subclasses define P (parameters per segment), `pnames`, `_unpack_seg(r)` mapping raw (B,S,P) to a
    dict of (B,S) tensors including 'sig', `_jump(th, u)` returning the uncompensated jump exponent
    (B,S,N) at complex u (B,1,N), `_moments(th)` -> (variance rate, 4th-cumulant rate) of the jumps, and
    `init_raw` (P,) giving a plausible centre for random starts."""
    P = 0
    pnames = ()
    init_raw = ()
    init_scale = 0.3

    def __init__(self, tenors):
        self.spec = Spec(self.__class__.__name__, 1, torch.as_tensor(tenors, dtype=RDT))
        S = self.spec.n_seg
        self.blocks = dict(seg=S * self.P)
        self.dim = S * self.P
        self.names = [f"{p}_s{s}" for s in range(S) for p in self.pnames]

    def unpack(self, u):
        B, S = u.shape[0], self.spec.n_seg
        th = self._unpack_seg(u.view(B, S, self.P))
        th["sig"] = th["sig"][..., None]                                   # (B,S,1), engine convention
        th["pi"] = torch.ones(B, 1, dtype=u.dtype, device=u.device)
        return th

    def exponent(self, th, u):
        """psi (B,S,1,N): -sigma^2/2 (u^2 + iu) + J(u) - iu J(-i)."""
        uc = u.to(CDT)[:, None, :]                                         # (B,1,N)
        s2 = th["sig"][..., 0].to(CDT)[..., None] ** 2                     # (B,S,1)
        mi = torch.full_like(uc[..., :1], -1j)
        comp = self._jump(th, mi)                                          # (B,S,1)
        psi = -0.5 * s2 * (uc ** 2 + 1j * uc) + self._jump(th, uc) - 1j * uc * comp
        return psi[:, :, None, :]

    def generators(self, th):
        B, S = th["sig"].shape[:2]
        return torch.zeros(B, S, 1, 1, dtype=th["sig"].dtype, device=th["sig"].device)

    def normalise(self, logphi, logphi_mi):
        return logphi

    def var_bound(self, th):
        v, c4 = self._moments(th)
        return th["sig"][..., 0] ** 2 + v, c4

    def sensible_init(self, U):
        S = self.spec.n_seg
        c = torch.as_tensor(self.init_raw, dtype=U.dtype)
        return (U.view(U.shape[0], S, self.P) * self.init_scale + c).reshape(U.shape[0], -1)


class DEJD(_LevyAdditive):
    """Double-exponential (Kou) jump diffusion per segment. Raw: log sigma, log lambda, logit p,
    log(a+ - 1) (a+ > 1 keeps E[e^J] finite), log a-."""
    P = 5
    pnames = ("logsig", "loglam", "logit_p", "log_ap_m1", "log_am")
    init_raw = (math.log(0.12), 0.0, -0.85, math.log(20.0), math.log(10.0))

    def _unpack_seg(self, r):
        return dict(sig=0.01 + _exp(r[..., 0], -8, 1.5), lam=_exp(r[..., 1], -10, 5),
                    p=torch.sigmoid(r[..., 2]), ap=1.0 + _exp(r[..., 3], -3, 5), am=_exp(r[..., 4], -3, 5))

    def _jump(self, th, u):
        lam, p = th["lam"].to(CDT)[..., None], th["p"].to(CDT)[..., None]
        ap, am = th["ap"].to(CDT)[..., None], th["am"].to(CDT)[..., None]
        return lam * (p * ap / (ap - 1j * u) + (1 - p) * am / (am + 1j * u) - 1)

    def _moments(self, th):
        lam, p, ap, am = th["lam"], th["p"], th["ap"], th["am"]
        v = lam * (p * 2 / ap ** 2 + (1 - p) * 2 / am ** 2)
        c4 = lam * (p * 24 / ap ** 4 + (1 - p) * 24 / am ** 4)
        return v, c4


class GMJD(_LevyAdditive):
    """Two-component Gaussian-mixture jump diffusion per segment (Ning et al. use K = 2). Raw: log sigma,
    log lambda, logit pi_1, mu_1, log s_1, mu_2, log s_2 (means mapped by 0.5 tanh)."""
    P = 7
    pnames = ("logsig", "loglam", "logit_pi", "mu1", "logs1", "mu2", "logs2")
    init_raw = (math.log(0.12), 0.0, 0.0, -0.16, math.log(0.05), 0.04, math.log(0.03))

    def _unpack_seg(self, r):
        return dict(sig=0.01 + _exp(r[..., 0], -8, 1.5), lam=_exp(r[..., 1], -10, 5),
                    w=torch.sigmoid(r[..., 2]), m1=0.5 * torch.tanh(r[..., 3]), s1=_exp(r[..., 4], -7, 0),
                    m2=0.5 * torch.tanh(r[..., 5]), s2=_exp(r[..., 6], -7, 0))

    def _jump(self, th, u):
        g = lambda k: th[k].to(CDT)[..., None]
        w = g("w")
        f = w * torch.exp(1j * u * g("m1") - 0.5 * g("s1") ** 2 * u ** 2) \
            + (1 - w) * torch.exp(1j * u * g("m2") - 0.5 * g("s2") ** 2 * u ** 2)
        return g("lam") * (f - 1)

    def _moments(self, th):
        w, lam = th["w"], th["lam"]
        m2 = lambda m, s: m ** 2 + s ** 2
        m4 = lambda m, s: m ** 4 + 6 * m ** 2 * s ** 2 + 3 * s ** 4
        v = lam * (w * m2(th["m1"], th["s1"]) + (1 - w) * m2(th["m2"], th["s2"]))
        c4 = lam * (w * m4(th["m1"], th["s1"]) + (1 - w) * m4(th["m2"], th["s2"]))
        return v, c4


class CGMY(_LevyAdditive):
    """Additive CGMY / KoBoL (tempered stable) with diffusion, per segment. Raw: log sigma, log C, log G,
    log(M - 1) (M > 1 keeps E[e^X] finite), logit of Y / 0.98 (Y in (0.01, 0.99): the Gamma(-Y) pole
    at Y = 1 is excluded, a restriction relative to the full (0, 2) range)."""
    P = 5
    pnames = ("logsig", "logC", "logG", "logM_m1", "logit_Y")
    init_raw = (math.log(0.08), math.log(0.3), math.log(5.0), math.log(10.0), 0.0)

    def _unpack_seg(self, r):
        return dict(sig=0.01 + _exp(r[..., 0], -8, 1.5), C=_exp(r[..., 1], -10, 3), G=_exp(r[..., 2], -3, 5),
                    M=1.0 + _exp(r[..., 3], -3, 5), Y=0.01 + 0.98 * torch.sigmoid(r[..., 4]))

    def _jump(self, th, u):
        g = lambda k: th[k].to(CDT)[..., None]
        Y = th["Y"]
        gam = (torch.exp(torch.lgamma(1 - Y)) / (-Y)).to(CDT)[..., None]   # Gamma(-Y), Y in (0,1)
        Yc, M, G = g("Y"), g("M"), g("G")
        return g("C") * gam * ((M - 1j * u) ** Yc - M ** Yc + (G + 1j * u) ** Yc - G ** Yc)

    def _moments(self, th):
        C, G, M, Y = th["C"], th["G"], th["M"], th["Y"]
        gm = lambda a: torch.exp(torch.lgamma(a))
        v = C * gm(2 - Y) * (M ** (Y - 2) + G ** (Y - 2))
        c4 = C * gm(4 - Y) * (M ** (Y - 4) + G ** (Y - 4))
        return v, c4


LEVY_FAMILIES = {"DEJD": DEJD, "GMJD": GMJD, "CGMY": CGMY}


def make_model(name, tenors):
    """Model factory used by the calibration and base-paper scripts."""
    if name == "MRSJ":
        return MRSJ(tenors)
    if name == "NJZB":
        return NJZB(tenors)
    return LEVY_FAMILIES[name](tenors)


# ------------------------------------------------------------------------------ CF engine

def char_fn(model, th, u):
    """phi_{T_i}(u) for every tenor i at per-sample frequencies u (B, N). Returns (B, n_seg, N).

    One cumulative pass: S matrix exponentials per (sample, frequency).
    """
    tau = model.spec.tenors.to(th["pi"].device)
    dt = torch.diff(tau, prepend=torch.zeros(1, dtype=RDT, device=tau.device))
    psi = model.exponent(th, u)                                        # (B,S,d,N)
    B, S, d, N = psi.shape
    if d == 1:                                                         # additive process: closed form
        return torch.exp(torch.cumsum(psi[:, :, 0, :] * dt.to(CDT)[None, :, None], 1))
    G = model.generators(th).to(CDT)                                   # (B,S,d,d)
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
