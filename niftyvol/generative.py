"""Density models over parameter vectors (structural, M4) and over surface grids (baselines, M1).

theta-space models work on standardised unconstrained vectors u, so every sample decodes to an
admissible model and hence to an arbitrage-free surface; no penalty or repair is involved.

  ThetaVAE   — Ning et al. (2023) density model: MLP beta-VAE over u
  CFM        — conditional flow matching (linear path, Lipman et al. 2023) with an MLP velocity field
  GridVAE    — surface VAE with differentiable static-arbitrage penalties (Ackerer et al. 2020 penalty,
               Brooks et al. 2026 decoder); used alone (grid VAE) and as the encoder for latent FM
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


class Standardiser:
    def __init__(self, X):
        self.mu = X.mean(0, keepdim=True)
        self.sd = X.std(0, keepdim=True).clamp(min=1e-6)

    def fwd(self, X):
        return (X - self.mu.to(X)) / self.sd.to(X)

    def inv(self, Z):
        return Z * self.sd.to(Z) + self.mu.to(Z)


def mlp(i, o, h, n, act=nn.SiLU):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


# ------------------------------------------------------------------ VAE (theta or grid)

class VAE(nn.Module):
    def __init__(self, dim, latent=8, hidden=256, depth=3, beta=0.1, cond_dim=0):
        super().__init__()
        self.dim, self.latent, self.beta, self.cond_dim = dim, latent, beta, cond_dim
        self.enc = mlp(dim + cond_dim, 2 * latent, hidden, depth)
        self.dec = mlp(latent + cond_dim, dim, hidden, depth)

    def encode(self, x, c=None):
        h = self.enc(x if c is None else torch.cat([x, c], -1))
        mu, logv = h.chunk(2, -1)
        return mu, logv.clamp(-12, 6)

    def decode(self, z, c=None):
        return self.dec(z if c is None else torch.cat([z, c], -1))

    def forward(self, x, c=None):
        mu, logv = self.encode(x, c)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logv)
        return self.decode(z, c), mu, logv

    def loss(self, x, c=None, beta=None):
        xr, mu, logv = self(x, c)
        rec = ((xr - x) ** 2).sum(-1).mean()
        kl = (-0.5 * (1 + logv - mu ** 2 - logv.exp()).sum(-1)).mean()
        return rec + (self.beta if beta is None else beta) * kl, rec, kl, xr

    @torch.no_grad()
    def sample(self, n, c=None, device="cpu"):
        z = torch.randn(n, self.latent, device=device)
        return self.decode(z, c)


# ------------------------------------------------------------------ flow matching

class TimeEmb(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.d = d

    def forward(self, t):
        f = torch.exp(torch.arange(self.d // 2, device=t.device) * (-math.log(1000.0) / (self.d // 2 - 1)))
        a = t[:, None] * 1000.0 * f[None]
        return torch.cat([a.sin(), a.cos()], -1)


class ResBlock(nn.Module):
    def __init__(self, h, e):
        super().__init__()
        self.n = nn.LayerNorm(h)
        self.l1 = nn.Linear(h, h)
        self.l2 = nn.Linear(h, h)
        self.e = nn.Linear(e, h)

    def forward(self, x, emb):
        y = F.silu(self.l1(self.n(x)) + self.e(emb))
        return x + self.l2(F.silu(y))


class Velocity(nn.Module):
    def __init__(self, dim, hidden=256, depth=4, cond_dim=0, temb=32):
        super().__init__()
        self.te = TimeEmb(temb)
        e = temb + cond_dim
        self.emb = nn.Sequential(nn.Linear(e, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.inp = nn.Linear(dim, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden, hidden) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, dim))
        self.cond_dim = cond_dim

    def forward(self, x, t, c=None):
        e = self.te(t)
        if self.cond_dim:
            e = torch.cat([e, c], -1)
        e = self.emb(e)
        h = self.inp(x)
        for b in self.blocks:
            h = b(h, e)
        return self.out(h)


class CFM(nn.Module):
    """Conditional flow matching with the straight (rectified) path x_t = (1-t) x0 + t x1."""

    def __init__(self, dim, hidden=256, depth=4, cond_dim=0, sigma_min=1e-4):
        super().__init__()
        self.v = Velocity(dim, hidden, depth, cond_dim)
        self.dim, self.cond_dim, self.sigma_min = dim, cond_dim, sigma_min

    def loss(self, x1, c=None, ot=False):
        x0 = torch.randn_like(x1)
        if ot and c is None:
            # minibatch optimal-transport coupling (Pooladian et al. 2023; Tong et al. 2024): pair noise and
            # data by an exact assignment on squared distances -> straighter paths, lower-variance loss
            from scipy.optimize import linear_sum_assignment
            cost = torch.cdist(x0, x1).pow(2).detach().cpu().numpy()
            r, col = linear_sum_assignment(cost)
            x0 = x0[torch.as_tensor(r, device=x1.device)]
            x1 = x1[torch.as_tensor(col, device=x1.device)]
        t = torch.rand(x1.shape[0], device=x1.device)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1 + self.sigma_min * torch.randn_like(x1)
        return ((self.v(xt, t, c) - (x1 - x0)) ** 2).sum(-1).mean()

    @torch.no_grad()
    def sample(self, n, c=None, steps=64, device="cpu", x0=None):
        x = torch.randn(n, self.dim, device=device) if x0 is None else x0
        h = 1.0 / steps
        for i in range(steps):                                   # Heun (2nd order)
            t = torch.full((n,), i * h, device=device)
            v1 = self.v(x, t, c)
            xe = x + h * v1
            v2 = self.v(xe, t + h, c)
            x = x + 0.5 * h * (v1 + v2)
        return x


# ------------------------------------------------------------------ differentiable arbitrage penalties (grid)

def arbitrage_penalty(iv, tau, k):
    """Soft penalties on an IV grid (B,S,K): Durrleman butterfly (FD), calendar in total variance,
    and call-spread monotonicity in price. Returns (butterfly, calendar, spread) scalars."""
    w = iv.clamp(min=1e-4) ** 2 * tau[None, :, None]
    # butterfly (Durrleman, central differences on each slice's nodes)
    h0 = (k[:, 1:-1] - k[:, :-2])[None]
    h1 = (k[:, 2:] - k[:, 1:-1])[None]
    w1 = (w[..., 2:] - w[..., :-2]) / (h0 + h1)
    w2 = 2 * (w[..., 2:] * h0 - w[..., 1:-1] * (h0 + h1) + w[..., :-2] * h1) / (h0 * h1 * (h0 + h1))
    wc, kc = w[..., 1:-1], k[None, :, 1:-1]
    g = (1 - kc * w1 / (2 * wc)) ** 2 - w1 ** 2 / 4 * (1 / wc + 0.25) + w2 / 2
    fly = F.relu(-g).mean()
    # calendar: next slice's w linearly interpolated at this slice's k
    cal = 0.0
    for i in range(k.shape[0] - 1):
        idx = torch.clamp(torch.searchsorted(k[i + 1].contiguous(), k[i].contiguous()) - 1, 0, k.shape[1] - 2)
        x0, x1 = k[i + 1][idx], k[i + 1][idx + 1]
        t = (k[i] - x0) / (x1 - x0)
        wn = w[:, i + 1, idx] * (1 - t) + w[:, i + 1, idx + 1] * t
        cal = cal + F.relu(w[:, i] - wn).mean()
    # call spread: forward-normalised call must be non-increasing in strike
    v = torch.sqrt(w)
    d1 = -k[None] / v + 0.5 * v
    c = 0.5 * torch.erfc(-d1 / math.sqrt(2)) - torch.exp(k)[None] * 0.5 * torch.erfc(-(d1 - v) / math.sqrt(2))
    spread = F.relu(c[..., 1:] - c[..., :-1]).mean()
    return fly, cal, spread
