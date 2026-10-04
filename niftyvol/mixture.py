"""Mixture-of-martingales decoder: a convex combination of exact decoders, still exact.

C(K, T) = sum_m w_m C_m(K, T) with w on the simplex and every C_m an arbitrage-free call-price surface
with the same forward. Bounds, call-spread, butterfly and calendar conditions are linear inequalities
in C, so they are preserved under convex combinations; equivalently C is the price under the mixture of
the components' martingale laws (Proposition 3 of the paper draft). The mixture is applied in price
space and converted back to implied volatility.

Identifiability: component m >= 2 has its first-maturity level parameter written as the previous
component's plus a positive increment (components ordered by short-dated variance), which removes the
label-switching symmetry.
"""
import math

import torch

from .models import black_otm_t, implied_vol_t

RDT = torch.float64


class Mixture:
    def __init__(self, base, M=2, level_index=None):
        """base: a decoder with .dim, .tenors and .surface_iv(u, k); level_index: index in u of the
        component's first-maturity level parameter (log scale) used for ordering, or None."""
        self.base, self.M = base, M
        self.tenors = base.tenors
        self.level_index = level_index
        self.dim = M * base.dim + (M - 1)
        self.names = [f"c{m}_{n}" for m in range(M) for n in getattr(base, "names", range(base.dim))] + \
                     [f"w_logit{m}" for m in range(1, M)]

    def components(self, u):
        d = self.base.dim
        us = [u[:, m * d:(m + 1) * d] for m in range(self.M)]
        if self.level_index is not None:
            i = self.level_index
            for m in range(1, self.M):
                ul = us[m].clone()
                ul[:, i] = us[m - 1][:, i] + torch.nn.functional.softplus(us[m][:, i])
                us[m] = ul
        logits = torch.cat([torch.zeros(u.shape[0], 1, dtype=u.dtype, device=u.device), u[:, self.M * d:]], 1)
        return us, torch.softmax(logits, 1)

    def surface_iv(self, u, k):
        us, w = self.components(u)
        tau = self.tenors.to(u)
        sq = torch.sqrt(tau)[None, :, None]
        kk = k.to(u)[None].expand(u.shape[0], -1, -1)
        price = 0.0
        for m, um in enumerate(us):
            ivm = self.base.surface_iv(um, k)
            price = price + w[:, m, None, None] * black_otm_t(kk, ivm * sq)
        price = torch.clamp(price, min=1e-14)
        return implied_vol_t(price, kk, tau[None].expand(u.shape[0], -1))
