"""Levy additive families of Ning et al. (2023, Sec. 3.2): DE-JD (Kou), Gaussian-mixture JD, CGMY/KoBoL.

Checks, for random admissible parameter vectors:
  * martingale: E[e^{X_T}] = phi(-i) = 1 at every tenor;
  * COS prices agree with an independent Lewis (2001) Fourier integral;
  * calendar monotonicity of OTM-call/put prices on a common log-moneyness grid;
  * the fitted-surface grid battery accepts the decoded IV surfaces.
"""
import math

import numpy as np
import pytest
import torch

from niftyvol.models import (CDT, RDT, CGMY, DEJD, GMJD, LEVY_FAMILIES, char_fn, cos_otm, make_model,
                             surface_iv)
from niftyvol import arbitrage

TENOR_DAYS = np.array([7, 14, 30, 60, 91, 182])
X_GRID = np.array([-0.4, -0.3, -0.22, -0.15, -0.08, 0.0, 0.08, 0.15, 0.22])
TENORS = torch.as_tensor(TENOR_DAYS / 365.0, dtype=RDT)


def _draw(model, n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return model.sensible_init(torch.randn(n, model.dim, generator=g, dtype=RDT))


def _lewis_otm(model, th, k, n=40000, umax=400.0):
    """Forward-normalised OTM prices by the Lewis formula with a dense trapezoid rule."""
    u = torch.linspace(1e-6, umax, n, dtype=RDT)
    B = th["pi"].shape[0]
    uc = (u.to(CDT) - 0.5j)[None].expand(B, -1)
    phi = char_fn(model, th, uc)                                        # (B,S,n)
    out = []
    for s in range(k.shape[0]):
        ks = k[s][:, None]                                              # (K,1)
        integrand = (torch.exp(-1j * u[None] * ks)[None] * phi[:, s, None, :]).real / (u ** 2 + 0.25)
        I = torch.trapezoid(integrand, u, dim=-1)                       # (B,K)
        call = 1.0 - torch.exp(ks[:, 0] / 2)[None] / math.pi * I
        put = call - (1.0 - torch.exp(ks[:, 0]))[None]
        out.append(torch.where(ks[:, 0][None] >= 0, call, put))
    return torch.stack(out, 1)


@pytest.mark.parametrize("name", sorted(LEVY_FAMILIES))
def test_factory_and_dims(name):
    m = make_model(name, TENORS)
    assert m.dim == len(m.names) == len(TENOR_DAYS) * m.P
    th = m.unpack(_draw(m, 3))
    assert th["sig"].shape == (3, len(TENOR_DAYS), 1)


@pytest.mark.parametrize("name", sorted(LEVY_FAMILIES))
def test_martingale(name):
    m = make_model(name, TENORS)
    th = m.unpack(_draw(m, 16, seed=1))
    mi = torch.full((16, 1), -1j, dtype=CDT)
    me = char_fn(m, th, mi)[..., 0]
    assert torch.allclose(me.real, torch.ones_like(me.real), atol=1e-10)
    assert me.imag.abs().max() < 1e-10


@pytest.mark.parametrize("name", sorted(LEVY_FAMILIES))
def test_cos_matches_lewis(name):
    m = make_model(name, TENORS)
    th = m.unpack(_draw(m, 4, seed=2))
    k = torch.as_tensor(X_GRID, dtype=RDT)[None] * torch.sqrt(TENORS)[:, None]
    p_cos = cos_otm(m, th, k, N=1024)
    p_ref = _lewis_otm(m, th, k)
    assert (p_cos - p_ref).abs().max() < 2e-5, float((p_cos - p_ref).abs().max())


@pytest.mark.parametrize("name", sorted(LEVY_FAMILIES))
def test_calendar_monotone(name):
    m = make_model(name, TENORS)
    th = m.unpack(_draw(m, 32, seed=3))
    kc = torch.linspace(-0.3, 0.15, 61, dtype=RDT)[None].repeat(len(TENORS), 1)
    p = cos_otm(m, th, kc, N=1024).numpy()
    assert (np.diff(p, axis=1) > -1e-8).all()


@pytest.mark.parametrize("cls", [DEJD, GMJD, CGMY])
def test_surfaces_pass_battery(cls):
    m = cls(TENORS)
    k = torch.as_tensor(X_GRID, dtype=RDT)[None] * torch.sqrt(TENORS)[:, None]
    iv = surface_iv(m, _draw(m, 32, seed=4), k).numpy()
    assert np.isfinite(iv).all()
    res = arbitrage.summarise(arbitrage.check(iv, TENOR_DAYS, X_GRID))
    assert res["all"] >= 0.97, res
