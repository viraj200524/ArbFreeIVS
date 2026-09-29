"""Locate the source of the autograd / finite-difference mismatch in the COS pricer."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from niftyvol.models import MRSJ, cos_otm, char_fn, RDT, CDT  # noqa: E402
from niftyvol.calibrate import _sensible_init                 # noqa: E402

torch.set_default_dtype(torch.float64)
tenors = torch.tensor([7, 14, 30, 60, 91, 182], dtype=RDT) / 365
X = torch.tensor([-0.40, -0.30, -0.22, -0.15, -0.08, 0.0, 0.06, 0.12, 0.18], dtype=RDT)
g = torch.Generator().manual_seed(0)

for dev in ("cpu", "cuda"):
    A = torch.randn(4, 3, 3, dtype=CDT, device=dev, requires_grad=True)
    ok = torch.autograd.gradcheck(lambda a: torch.linalg.matrix_exp(a), (A,), raise_exception=False)
    print(dev, "gradcheck complex matrix_exp:", ok, flush=True)
    A2 = torch.randn(4, 3, 3, dtype=CDT, device=dev) * 3
    A2.requires_grad_(True)
    ok = torch.autograd.gradcheck(lambda a: torch.linalg.matrix_exp(a), (A2,), raise_exception=False)
    print(dev, "gradcheck complex matrix_exp (norm~9):", ok, flush=True)

m = MRSJ(tenors)
for dev in ("cpu", "cuda"):
    k = (X[None] * torch.sqrt(tenors)[:, None]).to(dev)
    u = _sensible_init(m, torch.randn(1, m.dim, generator=g) * 0.5).to(dev)
    u.requires_grad_(True)
    fixed_ab = {}

    def price(uu):
        return cos_otm(m, m.unpack(uu), k, N=1024).sum()

    gr = torch.autograd.grad(price(u), u)[0][0]
    eps = 1e-6
    fd = torch.zeros(m.dim, device=dev, dtype=RDT)
    with torch.no_grad():
        for i in range(m.dim):
            e = torch.zeros_like(u)
            e[:, i] = eps
            fd[i] = (price(u + e) - price(u - e)) / (2 * eps)
    print(dev, "block-wise rel err:", flush=True)
    i0 = 0
    for name, n in m.blocks.items():
        a_, f_ = gr[i0:i0 + n], fd[i0:i0 + n]
        print(f"   {name:5s} autograd {a_.cpu().numpy().round(6)}  fd {f_.cpu().numpy().round(6)}", flush=True)
        i0 += n

    # the same check directly on theta (bypasses unpack)
    th = {kk: v.detach().clone().requires_grad_(v.dtype == RDT) for kk, v in m.unpack(u.detach()).items()}
    p = cos_otm(m, th, k, N=1024).sum()
    gs = torch.autograd.grad(p, [th["sig"], th["lam"]])
    with torch.no_grad():
        th2 = {kk: v.clone() for kk, v in th.items()}
        th2["sig"][0, 2, 1] += eps
        th3 = {kk: v.clone() for kk, v in th.items()}
        th3["sig"][0, 2, 1] -= eps
        fd_s = (cos_otm(m, th2, k, N=1024).sum() - cos_otm(m, th3, k, N=1024).sum()) / (2 * eps)
    print(dev, "d/d sig[0,2,1]: autograd", gs[0][0, 2, 1].item(), "fd", fd_s.item(), flush=True)

    # CF only, fixed frequencies (no COS range involvement)
    un = torch.linspace(0, 200, 64, dtype=RDT, device=dev)[None].to(CDT)

    def cf(uu):
        return char_fn(m, m.unpack(uu), un).real.sum() + char_fn(m, m.unpack(uu), un).imag.sum()

    gr2 = torch.autograd.grad(cf(u), u)[0][0]
    fd2 = torch.zeros(m.dim, device=dev, dtype=RDT)
    with torch.no_grad():
        for i in range(m.dim):
            e = torch.zeros_like(u)
            e[:, i] = eps
            fd2[i] = (cf(u + e) - cf(u - e)) / (2 * eps)
    print(dev, "CF-only rel err:", ((gr2 - fd2).norm() / fd2.norm()).item(), flush=True)
