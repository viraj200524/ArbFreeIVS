"""Adversarial search for calendar-spread arbitrage inside each model family.

Maximise over parameters u the worst calendar violation in total implied variance on a COMMON
log-moneyness grid (inside the liquid range of every tenor):

    V(u) = max_{i,k} [ w(k, T_i; u) - w(k, T_{i+1}; u) ],   w = sigma_imp^2 * T.

V > 0 means the T_i call is dearer than the T_{i+1} call at the same forward-moneyness: sell the
former, buy the latter. Families: MRS-J (proposed; Proposition 1 says V <= 0), NJZB with the
drift ordering used in the original repository, NJZB without it (the general family).
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from niftyvol.models import MRSJ, NJZB, surface_iv, RDT     # noqa: E402
from niftyvol.calibrate import _sensible_init              # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_dtype(torch.float64)
tenors = torch.tensor([7, 14, 30, 60, 91, 182], dtype=RDT) / 365
kc = torch.linspace(-0.05, 0.03, 17, dtype=RDT)[None].repeat(len(tenors), 1).to(dev)
tau = tenors.to(dev)[None, :, None]
out = {}


def violation(model, u, N=None, Nmax=768):
    w = surface_iv(model, u, kc, N=N, Nmax=Nmax) ** 2 * tau
    return w[:, :-1] - w[:, 1:]                                    # (B, S-1, K): > 0 is arbitrage


for model in (MRSJ(tenors), NJZB(tenors, ordered=True), NJZB(tenors, ordered=False)):
    name = model.spec.name
    g = torch.Generator().manual_seed(0)
    U = _sensible_init(model, torch.randn(64, model.dim, generator=g) * 1.0).to(dev).requires_grad_(True)
    opt = torch.optim.Adam([U], lr=0.05)
    for it in range(300):
        opt.zero_grad()
        d = violation(model, U)
        soft = torch.logsumexp(d.flatten(1) * 1e4, 1) / 1e4
        (-soft.sum()).backward()
        U.grad = torch.nan_to_num(U.grad)
        opt.step()
        if it % 50 == 0:
            print(name, it, float(d.detach().flatten(1).max()), flush=True)
    with torch.no_grad():
        d = violation(model, U, N=2048, Nmax=2048)
        worst = d.flatten(1).max(1).values
        best = int(torch.argmax(worst))
        i, kk = divmod(int(torch.argmax(d[best].flatten())), kc.shape[1])
        th = {k_: v[0].cpu().tolist() for k_, v in model.unpack(U[best:best + 1]).items()}
        ivb = surface_iv(model, U[best:best + 1], kc, N=2048, Nmax=2048)[0].cpu().tolist()
    out[name] = dict(max_total_var_violation=float(worst.max()),
                     frac_starts_violating=float((worst > 1e-9).float().mean()),
                     at_tenor_pair_days=[int(round(float(tenors[i]) * 365)), int(round(float(tenors[i + 1]) * 365))],
                     at_k=float(kc[0, kk]), params=th, iv_on_common_k=ivb)
    print(name, json.dumps({k_: v for k_, v in out[name].items() if k_ not in ("params", "iv_on_common_k")}), flush=True)

json.dump(out, open("/kaggle/working/adversarial_calendar.json", "w"), indent=1)
