"""Training loops and model (de)serialisation shared by the export job and the inference helpers.

The hyperparameters are those of the benchmark runs (scripts/run_generative.py, scripts/run_risk.py).
"""
import json
from pathlib import Path

import torch

from .generative import VAE, CFM, Standardiser


def train_vae(X, latent, steps, beta=0.1, lr=1e-3, bs=256, pen=None, hidden=256, device="cuda", seed=0):
    torch.manual_seed(seed)
    vae = VAE(X.shape[1], latent=latent, hidden=hidden, depth=3, beta=beta).to(device)
    opt = torch.optim.AdamW(vae.parameters(), lr=lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        xb = X[torch.randint(0, X.shape[0], (bs,), device=device)]
        b_eff = beta * min(1.0, it / (0.2 * steps) + 1e-3)                  # KL warm-up
        loss, rec, kl, xr = vae.loss(xb, beta=b_eff)
        if pen is not None:
            loss = loss + pen(xr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    return vae.eval()


def _ema_train(model, loss_fn, steps, lr, sched):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=sched.get("wd", 1e-5))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    ema = [p.detach().clone() for p in model.parameters()]
    for _ in range(steps):
        loss = loss_fn()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():                       # same update as e = 0.999 e + 0.001 p, one fused launch
            torch._foreach_mul_(ema, 0.999)
            torch._foreach_add_(ema, [p.detach() for p in model.parameters()], alpha=0.001)
    with torch.no_grad():
        for e, p in zip(ema, model.parameters()):
            p.copy_(e)
    return model.eval()


def train_cfm(X, steps, lr=1e-3, bs=256, hidden=256, depth=4, device="cuda", seed=0, ot=False):
    """Unconditional flow matching (run_generative.py settings); ot=True uses minibatch-OT coupling."""
    torch.manual_seed(seed)
    cfm = CFM(X.shape[1], hidden=hidden, depth=depth).to(device)
    return _ema_train(cfm, lambda: cfm.loss(X[torch.randint(0, X.shape[0], (bs,), device=device)], ot=ot),
                      steps, lr, {})


def train_ccfm(c, x, steps, noise, device="cuda", seed=0, hidden=256, depth=3, lr=5e-4):
    """Conditional flow matching with Gaussian condition noise (run_risk.py settings)."""
    torch.manual_seed(seed)
    m = CFM(x.shape[1], hidden=hidden, depth=depth, cond_dim=c.shape[1]).to(device)
    c, x = c.to(device), x.to(device)

    def loss_fn():
        i = torch.randint(0, x.shape[0], (256,), device=device)
        return m.loss(x[i], c[i] + noise * torch.randn_like(c[i]))
    return _ema_train(m, loss_fn, steps, lr, {"wd": 1e-4})


# ------------------------------------------------------------------ save / load

def save_model(path, model, kind, config, standardisers):
    """kind in {'vae','cfm'}; standardisers: dict name -> Standardiser."""
    torch.save({"kind": kind, "config": config, "state_dict": model.state_dict(),
                "standardisers": {k: {"mu": s.mu.cpu(), "sd": s.sd.cpu()} for k, s in standardisers.items()}}, path)


def load_model(path, device="cpu"):
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = blob["config"]
    if blob["kind"] == "vae":
        m = VAE(cfg["dim"], latent=cfg["latent"], hidden=cfg.get("hidden", 256), depth=3, beta=cfg.get("beta", 0.1))
    else:
        m = CFM(cfg["dim"], hidden=cfg["hidden"], depth=cfg["depth"], cond_dim=cfg.get("cond_dim", 0))
    m.load_state_dict(blob["state_dict"])
    st = {}
    for k, v in blob["standardisers"].items():
        s = Standardiser.__new__(Standardiser)
        s.mu, s.sd = v["mu"], v["sd"]
        st[k] = s
    return m.to(device).eval(), cfg, st


def write_manifest(folder, entries):
    Path(folder, "manifest.json").write_text(json.dumps(entries, indent=1))
