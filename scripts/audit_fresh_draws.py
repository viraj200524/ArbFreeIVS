"""Re-draw the headline generators from their saved weights and rescore them (5 seeds x 5,000 surfaces).

Stored banks keep only 2,000 surfaces of one seed, so this is the like-for-like check of the recorded
aggregates. Output: results/benchmark_fresh_draws.json
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from niftyvol import dashboard as d, protocol  # noqa: E402
from niftyvol.checkpoints import load_exact  # noqa: E402
from niftyvol.generative import CFM  # noqa: E402
from niftyvol.models import NJZB, RDT, surface_iv  # noqa: E402
from niftyvol.training import load_model  # noqa: E402
from audit_benchmarks import reference  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
N, SEEDS, CHUNK = 5000, range(5), 500


def exact_draw(path, days, x):
    vae, blob = load_exact(path, days, x, DEV)
    cfg = blob["config"]
    fm = CFM(cfg["latent"], hidden=cfg["fm_hidden"], depth=cfg["fm_depth"]).to(DEV)
    fm.load_state_dict(blob["fm"], strict=True)
    fm.eval()
    stats = blob["latent_std"]

    def draw():
        with torch.no_grad():
            z = fm.sample(N, steps=128, device=DEV) * stats["sd"].to(DEV) + stats["mu"].to(DEV)
            return np.concatenate([vae.decode_iv(z[i:i + CHUNK]).cpu().numpy() for i in range(0, N, CHUNK)])
    return draw


def njzb_draw(kind, days, x):
    m, cfg, st = load_model(ROOT / f"models/theta_{kind}_NJZB.pt", device=DEV)
    tenors = torch.as_tensor(days / 365.0, dtype=RDT)
    k = torch.as_tensor(x, dtype=RDT)[None] * torch.sqrt(tenors)[:, None]

    def draw():
        with torch.no_grad():
            z = m.sample(N, steps=cfg.get("sample_steps", 64), device=DEV) if kind == "CFM" else m.sample(N, device=DEV)
            u = st["u"].inv(z).double().cpu()
            return np.concatenate([surface_iv(NJZB(tenors), u[i:i + CHUNK], k).cpu().numpy() for i in range(0, N, CHUNK)])
    return draw


def latent_fm_draw(days, x):
    vae, _, gst = load_model(ROOT / "models/grid_VAE_penalty.pt", device=DEV)
    fm, cfg, st = load_model(ROOT / "models/grid_latentFM.pt", device=DEV)

    def draw():
        with torch.no_grad():
            lat = st["latent"].inv(fm.sample(N, steps=cfg["sample_steps"], device=DEV))
            return gst["y"].inv(vae.decode(lat)).reshape(-1, len(days), len(x)).double().cpu().numpy()
    return draw


def score(name, draw, real, days, x, market):
    rows = []
    for seed in SEEDS:
        started = time.time()
        torch.manual_seed(1000 + seed)
        iv = draw()
        ok = np.all(np.isfinite(iv), axis=(1, 2))
        rows.append({"W1": protocol.w1(real, iv[ok]) * 100, "SWD": protocol.swd(real, iv[ok]) * 100,
                     "valid": 100 * float(np.mean(d.grid_check(iv, days, x, market)["all"]))})
        print(market, name, seed, {k: round(v, 3) for k, v in rows[-1].items()}, f"{time.time() - started:.0f}s", flush=True)
    return rows


def main():
    out = {}
    for market in ("NIFTY", "SPY"):
        real, days, x = reference(market)
        res = {}
        suffix = ("", "_ts1", "_ts2")
        base = d.exact_checkpoint(ROOT, market, 3)
        for i, tail in enumerate(suffix):
            path = base.with_name(base.stem + tail + ".pt")
            res[f"Exact LFM ×3 · training {i + 1}"] = score(f"exact{i + 1}", exact_draw(path, days, x), real, days, x, market)
        if market == "NIFTY":
            res["Local penalised latent FM"] = score("latentFM", latent_fm_draw(days, x), real, days, x, market)
            res["NJZB + VAE (local)"] = score("NJZB VAE", njzb_draw("VAE", days, x), real, days, x, market)
            res["NJZB + CFM (local)"] = score("NJZB CFM", njzb_draw("CFM", days, x), real, days, x, market)
        out[market] = res
        (ROOT / "results/benchmark_fresh_draws.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
