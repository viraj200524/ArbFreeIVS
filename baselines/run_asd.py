"""Official Adapted Sequential Diffusion of Han et al. (github.com/yinbinhan/volatility-surface-simulation)
on the SPY cube, base model and LoRA arbitrage fine-tuning.

Uses the authors' ConditionalTransformer, SequentialGaussianDiffusion, Trainer (accelerate AMP, EMA, warm-up
cosine restarts), OnlineDDPMLoRAFineTuner and make_arbitrage_reward_fn_iv with their config/config.py values
(transformer 256 x 8 x 4 heads, 200 cosine steps, pred_x0, batch 256, lr 7e-5). Data as their
prepare_shared_grid_data.py: rolling windows of 22 days, state (C=2, H=tau, W=moneyness) with channel 0 the
log implied vol and channel 1 the broadcast log return; per-element standardisation as in their train.py.
Adaptations:
  * the Bajalica et al. grid (16 tenors x 32 moneyness) instead of their 9 x 11 OptionMetrics grid;
  * ~1,000 windows instead of 4,621, so the epoch count is scaled to a comparable number of steps;
  * their fine_tune.py applies the IV reward (which assumes raw log-IV) to standardised samples; here the
    samples are de-standardised before their reward is evaluated, on the Bajalica grid;
  * sampling uses DDPM over all 200 steps, as their config (SAMPLING_TIMESTEPS = TIMESTEPS).

Unconditional evaluation as for VolGAN and the Jin-Agarwal DDPM: every window's first 21 days condition the
22nd, `--per_day` surfaces each, against the full real cube; `--seeds` sampling seeds.
Run on Kaggle (needs `pip install ema-pytorch`). Output: results/spy/<tag>/{metrics.json, samples_*.npz, *.pt}
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / "baselines_src" / "volatility-surface-simulation"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT.parent / "baselines_src" / "ivs_path_generation" / "src"))
import config.config as C  # noqa: E402
from adapted_sequential_diffusion import (ConditionalTransformer, OnlineDDPMLoRAFineTuner,  # noqa: E402
                                          SequentialGaussianDiffusion, Trainer, make_arbitrage_reward_fn_iv)
from constructor_surface_cube import load_cube_npz  # noqa: E402
from niftyvol import protocol  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=6000, help="3 steps / epoch here (their 4,621 windows: 18 / epoch)")
ap.add_argument("--ft_steps", type=int, default=0, help="their reference: 200 (hours on a T4 for this grid)")
ap.add_argument("--ft_batch", type=int, default=32)
ap.add_argument("--ft_kl", type=float, default=0.1)
ap.add_argument("--ft_accum", type=int, default=1, help="micro-batches per update (their --grad_accum)")
ap.add_argument("--ft_chunk", type=int, default=256, help="transitions per KL backward (their --transition_chunk_size)")
ap.add_argument("--ft_minutes", type=float, default=150, help="time cap for fine-tuning; steps done are recorded")
ap.add_argument("--base_ckpt", default=None, help="load a trained base model (asd_base.pt) instead of training")
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--per_day", type=int, default=5)
ap.add_argument("--tag", default="asd", help="output folder results/spy/<tag>")
ap.add_argument("--max_cond", type=int, default=0, help="smoke tests only: limit the conditioning windows")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
t0 = time.time()
out = ROOT / "results" / "spy" / a.tag
out.mkdir(parents=True, exist_ok=True)
seed = C.set_seed(20260623)                                           # their reference-run seed

sc = load_cube_npz(ROOT / "data/external/spy_optionsdx/cube/vol_surface_spy_bajalica.npz")
cube = np.transpose(sc.cube, (2, 1, 0)) / 100.0                       # (dates, tau, m) decimals
dates = pd.to_datetime(np.asarray(sc.asof_dates))
m, tenor_days = np.asarray(sc.m_grid, float), np.asarray(sc.tenor_days, float)
tau = tenor_days / 365.0
n, lt, lk = cube.shape
px = pd.read_csv(ROOT / "data/external/spy_optionsdx/cube/spy_underlying.csv", index_col=0, parse_dates=True)["close"]
lr_ = np.r_[0.0, np.diff(np.log(px.reindex(dates).ffill().values))]
S = 22
state = np.stack([np.log(cube), np.broadcast_to(lr_[:, None, None], cube.shape)], 1)   # (dates, 2, tau, m)
win = np.stack([state[i:i + S] for i in range(n - S + 1)]).astype(np.float32)          # (N, 22, 2, tau, m)
data = torch.from_numpy(win)
mu, sd = data.mean(0, keepdim=True), data.std(0, keepdim=True)
sd = torch.where(sd == 0, torch.ones_like(sd), sd)
norm = (data - mu) / sd
shape = tuple(data.shape[2:])
print(f"windows {tuple(data.shape)}, device {dev}", flush=True)


def build():
    model = ConditionalTransformer(seq_len=S, dim=C.TRANSFORMER_DIM, depth=C.TRANSFORMER_LAYERS, heads=C.TRANSFORMER_HEADS,
                                   ff_mult=C.TRANSFORMER_FF_MULT, dropout=C.TRANSFORMER_DROPOUT, use_bos_token=C.USE_BOS_TOKEN,
                                   use_alibi=C.USE_ALIBI, alibi_slope=C.ALIBI_SLOPE, first_token_bias=C.FIRST_TOKEN_BIAS,
                                   state_shape=shape)
    return SequentialGaussianDiffusion(model, seq_len=S, timesteps=C.TIMESTEPS, sampling_timesteps=C.SAMPLING_TIMESTEPS,
                                       ddim_eta=C.DDIM_ETA, objective=C.OBJECTIVE, beta_schedule=C.BETA_SCHEDULE,
                                       auto_normalize=C.AUTO_NORMALIZE, state_shape=shape)


diffusion = build()
trainer = Trainer(diffusion, TensorDataset(norm), train_batch_size=min(C.BATCH_SIZE, len(norm)), train_lr=C.LEARNING_RATE,
                  train_epochs=a.epochs, adamw_weight_decay=C.WEIGHT_DECAY, cosine_scheduler=C.USE_COSINE_SCHEDULER,
                  warm_up=C.USE_WARM_UP, warmup_iters=C.WARMUP_STEPS, T_0=C.COSINE_CYCLE_LENGTH, T_mult=C.T_MULT,
                  eta_min=C.COSINE_LR_MIN, cosine_steps=C.COSINE_STEPS, gradient_accumulate_every=C.GRADIENT_ACCUMULATION,
                  ema_decay=C.EMA_DECAY, split_batches=C.SPLIT_BATCHES, save_and_sample_every=10 ** 9,
                  results_folder=str(out / "tb"), param_path="", amp=C.USE_AMP)
if a.base_ckpt:
    diffusion.load_state_dict(torch.load(ROOT / a.base_ckpt, map_location="cpu")["model"])
    diffusion = diffusion.to(dev).float().eval()
    print(f"loaded base model {a.base_ckpt}", flush=True)
else:
    trainer.train()
    diffusion = trainer.accelerator.unwrap_model(trainer.model).float().eval()
    torch.save({"model": diffusion.state_dict(), "mu": mu, "sd": sd}, out / "asd_base.pt")
    print(f"trained {trainer.step} steps in {(time.time()-t0)/60:.1f} min", flush=True)

real = cube
cond = norm[:a.max_cond or None]
mask = torch.zeros(S, dtype=torch.bool)
mask[:S - 1] = True


@torch.no_grad()
def generate(model, sd_):
    torch.manual_seed(sd_)
    gen = []
    for _ in range(a.per_day):
        for i in range(0, len(cond), 512):
            c = cond[i:i + 512].to(dev)
            x = model.sample(batch_size=len(c), conditioning=c, conditioning_mask=mask.to(dev), start_idx=S - 1, end_idx=S)
            x = x[:, -1].cpu() * sd[0, -1] + mu[0, -1]                 # de-standardise day 22
            gen.append(torch.exp(x[:, 0]).numpy())                     # (b, tau, m) implied vol
    return np.concatenate(gen).astype(np.float64)


def evaluate(model, name):
    res = []
    for s in range(a.seeds):
        g = generate(model, 100 + s)
        r = protocol.report(real, g, m, tau)
        r.update(protocol.compliance(g, tau, m))
        res.append(r)
        print(s, name, {k: round(v, 3) for k, v in r.items() if k in ("W1", "SWD", "MMD", "Q99", "discrete_all", "bajalica_all")}, flush=True)
        if s == 0:
            np.savez_compressed(out / f"samples_{name}.npz", iv=g[:2000])
    return {k: [float(np.mean([r[k] for r in res])), float(np.std([r[k] for r in res]))] for k in res[0]}


agg = {} if a.base_ckpt else {"ASD_base": evaluate(diffusion, "ASD_base")}
json.dump(agg, open(out / "metrics.json", "w"), indent=1)

# LoRA arbitrage fine-tuning (their fine_tune.py loop, reward on de-standardised log-IV on this grid)
if a.ft_steps > 0:
    their_reward = make_arbitrage_reward_fn_iv(m_grid=tuple(m), tau_grid=tuple(tau))
    mu_d, sd_d = mu.to(dev), sd.to(dev)
    tuner = OnlineDDPMLoRAFineTuner(diffusion, reward_fn=lambda x: their_reward(x * sd_d + mu_d), lr=1e-4,
                                    kl_weight=a.ft_kl, lora_rank=8, max_grad_norm=1.0, grad_checkpoint=True,
                                    transition_chunk_size=a.ft_chunk,
                                    device=dev, normalize_rewards=False)
    t1 = time.time()
    done = 0
    for step in range(1, a.ft_steps + 1):
        if (time.time() - t1) / 60 > a.ft_minutes:
            print(f"ft time cap reached after {done} steps", flush=True)
            break
        for micro in range(a.ft_accum):              # their fine_tune.py gradient accumulation
            st = tuner.step(a.ft_batch, zero_grad=(micro == 0), do_step=(micro == a.ft_accum - 1),
                            loss_scale=1.0 / a.ft_accum)
        done = step
        if step % 5 == 0 or step == 1:
            print(f"ft {step}: reward {st.reward_mean:.4f} kl {st.kl_loss:.4f} ({(time.time()-t1)/60:.1f} min)", flush=True)
    diffusion.eval()
    torch.save({"model": diffusion.state_dict(), "mu": mu, "sd": sd}, out / "asd_lora.pt")
    agg["ASD_LoRA"] = evaluate(diffusion, "ASD_LoRA")
agg["minutes"] = (time.time() - t0) / 60
agg["epochs"], agg["steps"], agg["ft_steps"] = a.epochs, trainer.step, a.ft_steps
agg["ft_batch"], agg["ft_accum"], agg["base_ckpt"] = a.ft_batch, a.ft_accum, a.base_ckpt
agg["ft_steps_done"] = done if a.ft_steps > 0 else 0
json.dump(agg, open(out / "metrics.json", "w"), indent=1)
print(json.dumps({n_: {k: round(v[0], 3) for k, v in r.items() if k in ("W1", "SWD", "MMD", "Q99", "discrete_all")}
                  for n_, r in agg.items() if isinstance(r, dict)}, indent=1))
