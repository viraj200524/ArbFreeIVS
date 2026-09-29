"""Build cleaned quotes, SVI slices and gridded IV surfaces for one symbol; save to data/processed.

Days are independent, so the work is split by calendar year across processes.
"""
import argparse
import glob
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from niftyvol.surface import build, SurfaceConfig  # noqa: E402


def one_year(args):
    symbol, f = args
    warnings.filterwarnings("ignore")
    raw = pd.read_parquet(f)
    ind = pd.read_parquet(ROOT / "data/raw/index_close.parquet")
    name = {"NIFTY": "NIFTY 50", "BANKNIFTY": "NIFTY BANK"}[symbol]
    spot = ind[ind["index"] == name].set_index("date")["close"]
    return build(raw, spot, SurfaceConfig(), log_every=50)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NIFTY")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    OUT = ROOT / "data" / "processed"
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(ROOT / f"data/raw/fo_{a.symbol}_*.parquet")))
    t0 = time.time()
    with Pool(a.procs) as pool:
        parts = pool.map(one_year, [(a.symbol, f) for f in files])
    res = {k: pd.concat([p[k] for p in parts], ignore_index=True) for k in ("quotes", "forwards", "slices")}
    for k in ("iv", "extrap", "dates"):
        res[k] = np.concatenate([p[k] for p in parts])
    print("built in", round(time.time() - t0), "s; days", len(res["dates"]), flush=True)
    res["quotes"].to_parquet(OUT / f"quotes_{a.symbol}.parquet", index=False)
    res["forwards"].to_parquet(OUT / f"forwards_{a.symbol}.parquet", index=False)
    res["slices"].to_parquet(OUT / f"slices_{a.symbol}.parquet", index=False)
    np.savez_compressed(OUT / f"surfaces_{a.symbol}.npz", iv=res["iv"], extrap=res["extrap"], dates=res["dates"],
                        tenor_days=parts[0]["tenor_days"], x_grid=parts[0]["x_grid"])
