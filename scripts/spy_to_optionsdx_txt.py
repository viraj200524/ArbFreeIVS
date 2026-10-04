"""Convert the Kaggle SPY OptionsDX parquet files into OptionsDX monthly .txt files.

The official constructor of Bajalica et al. (ivs_path_generation/src/constructor_surface_cube.py,
`--input-format spx-txt`) reads monthly OptionsDX EOD text files with bracketed headers. This writes
data/external/spy_optionsdx/txt/spx_eod_YYYYMM.txt so their code runs unchanged on SPY.

    python scripts/spy_to_optionsdx_txt.py --years 2020 2021 2022 2023
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "external" / "spy_optionsdx"
OUT = SRC / "txt"

ap = argparse.ArgumentParser()
ap.add_argument("--years", nargs="+", type=int, default=[2020, 2021, 2022, 2023])
a = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)

for y in a.years:
    d = pd.read_parquet(SRC / f"spy_eod_{y}.parquet")
    d.columns = [c.strip().strip("[]").strip() for c in d.columns]
    d["QUOTE_DATE"] = pd.to_datetime(d["QUOTE_DATE"].astype(str).str.strip()).dt.strftime("%Y-%m-%d")
    month = pd.to_datetime(d["QUOTE_DATE"]).dt.strftime("%Y%m")
    for m, g in d.groupby(month):
        g = g.copy()
        g.columns = ["[" + c + "]" if i == 0 else " [" + c + "]" for i, c in enumerate(g.columns)]
        g.to_csv(OUT / f"spx_eod_{m}.txt", index=False)
    print(y, "done", d["QUOTE_DATE"].nunique(), "days")
print("files:", len(list(OUT.glob("*.txt"))))
