"""Download NSE F&O bhavcopies + daily index closes and keep only index-option rows.

Sources (official NSE archives, free and redistributable):
  * F&O bhavcopy, legacy format  (<= 2024-07-05):
      https://nsearchives.nseindia.com/content/historical/DERIVATIVES/YYYY/MON/foDDMONYYYYbhav.csv.zip
  * F&O bhavcopy, UDiFF format    (>= 2024-07-08):
      https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip
  * Index closes (NIFTY 50, NIFTY BANK, INDIA VIX):
      https://nsearchives.nseindia.com/content/indices/ind_close_all_DDMMYYYY.csv

Output: data/raw/fo_<SYMBOL>_<YEAR>.parquet (unified schema) and data/raw/index_close.parquet

Usage:  python scripts/download_nse.py --start 2019-01-01 --end 2026-09-25
"""
import argparse
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36",
      "Accept": "*/*"}
SYMBOLS = ("NIFTY", "BANKNIFTY")
UDIFF_START = date(2024, 7, 8)
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
RAW = ROOT / "data" / "raw"

UNIFIED = ["date", "symbol", "instrument", "expiry", "strike", "opt_type", "open", "high", "low",
           "close", "settle", "contracts", "value_lakh", "oi", "chg_oi", "underlying"]


def _get(url, retries=4):
    for k in range(retries):
        try:
            r = requests.get(url, headers=UA, timeout=30)
            if r.status_code == 404:
                return None
            if r.status_code == 200 and len(r.content) > 200:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(1.5 * (k + 1))
    return None


def fo_url(d: date) -> str:
    if d >= UDIFF_START:
        return f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    mon = d.strftime("%b").upper()
    return (f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d.year}/{mon}/"
            f"fo{d:%d}{mon}{d.year}bhav.csv.zip")


def parse_legacy(df: pd.DataFrame, d: date) -> pd.DataFrame:
    df = df[df["SYMBOL"].isin(SYMBOLS) & df["INSTRUMENT"].isin(["OPTIDX", "FUTIDX"])]
    out = pd.DataFrame({
        "date": pd.Timestamp(d), "symbol": df["SYMBOL"].values,
        "instrument": df["INSTRUMENT"].map({"OPTIDX": "OPT", "FUTIDX": "FUT"}).values,
        "expiry": pd.to_datetime(df["EXPIRY_DT"], format="%d-%b-%Y").values,
        "strike": df["STRIKE_PR"].astype(float).values, "opt_type": df["OPTION_TYP"].values,
        "open": df["OPEN"].values, "high": df["HIGH"].values, "low": df["LOW"].values,
        "close": df["CLOSE"].values, "settle": df["SETTLE_PR"].values,
        "contracts": df["CONTRACTS"].values, "value_lakh": df["VAL_INLAKH"].values,
        "oi": df["OPEN_INT"].values, "chg_oi": df["CHG_IN_OI"].values, "underlying": float("nan"),
    })
    return out


def parse_udiff(df: pd.DataFrame, d: date) -> pd.DataFrame:
    df = df[df["TckrSymb"].isin(SYMBOLS) & df["FinInstrmTp"].isin(["IDO", "IDF"])]
    # TtlTradgVol is in contracts, TtlTrfVal is notional in rupees (same as the legacy files)
    out = pd.DataFrame({
        "date": pd.Timestamp(d), "symbol": df["TckrSymb"].values,
        "instrument": df["FinInstrmTp"].map({"IDO": "OPT", "IDF": "FUT"}).values,
        "expiry": pd.to_datetime(df["XpryDt"]).values,
        "strike": df["StrkPric"].fillna(0).astype(float).values,
        "opt_type": df["OptnTp"].fillna("XX").values,
        "open": df["OpnPric"].values, "high": df["HghPric"].values, "low": df["LwPric"].values,
        "close": df["ClsPric"].values, "settle": df["SttlmPric"].values,
        "contracts": df["TtlTradgVol"].astype(float).values,
        "value_lakh": (df["TtlTrfVal"].astype(float) / 1e5).values,
        "oi": df["OpnIntrst"].values, "chg_oi": df["ChngInOpnIntrst"].values,
        "underlying": df["UndrlygPric"].astype(float).values,
    })
    return out


def fetch_fo(d: date):
    cache = CACHE / f"fo_{d:%Y%m%d}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    blob = _get(fo_url(d))
    if blob is None:
        return None
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw = pd.read_csv(z.open(z.namelist()[0]))
    raw.columns = [c.strip() for c in raw.columns]
    out = parse_udiff(raw, d) if d >= UDIFF_START else parse_legacy(raw, d)
    out = out[UNIFIED]
    out.to_parquet(cache, index=False)
    return out


def fetch_index(d: date):
    cache = CACHE / f"ind_{d:%Y%m%d}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    blob = _get(f"https://nsearchives.nseindia.com/content/indices/ind_close_all_{d:%d%m%Y}.csv")
    if blob is None:
        return None
    raw = pd.read_csv(io.BytesIO(blob))
    raw.columns = [c.strip() for c in raw.columns]
    keep = raw[raw["Index Name"].str.strip().str.upper().isin(["NIFTY 50", "NIFTY BANK", "INDIA VIX"])]
    keep = keep.drop_duplicates("Index Name")
    out = pd.DataFrame({"date": pd.Timestamp(d), "index": keep["Index Name"].str.strip().str.upper().values,
                        "open": pd.to_numeric(keep["Open Index Value"], errors="coerce").values,
                        "high": pd.to_numeric(keep["High Index Value"], errors="coerce").values,
                        "low": pd.to_numeric(keep["Low Index Value"], errors="coerce").values,
                        "close": pd.to_numeric(keep["Closing Index Value"], errors="coerce").values})
    out.to_parquet(cache, index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2026-09-25")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

    d0, d1 = date.fromisoformat(a.start), date.fromisoformat(a.end)
    days = [d0 + timedelta(i) for i in range((d1 - d0).days + 1)]
    days = [d for d in days if d.weekday() < 5]
    print(f"{len(days)} weekdays to fetch")

    fo, ind, n_ok = [], [], 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(lambda d: (fetch_fo(d), fetch_index(d)), d): d for d in days}
        for i, f in enumerate(as_completed(futs)):
            d = futs[f]
            try:
                x, y = f.result()
            except Exception as e:  # keep going; a single malformed file must not kill the run
                print("ERR", d, repr(e))
                continue
            if x is not None:
                fo.append(x)
                n_ok += 1
            if y is not None:
                ind.append(y)
            if i % 100 == 0:
                print(f"{i}/{len(days)} done, {n_ok} trading days", flush=True)

    fo = pd.concat(fo, ignore_index=True).sort_values(["date", "symbol", "instrument", "expiry", "strike"])
    ind = pd.concat(ind, ignore_index=True).sort_values(["date", "index"])
    for (sym, yr), g in fo.groupby([fo["symbol"], fo["date"].dt.year]):
        g.to_parquet(RAW / f"fo_{sym}_{yr}.parquet", index=False)
    ind.to_parquet(RAW / "index_close.parquet", index=False)
    print("trading days:", fo["date"].nunique(), "rows:", len(fo), "index rows:", len(ind))


if __name__ == "__main__":
    main()
