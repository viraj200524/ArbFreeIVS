"""Paper figures for the dataset: IV level vs India VIX, smiles on a calm and a crisis day, input audit."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P, FIG = ROOT / "data" / "processed", ROOT / "figures"
FIG.mkdir(exist_ok=True)

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]   # ordinal: 1W -> 6M
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 320, "axes.axisbelow": True, "font.family": "DejaVu Sans"})

z = np.load(P / "surfaces_NIFTY.npz", allow_pickle=True)
iv, dates, tenor_days, x = z["iv"], pd.to_datetime(z["dates"]), z["tenor_days"], z["x_grid"]
feat = pd.read_parquet(P / "features_NIFTY.parquet").set_index("date")
audit = json.load(open(P / "audit_NIFTY.json"))
names = ["1W", "2W", "1M", "2M", "3M", "6M"]

fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
# (a) 1M ATM IV and India VIX — same unit (annualised vol, %), one axis
a = ax[0]
a.plot(dates, iv[:, 2, 5] * 100, color=BLUE, lw=1.0, label="NIFTY 1M ATM implied vol")
a.plot(dates, feat["vix"].reindex(dates).values * 100, color=ORANGE, lw=1.0, alpha=0.9, label="India VIX")
a.set_ylabel("annualised volatility (%)")
a.set_title(f"(a) level: corr = {audit['corr_vix_atm1M']:.3f}", loc="left", fontsize=9, color=INK)
a.legend(loc="upper left", bbox_to_anchor=(0.18, 1.0))
a.axvline(pd.Timestamp("2024-07-01"), color=INK2, lw=0.8, ls="--")
a.text(pd.Timestamp("2024-08-15"), a.get_ylim()[1] * 0.93, "test period", color=INK2, fontsize=7.5)

# (b, c) smiles by tenor on a calm day and on the COVID crash
for j, (day, title) in enumerate([("2023-11-15", "(b) calm day"), ("2020-03-17", "(c) crisis day")]):
    a = ax[1 + j]
    i = int(np.argmin(np.abs(dates - pd.Timestamp(day))))
    for t in range(len(tenor_days)):
        a.plot(x, iv[i, t] * 100, color=RAMP[t], lw=1.6, marker="o", ms=2.5, label=names[t])
    a.set_xlabel(r"moneyness $x = \log(K/F)/\sqrt{\tau}$")
    a.set_title(f"{title}: {dates[i].date()}", loc="left", fontsize=9, color=INK)
    if j == 0:
        a.set_ylabel("implied vol (%)")
        a.legend(ncol=2, fontsize=7.5, loc="upper right", title="tenor", title_fontsize=7.5)
fig.tight_layout()
fig.savefig(FIG / "fig_data_overview.png")

# input audit by year: share of complete gridded surfaces passing each test
by = audit["grid_battery_by_year"]
yrs = list(by)
fig, a = plt.subplots(figsize=(5.2, 2.6))
w = 0.26
for n, (key, col, lab) in enumerate([("butterfly", BLUE, "butterfly"), ("calendar", ORANGE, "calendar"),
                                     ("all", AQUA, "all static tests")]):
    a.bar(np.arange(len(yrs)) + (n - 1) * w, [100 * (1 - by[y][key]) for y in yrs], width=w - 0.03,
          color=col, label=lab)
a.set_xticks(np.arange(len(yrs)), yrs)
a.set_ylabel("market surfaces violating (%)")
a.set_title(f"Input audit: raw quote slices violating = {100*audit['raw_slice_violation_rate']['any']:.0f}%",
            loc="left", fontsize=9, color=INK)
a.legend(ncol=3, fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "fig_input_audit.png")
print("saved", sorted(p.name for p in FIG.iterdir()))
