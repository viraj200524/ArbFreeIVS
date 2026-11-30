"""Risk figure of the research article: 99% VaR forecasts of the time-ordered protocol.

Plots realised P&L and the 99% VaR of the memoryless and 21-day history Exact LFM models (time-ordered
protocol) and of filtered historical simulation, for the short straddle and the calendar book.

Usage (from the repository root): python paper/springer_nature/tools/plot_risk.py
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / 'figures' / 'fig_risk.png'

mem = np.load(ROOT / 'results/verified/memoryless_seed0/forecasts.npz', allow_pickle=True)
his = np.load(ROOT / 'results/verified/history_seed0/forecasts.npz', allow_pickle=True)
bench = np.load(ROOT / 'docs/independent_audit/evidence/risk_all_c5a5ee1.npz', allow_pickle=True)
i_fhs = list(bench['methods']).index('FHS')
assert np.array_equal(mem['days'], bench['days']), 'test origins differ'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#52606D', 'axes.linewidth': 0.7,
                     'xtick.color': '#52606D', 'ytick.color': '#52606D'})
fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
series = [('Realised P&L', None, dict(color='#BCC4CC', lw=0.7)),
          ('Exact LFM, memoryless', (mem, 0), dict(color='#1F4E79', lw=0.9)),
          ('Exact LFM, 21-day history', (his, 0), dict(color='#C2672B', lw=0.9)),
          ('Filtered historical simulation', (bench, i_fhs), dict(color='#1F2933', lw=0.8, ls=(0, (3, 1.5))))]
for ax, book, title in zip(axes, (0, 2), ('(a) Short one-month straddle', '(b) 3M/1M calendar spread')):
    for label, src, style in series:
        if src is None:
            y = mem['REAL'][:, book]
        else:
            z, m = src
            y = -z['VE'][:, book, m, 0]
        ax.plot(y, label=label, **style)
    ax.set_title(title, loc='left', fontsize=9)
    ax.set_ylabel('Index points')
    ax.grid(axis='y', color='#E4E7EB', lw=0.6)
axes[1].set_xlabel('Test origin (trading days from 1 July 2024)')
axes[0].legend(ncol=4, fontsize=7, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.12))
fig.tight_layout()
fig.savefig(OUT, dpi=300)
print('wrote', OUT)
