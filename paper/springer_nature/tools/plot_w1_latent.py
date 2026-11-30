"""Latent-dimension sweep on the base paper's held-out protocol, one panel per market.

Every series uses the same convention: a line with markers at the four latent dimensions of the base paper's grid.
Base-paper models: W1 averaged over beta at each latent dimension. Exact LFM and the training set do not depend
on the base paper's latent dimension (one configuration fixed in advance; z = 6), so their lines are flat.
Lower is better.

Usage (from the repository root): python paper/springer_nature/tools/plot_w1_latent.py
"""
import importlib.util
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / 'figures' / 'fig_bp_w1_latent.png'
spec = importlib.util.spec_from_file_location('bp', ROOT / 'scripts' / 'make_results_basepaper.py')
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)

LAT = [3, 5, 10, 15]
NAVY, INK, LINE = '#1F4E79', '#1F2933', '#52606D'
# base-paper models: muted, distinct colours and markers; ours: navy
BASE = [('CTMC-CVAE (VIX)', 'CVAE', 'NJZB', '#C2672B', 'o'),
        ('CTMC-VAE', 'VAE', 'NJZB', '#8C5A3C', 's'),
        ('DE-JD-VAE', 'VAE', 'DEJD', '#B8913A', '^'),
        ('GM-JD-VAE', 'VAE', 'GMJD', '#6B8E5A', 'v'),
        ('CGMY/KoBoL-VAE', 'VAE', 'CGMY', '#7A6A9A', 'D'),
        ('IV-VAE', 'VAE', 'IV', '#9AA5B1', 'X'),
        ('PCA+KDE', 'PCA', 'NJZB', '#5F8A9A', 'P')]


def ours(R, conditional):
    for model, names in bp.ours_rows(R, conditional).items():
        if 'x3' in model:
            return bp.agg(R, names)[0]
    raise KeyError('Exact LFM eSSVIx3')


plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': LINE, 'axes.linewidth': 0.7,
                     'xtick.color': LINE, 'ytick.color': LINE, 'axes.titlesize': 9})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
style = dict(lw=1.3, ms=4.5)
for ax, mk, letter in zip(axes, bp.MARKETS, 'ab'):
    R = bp.load_bp(mk)
    for label, kind, fam, colour, marker in BASE:
        by_z, _ = bp.grid_rows(R, kind, fam, 'kde') if kind == 'PCA' else bp.grid_rows(R, kind, fam)
        ax.plot(LAT, [by_z.get(z, np.nan) for z in LAT], '-', marker=marker, color=colour, label=label, **style)
    ax.plot(LAT, [R['Empirical']['W1_ning'][0]] * 4, '-', marker='o', color=INK, mfc='white', label='Training set', **style)
    ax.plot(LAT, [ours(R, False)] * 4, '-', marker='D', color=NAVY, mfc='white', label='Exact LFM (ours)', lw=1.8, ms=4.5)
    ax.plot(LAT, [ours(R, True)] * 4, '-', marker='D', color=NAVY, label='Exact LFM + VIX (ours)', lw=1.8, ms=4.5)
    ax.set_xticks(LAT)
    ax.set_xlabel('latent dimension')
    ax.set_ylabel('$W_1$ to held-out test surfaces (vol. pts)')
    ax.set_title(f'({letter}) {mk.upper()}', loc='left')
    ax.grid(axis='y', color='#E4E7EB', lw=0.6)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=5, fontsize=7, frameon=False, columnspacing=1.2, handlelength=2.2)
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(OUT, dpi=300)
print('wrote', OUT)
