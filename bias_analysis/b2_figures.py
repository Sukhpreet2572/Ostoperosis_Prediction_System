"""Scatter and probe figures for the bias analysis. Called by b2_analysis.py; can also run on its own
(python bias_analysis/b2_figures.py) to redraw these two figures from the saved CSVs without recomputing anything."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'Dataset_Bias_Analysis'; FIG = OUT / 'figures'
CLASSES = ['Normal', 'Osteopenia', 'Osteoporosis']
COL = {'Normal': '#257de0', 'Osteopenia': '#f47230', 'Osteoporosis': '#00b894'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'axes.axisbelow': True})


def save(fig, name): fig.tight_layout(); fig.savefig(FIG / name, dpi=170, facecolor='white'); plt.close(fig)


def dimensions_scatter(Rr):
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for c, mk in zip(CLASSES, ['o', 's', '^']):
        d = Rr[Rr.label == c]
        jit = np.random.default_rng(1).normal(0, .012, (2, len(d)))
        ax.scatter(d.width * 10 ** jit[0], d.height * 10 ** jit[1], s=22, marker=mk, color=COL[c], alpha=.75, edgecolor='white',
                   linewidth=.6, label=f'{c} (n={len(d)})')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Width (px, log scale)'); ax.set_ylabel('Height (px, log scale)')
    ax.legend(frameon=False, loc='upper left'); ax.set_title('Image dimensions of the 505 distinct radiographs (small jitter added)', loc='left', color=INK)
    arrow = dict(arrowstyle='-', color=INK2, lw=.6, shrinkA=0, shrinkB=6)
    for (w_, h_, t_, off) in [(4360, 5320, '4360x5320 (Osteopenia only)', (-150, 4)), (4860, 3988, '4860x3988 (Osteopenia only)', (-150, -22)),
                              (1024, 1024, '1024x1024 (all classes)', (18, 22))]:
        ax.annotate(t_, (w_, h_), xytext=off, textcoords='offset points', fontsize=7, color=INK2, arrowprops=arrow)
    save(fig, 'dimensions_scatter.png')


def probe_chart(PROBE):
    pa = PROBE[PROBE.dataset == 'All 505 distinct radiographs'].sort_values('balanced_accuracy_mean')
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    y = np.arange(len(pa))
    ax.barh(y, pa.balanced_accuracy_mean, xerr=pa.balanced_accuracy_sd, color='#257de0', height=.6, error_kw=dict(ecolor=INK2, lw=.8, capsize=2))
    ax.axvline(1 / 3, color=INK2, ls='--', lw=1)
    ax.text(1 / 3 + .008, -.85, 'chance = 0.33', fontsize=7, color=INK2, va='center')
    for yi, v, sd in zip(y, pa.balanced_accuracy_mean, pa.balanced_accuracy_sd):
        ax.text(v + sd + .015, yi, f'{v:.2f}', va='center', fontsize=7.5, color=INK)
    ax.set_yticks(y, pa.feature_family, fontsize=7.5); ax.set_ylim(-1.2, len(pa) - .4); ax.set_xlim(0, 1.0)
    ax.set_xlabel('Balanced accuracy, random-forest probe (5x5-fold CV, mean +/- SD)')
    fig.suptitle('Class prediction from non-anatomical features only (505 distinct radiographs)', x=.01, ha='left', color=INK, fontsize=10)
    ax.grid(axis='y', visible=False)
    save(fig, 'shortcut_probe.png')


if __name__ == '__main__':
    M = pd.read_csv(OUT / 'image_presentation_manifest.csv')
    dimensions_scatter(M[M.is_group_representative])
    probe_chart(pd.read_csv(OUT / 'shortcut_probe_results.csv'))
    print('figures redrawn')
