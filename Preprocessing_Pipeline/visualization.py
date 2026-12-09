"""Figures for the preprocessing report. Palette: Normal #257de0, Osteoporosis #00b894; ink #191919 / #666666."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

import config as C

COL = {'Normal': '#257de0', 'Osteoporosis': '#00b894'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.axisbelow': True, 'font.family': 'DejaVu Sans'})


def save(fig, name, dpi=170):
    fig.savefig(C.RESULTS_DIR / name, dpi=dpi, facecolor='white', bbox_inches='tight'); plt.close(fig)


def _show(ax, a, title=None, fs=6.5):
    ax.imshow(a, cmap='gray', vmin=0, vmax=255, interpolation='lanczos' if max(a.shape) > 400 else 'nearest')
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title, fontsize=fs, color=INK, pad=2)


def pick_examples(q, n=10, seed=C.RANDOM_SEED):
    """n images per class spread over the source formats: sort by pixel count and take evenly spaced ranks."""
    out = {}
    for c in C.PILOT_CLASSES:
        d = q[q.label == c].sort_values(['src_pixels', 'record_id']).reset_index(drop=True)
        idx = np.unique(np.linspace(0, len(d) - 1, n).round().astype(int))
        out[c] = d.loc[idx, 'record_id'].tolist()
    return out


def preprocessing_stages(examples, stages):
    """Rows = 5 stages per class, columns = 10 images. `stages[rid]` = dict stage -> (array, label)."""
    names = ['1  Original (as stored)', '2  Grayscale', '3  Knee-region crop', '4  Resized + padded (224)', '5  Final normalised (224)']
    keys = ['original', 'gray', 'crop', 'padded', 'final']
    n = max(len(v) for v in examples.values())
    fig = plt.figure(figsize=(1.32 * n + 1.3, 2 * 5 * 1.5 + 0.9))
    gs = fig.add_gridspec(11, n + 1, height_ratios=[1] * 5 + [0.18] + [1] * 5, width_ratios=[0.9] + [1] * n, hspace=0.32, wspace=0.06)
    for ci, c in enumerate(C.PILOT_CLASSES):
        r0 = 0 if ci == 0 else 6
        for si, (k, nm) in enumerate(zip(keys, names)):
            ax = fig.add_subplot(gs[r0 + si, 0]); ax.axis('off')
            ax.text(1, .5, nm.replace('  ', '\n', 1), ha='right', va='center', fontsize=7.2, color=INK)
            if si == 0:
                ax.text(1, 1.35, c, ha='right', va='bottom', fontsize=10, color=COL[c], fontweight='bold')
            for j, rid in enumerate(examples[c]):
                a, lab = stages[rid][k]
                ax2 = fig.add_subplot(gs[r0 + si, j + 1])
                _show(ax2, a, (f'{rid}\n' if si == 0 else '') + lab, fs=5.6)
    save(fig, 'preprocessing_visualization.png')


def original_vs_processed(pairs):
    """pairs: list of (rid, label, original array, final array, original dims str)."""
    n = len(pairs) // 2
    fig, axs = plt.subplots(4, n, figsize=(1.45 * n, 6.6))
    for ci, c in enumerate(C.PILOT_CLASSES):
        sub = [p for p in pairs if p[1] == c]
        for j, (rid, lab, o, f, dims) in enumerate(sub):
            _show(axs[2 * ci, j], o, f'{c} | {rid}\noriginal {dims}', fs=5.8)
            _show(axs[2 * ci + 1, j], f, 'processed 224x224', fs=5.8)
    fig.suptitle('Original radiographs and their final processed versions (primary pipeline: knee crop)', x=0.01, ha='left', fontsize=10, color=INK)
    fig.tight_layout(); save(fig, 'original_vs_processed.png')


def resolution_comparison(q):
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.1))
    specs = [('src_height', 'Original height (px)', True), ('src_width', 'Original width (px)', True),
             ('crop_side_src', 'Knee-crop size in source pixels', True), ('downsample_factor', 'Source pixels per output pixel', True)]
    rng = np.random.default_rng(1)
    for ax, (v, t, lg) in zip(axs, specs):
        for i, c in enumerate(C.PILOT_CLASSES):
            d = q.loc[q.label == c, v].values
            ax.scatter(i + rng.uniform(-.18, .18, len(d)), d, s=9, color=COL[c], alpha=.6, edgecolor='none')
            ax.hlines(np.median(d), i - .3, i + .3, color=INK, lw=1.4)
            med = np.median(d)
            ax.text(i + .32, med, f'{med:.0f}' if med >= 10 else f'{med:.1f}', fontsize=7, color=INK, va='center', ha='left')
        ax.set_xticks([0, 1], ['Normal', 'Osteoporosis']); ax.set_title(t, fontsize=8.5, loc='left', color=INK)
        if lg: ax.set_yscale('log')
        ax.grid(axis='x', visible=False); ax.set_xlim(-.6, 1.6)
    fig.suptitle('Resolution by class (276 pilot radiographs; bar = median)', x=0.01, ha='left', fontsize=10, color=INK)
    fig.tight_layout(); save(fig, 'image_resolution_comparison.png')


def brightness_contrast(q, example_triplets):
    """Top: class distributions before/after normalisation. Below: one example per class with the three intensity
    variants and their histograms."""
    fig = plt.figure(figsize=(11, 9.2))
    outer = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1], hspace=.42)
    top = outer[0].subgridspec(1, 4, wspace=.38)
    rng = np.random.default_rng(2)
    for k, (v, t) in enumerate([('content_brightness_mean', 'Original: mean intensity'), ('content_contrast_std', 'Original: intensity SD'),
                                ('final_mean', 'Processed: mean intensity'), ('final_std', 'Processed: intensity SD')]):
        ax = fig.add_subplot(top[0, k])
        for i, c in enumerate(C.PILOT_CLASSES):
            d = q.loc[q.label == c, v].values
            ax.scatter(i + rng.uniform(-.18, .18, len(d)), d, s=8, color=COL[c], alpha=.55, edgecolor='none')
            ax.hlines(np.median(d), i - .3, i + .3, color=INK, lw=1.4)
        ax.set_xticks([0, 1], ['Normal', 'Osteoporosis'], fontsize=7.5); ax.set_title(t, fontsize=8.5, loc='left', color=INK)
        ax.grid(axis='x', visible=False); ax.set_xlim(-.6, 1.6)
        ax.set_ylim(0, 255) if 'mean' in v else ax.set_ylim(0, 100)
    names = ['Original grayscale', 'Standardised (1-99 % window)', 'CLAHE (comparison only)']
    styles = [('-', INK2), ('-', '#257de0'), (':', '#f47230')]
    for ci, (c, rid, trip) in enumerate(example_triplets):
        row = outer[ci + 1].subgridspec(1, 5, width_ratios=[1, 1, 1, .15, 2.2], wspace=.08)
        for j, (a, nm) in enumerate(zip(trip, names)):
            _show(fig.add_subplot(row[0, j]), a, nm, fs=7.5)
        axh = fig.add_subplot(row[0, 4])
        for a, nm, (ls, col) in zip(trip, names, styles):
            h, e = np.histogram(a[a > 0], bins=32, range=(0, 255), density=True)
            axh.plot((e[1:] + e[:-1]) / 2, h, ls, lw=1.5, color=col, label=nm.split(' (')[0])
        axh.set_title(f'{c} | {rid}: intensity histograms (padding excluded)', fontsize=8.5, loc='left', color=COL[c])
        axh.legend(fontsize=7, frameon=False); axh.set_yticks([]); axh.set_xlim(0, 255); axh.set_xlabel('intensity', fontsize=7.5)
    fig.suptitle('Brightness and contrast before and after intensity normalisation (content region only)', x=0.01, ha='left', fontsize=10, color=INK)
    save(fig, 'brightness_contrast_comparison.png')


def class_grid(paths_by_class, n=16):
    fig, axs = plt.subplots(4, 8, figsize=(10, 5.7), gridspec_kw={'wspace': .06, 'hspace': .28})
    for ci, c in enumerate(C.PILOT_CLASSES):
        for j, (rid, p) in enumerate(paths_by_class[c][:n]):
            ax = axs[2 * ci + j // 8, j % 8]
            with Image.open(p) as im:
                _show(ax, np.asarray(im), rid, fs=6)
        axs[2 * ci, 0].text(-0.12, 0, c, transform=axs[2 * ci, 0].transAxes, rotation=90, ha='right', va='center', fontsize=10, color=COL[c], fontweight='bold')
    fig.suptitle('Processed pilot images (224x224, primary pipeline), 16 per class', x=0.01, y=.97, ha='left', fontsize=10, color=INK)
    save(fig, 'class_sample_grid.png')


def split_distribution(dist):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3))
    splits = ['train', 'validation', 'test']
    x = np.arange(3); w = .36
    for i, c in enumerate(C.PILOT_CLASSES):
        v = [int(dist[(dist.split == s) & (dist['class'] == c)]['count'].iloc[0]) for s in splits]
        b = axs[0].bar(x + (i - .5) * w, v, w, color=COL[c], label=c)
        for bb, vv in zip(b, v): axs[0].text(bb.get_x() + bb.get_width() / 2, vv + 1.5, str(vv), ha='center', fontsize=8, color=INK)
        p = [float(dist[(dist.split == s) & (dist['class'] == c)]['percent_within_split'].iloc[0]) for s in splits]
        b2 = axs[1].bar(x + (i - .5) * w, p, w, color=COL[c])
        for bb, vv in zip(b2, p): axs[1].text(bb.get_x() + bb.get_width() / 2, vv + 1, f'{vv:.1f}%', ha='center', fontsize=7.5, color=INK)
    for ax, t in zip(axs, ['Distinct radiographs per split', 'Class share within each split (%)']):
        ax.set_xticks(x, ['Train', 'Validation', 'Test']); ax.set_title(t, fontsize=9, loc='left', color=INK); ax.grid(axis='x', visible=False)
    axs[0].legend(frameon=False, fontsize=8); axs[1].set_ylim(0, 70)
    fig.suptitle(f'Group-aware stratified split (seed {C.RANDOM_SEED})', x=0.01, ha='left', fontsize=10, color=INK)
    fig.tight_layout(); save(fig, 'dataset_split_distribution.png')


def crop_review_sheet(items, name='crop_review_sheet.png', cols=16, T=110):
    """All processed knee crops in one sheet (used for the visual crop review)."""
    from PIL import ImageDraw
    rows = int(np.ceil(len(items) / cols))
    S = Image.new('RGB', (cols * T, rows * (T + 12)), 'white'); d = ImageDraw.Draw(S)
    for i, (rid, p, used) in enumerate(items):
        with Image.open(p) as im:
            t = im.convert('RGB').resize((T, T))
        if not used:
            ImageDraw.Draw(t).rectangle([0, 0, T - 1, T - 1], outline=(220, 40, 40), width=3)
        x, y = (i % cols) * T, (i // cols) * (T + 12)
        S.paste(t, (x, y + 12)); d.text((x + 2, y), rid, fill=(0, 0, 0))
    S.save(C.RESULTS_DIR / name)
