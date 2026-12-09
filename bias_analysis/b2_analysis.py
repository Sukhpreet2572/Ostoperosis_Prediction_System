"""B2: presentation classification, bias statistics, shortcut probes, subset feasibility.
Reads Cleaned_Dataset (read-only) + B1 features; writes only to Dataset_Bias_Analysis/.
No ResNet-50 is trained. The shortcut probes are small random-forest classifiers on
NON-ANATOMICAL presentation features only, used to measure shortcut risk."""
from pathlib import Path
import json, warnings
import numpy as np, pandas as pd, cv2
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.feature_selection import mutual_info_classif
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore', category=UserWarning)
BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'Dataset_Bias_Analysis'; WORK = OUT / '_work'; FIG = OUT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
CLASSES = ['Normal', 'Osteopenia', 'Osteoporosis']
COL = {'Normal': '#257de0', 'Osteopenia': '#f47230', 'Osteoporosis': '#00b894'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
SEED = 20261208

F = pd.read_pickle(WORK / 'features.pkl')
F = F.merge(pd.read_csv(WORK / 'review_index.csv'), on='record_id', how='left')
F = F.rename(columns={'mode_y': 'pil_mode', 'presentation': 'presentation_cleaning_stage'}).drop(columns=['mode_x'], errors='ignore')

# ---------------- upsampling fingerprint (cached) ----------------
cache = WORK / 'upsample_residual.csv'
if cache.exists():
    up = pd.read_csv(cache)
else:
    vals = []
    for r in F.itertuples():
        g = cv2.imdecode(np.fromfile(BASE / r.cleaned_path, np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        h, w = g.shape
        if min(h, w) < 64: vals.append(np.nan); continue
        d = cv2.resize(g, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        u = cv2.resize(d, (w // 2 * 2, h // 2 * 2), interpolation=cv2.INTER_CUBIC)
        vals.append(float(np.abs(g[:h // 2 * 2, :w // 2 * 2] - u).mean() / (g.std() + 1e-6) * 100))
    up = pd.DataFrame({'record_id': F.record_id, 'upsample_residual': vals}); up.to_csv(cache, index=False)
F = F.merge(up, on='record_id')

# ---------------- Task 1: view classification ----------------
# Visual review (blind to class) of all 505 group representatives on numbered contact sheets
# (review_idx V001-V505), plus full-resolution close-ups of ambiguous cases.
VISUAL = {  # review_idx: (view, confidence, note)
    'V309': ('bilateral', 'high', 'automatic heuristic said single; visual review: two knees side by side'),
    'V041': ('bilateral', 'medium', 'bilateral; one knee partly outside the field / heavy top artefact'),
    'V087': ('bilateral', 'medium', 'bilateral; atypical appearance (distal femora, unusual texture/exposure)'),
    'V148': ('bilateral', 'medium', 'bilateral; small field inside large black padding'),
    'V276': ('single_knee', 'medium', 'single knee; partial anatomy (joint at lower edge, proximal tibia cut off)'),
    'V277': ('single_knee', 'medium', 'single knee; small field inside large padding'),
    'V362': ('single_knee', 'medium', 'single knee; joint near lower edge, mostly femur shown'),
    'V454': ('single_knee', 'medium', 'single knee; tilted framing with large top/bottom padding'),
}
# every other representative: visual review agreed with the automatic label (no lateral/oblique projections seen)
F['view_final'] = F.view_auto; F['view_confidence'] = 'high'; F['view_method'] = ''; F['view_note'] = ''
rep = F.is_group_representative
F.loc[rep, 'view_method'] = 'blind visual review of representative (agrees with heuristic)'
for v, (view, conf, note) in VISUAL.items():
    m = F.review_idx == v
    assert m.sum() == 1, v
    F.loc[m, ['view_final', 'view_confidence', 'view_note']] = [view, conf, note]
    F.loc[m, 'view_method'] = 'blind visual review (close-up)' + ('; overrides heuristic' if view != F.loc[m, 'view_auto'].iloc[0] else '')
# non-representatives inherit from their group's representative (same radiograph: resized/cropped copy)
rv = F[rep].set_index('split_group_id')[['view_final', 'view_confidence', 'view_note']]
nr = ~rep
F.loc[nr, 'view_final'] = F.loc[nr, 'split_group_id'].map(rv.view_final)
F.loc[nr, 'view_confidence'] = F.loc[nr, 'split_group_id'].map(rv.view_confidence)
F.loc[nr, 'view_note'] = F.loc[nr, 'split_group_id'].map(rv.view_note)
F.loc[nr, 'view_method'] = 'inherited from group representative (same radiograph); heuristic ' + np.where(
    F.loc[nr, 'view_auto'] == F.loc[nr, 'view_final'], 'agrees', 'DISAGREES')

# ---------------- derived presentation variables ----------------
F['dims'] = F.width.astype(str) + 'x' + F.height.astype(str)
F['log10_pixels'] = np.log10(F.width * F.height)
F['total_pixels'] = F.width * F.height
F['aspect_band'] = pd.cut(F.aspect_ratio, [0, .45, .6, .9, 1.1, 10], labels=['<0.45 (tall)', '0.45-0.6', '0.6-0.9', '0.9-1.1 (square)', '>1.1 (wide)']).astype(str)
F['resolution_band'] = pd.cut(F.total_pixels / 1e6, [0, .05, .6, 2, 8, 100], labels=['<0.05 MP', '0.05-0.6 MP', '0.6-2 MP', '2-8 MP', '>8 MP']).astype(str)
F['is_128x256'] = F.dims == '128x256'
F['upsampled_2x_suspected'] = F.upsample_residual < 0.7  # below min of every Normal (0.74) and Osteoporosis (0.77) file; see report
F['bits_per_pixel'] = F.size_bytes * 8 / F.total_pixels
F['dpi_tag'] = F.dpi.replace('', 'none')
F['has_calibration_disc_proxy'] = F.round_bright_objects > 0
F['heavy_padding'] = F.border_max >= 0.15

# ---------------- manual review list ----------------
R = F[rep].copy()
q = {k: R[k].quantile(v) for k, v in [('contrast_std', .02), ('laplacian_var_512', .02), ('brightness_mean', .01)]}
qh = {'brightness_mean': R.brightness_mean.quantile(.99)}
reasons = {i: [] for i in F.index}
for i, r in F.iterrows():
    if r.view_confidence != 'high': reasons[i].append(f'view uncertain ({r.view_confidence}): {r.view_note}')
    elif r.view_note: reasons[i].append(f'view corrected: {r.view_note}')
    if r.border_max >= 0.30: reasons[i].append(f'heavy padding/border ({r.border_max:.0%} of one dimension)')
    if r.contrast_std <= q['contrast_std']: reasons[i].append(f'very low contrast (SD {r.contrast_std:.1f})')
    if r.laplacian_var_512 <= q['laplacian_var_512']: reasons[i].append('very low sharpness (Laplacian variance, bottom 2%)')
    if r.brightness_mean <= q['brightness_mean'] or r.brightness_mean >= qh['brightness_mean']: reasons[i].append(f'extreme mean brightness ({r.brightness_mean:.0f})')
    if r.is_group_representative is False and r.view_auto != r.view_final: reasons[i].append('heuristic disagrees with group view')
F['manual_review_flag'] = [bool(reasons[i]) for i in F.index]
F['manual_review_reason'] = ['; '.join(reasons[i]) for i in F.index]

# ---------------- Task 4: subsets ----------------
native_shared = {'1024x1024', '2180x2660', '2660x2180', '2430x1994'}
def sub_reason(r, target):
    if r.view_final != target:
        return f"view is {r.view_final.replace('_', '-')}, not {target.replace('_', '-')}"
    return ''
F['single_knee_subset'] = F.view_final == 'single_knee'
F['single_knee_subset_exclusion_reason'] = [sub_reason(r, 'single_knee') for r in F.itertuples()]
F['bilateral_subset'] = F.view_final == 'bilateral'
F['bilateral_subset_exclusion_reason'] = [sub_reason(r, 'bilateral') for r in F.itertuples()]
# format-matched bilateral subset: bilateral images whose native pixel format occurs in >=2 classes
F['bilateral_format_matched'] = F.bilateral_subset & F.dims.isin(native_shared)
F['bilateral_format_matched_exclusion_reason'] = np.where(~F.bilateral_subset, F.bilateral_subset_exclusion_reason,
                                                         np.where(F.bilateral_format_matched, '', 'pixel format ' + F.dims + ' occurs in one class only (class-specific format)'))
# single-knee, Normal vs Osteoporosis, overlapping formats (Osteopenia single-knee images are all one class-specific 4860x3988 format)
sk = F[F.single_knee_subset & F.is_group_representative]
shared_sk = set(sk.groupby('dims')['label'].nunique().loc[lambda s: s >= 2].index)
F['single_knee_presentation_overlap'] = F.single_knee_subset & (F.label != 'Osteopenia')

def counts(mask):
    d = F[mask & F.is_group_representative].label.value_counts().reindex(CLASSES, fill_value=0)
    f = F[mask].label.value_counts().reindex(CLASSES, fill_value=0)
    return d, f

SUBSETS = [('All retained', F.label.notna(), 'all 505 distinct radiographs'),
           ('Single-knee only', F.single_knee_subset, 'view_final = single_knee'),
           ('Bilateral only', F.bilateral_subset, 'view_final = bilateral'),
           ('Bilateral, format-matched', F.bilateral_format_matched, 'bilateral and native pixel format shared by >=2 classes (1024x1024, 2180x2660, 2660x2180, 2430x1994)'),
           ('Single-knee, Normal vs Osteoporosis', F.single_knee_presentation_overlap, 'single-knee; Osteopenia excluded because all 53 of its single-knee images are large Osteopenia-only formats (45 at 4860x3988) carrying the 2x-upsampling fingerprint')]
sub_rows = []
for name, mask, rule in SUBSETS:
    d, f = counts(mask)
    sub_rows.append({'subset': name, 'rule': rule, **{f'{c}_distinct': int(d[c]) for c in CLASSES}, 'total_distinct': int(d.sum()),
                     **{f'{c}_files': int(f[c]) for c in CLASSES}, 'min_class_distinct': int(d[d > 0].min()) if (d > 0).any() else 0,
                     'imbalance_ratio_max_min': round(d.max() / max(d[d > 0].min(), 1), 2) if (d > 0).sum() else np.nan,
                     'classes_present': int((d > 0).sum())})
# derived per-knee potential (if bilateral images were split into two single-knee halves) - NOT independent knees
d_s, _ = counts(F.single_knee_subset); d_b, _ = counts(F.bilateral_subset)
sub_rows.append({'subset': 'Potential per-knee set (single + 2 x bilateral halves)', 'rule': 'hypothetical; halves of one bilateral image are the same patient and must share a split group',
                 **{f'{c}_distinct': int(d_s[c] + 2 * d_b[c]) for c in CLASSES}, 'total_distinct': int((d_s + 2 * d_b).sum()),
                 **{f'{c}_files': np.nan for c in CLASSES}, 'min_class_distinct': int((d_s + 2 * d_b).min()),
                 'imbalance_ratio_max_min': round((d_s + 2 * d_b).max() / (d_s + 2 * d_b).min(), 2), 'classes_present': 3})
SUB = pd.DataFrame(sub_rows)

# ---------------- Tasks 2-3: statistics ----------------
def cramers_v(t):
    chi2, p, dof, _ = stats.chi2_contingency(t)
    n = t.values.sum(); k = min(t.shape) - 1
    return chi2, p, (np.sqrt(chi2 / (n * k)) if k > 0 else np.nan)


CONT = [('width', 'Dimensions'), ('height', 'Dimensions'), ('aspect_ratio', 'Dimensions'), ('total_pixels', 'Dimensions'),
        ('bits_per_pixel', 'File format/encoding'), ('jpeg_quality', 'File format/encoding'),
        ('border_max', 'Borders'), ('border_sides', 'Borders'), ('edge_mean', 'Borders'),
        ('corner_mean', 'Background'), ('zero_frac', 'Background'), ('background_noise_std', 'Background'), ('p05', 'Background'),
        ('upsample_residual', 'Acquisition/processing artefacts'), ('laplacian_var_512', 'Acquisition/processing artefacts'),
        ('bright_small_objects', 'Acquisition/processing artefacts'), ('white_frac', 'Acquisition/processing artefacts'),
        ('color_channel_diff', 'Acquisition/processing artefacts'),
        ('brightness_mean', 'Global intensity (may partly reflect anatomy)'), ('contrast_std', 'Global intensity (may partly reflect anatomy)')]
CAT = [('view_final', 'View'), ('orientation', 'Orientation'), ('fmt', 'File format/encoding'), ('pil_mode', 'File format/encoding'),
       ('has_exif', 'File format/encoding'), ('dpi_tag', 'File format/encoding'), ('resolution_band', 'Dimensions'), ('aspect_band', 'Dimensions'),
       ('is_128x256', 'Dimensions'), ('border_colour', 'Borders'), ('heavy_padding', 'Borders'), ('has_calibration_disc_proxy', 'Acquisition/processing artefacts'),
       ('upsampled_2x_suspected', 'Acquisition/processing artefacts')]
VIEWS = {'distinct_radiographs_505': F[rep], 'all_files_799': F, 'single_knee_distinct': F[rep & F.single_knee_subset]}
bias_rows, dist_rows = [], []
for vname, d in VIEWS.items():
    y = d.label.map({c: i for i, c in enumerate(CLASSES)}).values
    for var, fam in CONT:
        x = d[var].astype(float)
        grp = [x[d.label == c].dropna() for c in CLASSES]
        ok = [g for g in grp if len(g) > 0]
        try:
            H, p = stats.kruskal(*ok) if len(ok) >= 2 and len(set(np.concatenate(ok))) > 1 else (np.nan, np.nan)
        except ValueError:
            H, p = np.nan, np.nan
        n = sum(len(g) for g in ok); eps = (H - len(ok) + 1) / (n - len(ok)) if not np.isnan(H) else np.nan
        mi = mutual_info_classif(x.fillna(-1).values.reshape(-1, 1), y, random_state=SEED)[0]
        row = {'dataset_view': vname, 'family': fam, 'variable': var, 'type': 'continuous', 'n': n, 'test': 'Kruskal-Wallis',
               'statistic': H, 'p_value': p, 'effect_size': eps, 'effect_measure': 'epsilon-squared', 'mutual_information_bits': mi / np.log(2)}
        for c, g in zip(CLASSES, grp):
            row.update({f'{c}_n': len(g), f'{c}_median': g.median() if len(g) else np.nan, f'{c}_q25': g.quantile(.25) if len(g) else np.nan,
                        f'{c}_q75': g.quantile(.75) if len(g) else np.nan, f'{c}_min': g.min() if len(g) else np.nan, f'{c}_max': g.max() if len(g) else np.nan})
        bias_rows.append(row)
    for var, fam in CAT:
        t = pd.crosstab(d[var].astype(str), d.label).reindex(columns=CLASSES, fill_value=0)
        if t.shape[0] >= 2:
            chi2, p, v = cramers_v(t)
        else:
            chi2, p, v = np.nan, np.nan, np.nan
        codes = d[var].astype(str).astype('category').cat.codes.values.reshape(-1, 1)
        mi = mutual_info_classif(codes, y, discrete_features=True, random_state=SEED)[0]
        bias_rows.append({'dataset_view': vname, 'family': fam, 'variable': var, 'type': 'categorical', 'n': int(t.values.sum()), 'test': 'chi-square',
                          'statistic': chi2, 'p_value': p, 'effect_size': v, 'effect_measure': "Cramer's V", 'mutual_information_bits': mi / np.log(2)})
        for lvl in t.index:
            for c in CLASSES:
                dist_rows.append({'dataset_view': vname, 'variable': var, 'level': lvl, 'class': c, 'count': int(t.loc[lvl, c]),
                                  'percent_within_class': round(100 * t.loc[lvl, c] / max(t[c].sum(), 1), 2),
                                  'percent_of_level': round(100 * t.loc[lvl, c] / max(t.loc[lvl].sum(), 1), 2)})
BIAS = pd.DataFrame(bias_rows)
DIST = pd.DataFrame(dist_rows)

# ---------------- shortcut probes ----------------
def design(d):
    X = pd.DataFrame(index=d.index)
    X['width'] = d.width; X['height'] = d.height; X['aspect'] = d.aspect_ratio; X['log_pixels'] = d.log10_pixels
    for o in ['portrait', 'landscape', 'square']: X[f'orient_{o}'] = (d.orientation == o).astype(int)
    X['bilateral'] = (d.view_final == 'bilateral').astype(int)
    for k in ['border_top', 'border_bottom', 'border_left', 'border_right', 'border_max', 'border_sides', 'edge_mean']: X[k] = d[k]
    for k in ['corner_mean', 'corner_std', 'zero_frac', 'p05', 'background_noise_std']: X[k] = d[k]
    for k in ['bright_small_objects', 'round_bright_objects', 'white_frac', 'laplacian_var_512', 'upsample_residual', 'color_channel_diff']: X[k] = d[k]
    X['is_png'] = (d.fmt == 'PNG').astype(int); X['is_rgb'] = (d.pil_mode == 'RGB').astype(int); X['jpeg_quality'] = d.jpeg_quality.fillna(-1)
    X['has_exif'] = d.has_exif.astype(int); X['has_icc'] = d.has_icc.astype(int); X['bits_per_pixel'] = d.bits_per_pixel
    for t in ['(96, 96)', '(159, 159)', '(95.9866, 95.9866)', 'none']: X[f'dpi_{t}'] = (d.dpi_tag == t).astype(int)
    X['brightness'] = d.brightness_mean; X['contrast'] = d.contrast_std
    return X.fillna(-1)


FAM = {
    'Image dimensions & resolution': ['width', 'height', 'aspect', 'log_pixels'],
    'Orientation': ['orient_portrait', 'orient_landscape', 'orient_square'],
    'Single vs bilateral view': ['bilateral'],
    'Borders / padding': ['border_top', 'border_bottom', 'border_left', 'border_right', 'border_max', 'border_sides', 'edge_mean'],
    'Background': ['corner_mean', 'corner_std', 'zero_frac', 'p05', 'background_noise_std'],
    'Acquisition / processing artefacts': ['bright_small_objects', 'round_bright_objects', 'white_frac', 'laplacian_var_512', 'upsample_residual', 'color_channel_diff'],
    'File format & metadata (not seen by a CNN)': ['is_png', 'is_rgb', 'jpeg_quality', 'has_exif', 'has_icc', 'bits_per_pixel', 'dpi_(96, 96)', 'dpi_(159, 159)', 'dpi_(95.9866, 95.9866)', 'dpi_none'],
    'Global intensity (brightness, contrast)': ['brightness', 'contrast'],
}
FAM['All pixel-visible presentation features (no intensity)'] = sum([FAM[k] for k in ['Image dimensions & resolution', 'Orientation', 'Single vs bilateral view', 'Borders / padding', 'Background', 'Acquisition / processing artefacts']], [])


def probe(d, cols, classes, n_rep=5):
    d = d[d.label.isin(classes)]
    y = d.label.map({c: i for i, c in enumerate(classes)}).values
    X = design(d)[cols].values
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=SEED)
    ba, auc, ba_perm = [], [], []
    rng = np.random.default_rng(SEED)
    for k, (tr, te) in enumerate(cv.split(X, y)):
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight='balanced', random_state=SEED + k, n_jobs=-1)
        clf.fit(X[tr], y[tr]); pr = clf.predict_proba(X[te])
        ba.append(balanced_accuracy_score(y[te], pr.argmax(1)))
        auc.append(roc_auc_score(y[te], pr, multi_class='ovr', average='macro') if len(classes) > 2 else roc_auc_score(y[te], pr[:, 1]))
        yp = rng.permutation(y[tr])
        clf.fit(X[tr], yp); ba_perm.append(balanced_accuracy_score(y[te], clf.predict(X[te])))
    return np.mean(ba), np.std(ba), np.mean(auc), np.std(auc), np.mean(ba_perm), np.std(ba_perm), len(d)


probe_rows = []
PROBE_SETS = [('All 505 distinct radiographs', F[rep], CLASSES),
              ('Single-knee distinct', F[rep & F.single_knee_subset], CLASSES),
              ('Bilateral format-matched distinct', F[rep & F.bilateral_format_matched], CLASSES),
              ('Single-knee, Normal vs Osteoporosis', F[rep & F.single_knee_presentation_overlap], ['Normal', 'Osteoporosis'])]
for sname, d, cls in PROBE_SETS:
    fams = FAM.keys() if sname.startswith('All') else ['Image dimensions & resolution', 'Borders / padding', 'Background', 'Acquisition / processing artefacts',
                                                       'File format & metadata (not seen by a CNN)', 'All pixel-visible presentation features (no intensity)']
    for fam in fams:
        cols = FAM[fam]
        if sname != 'All 505 distinct radiographs' and fam == 'Single vs bilateral view': continue
        b, bs, a, as_, bp, bps, n = probe(d, cols, cls)
        probe_rows.append({'dataset': sname, 'classes': ' / '.join(cls), 'n_distinct': n, 'feature_family': fam, 'n_features': len(cols),
                           'balanced_accuracy_mean': b, 'balanced_accuracy_sd': bs, 'macro_auc_mean': a, 'macro_auc_sd': as_,
                           'chance_balanced_accuracy': 1 / len(cls), 'permuted_label_balanced_accuracy': bp, 'permuted_sd': bps})
    print('probe', sname, flush=True)
PROBE = pd.DataFrame(probe_rows)

# ---------------- outputs ----------------
man_cols = ['record_id', 'label', 'filename', 'cleaned_path', 'split_group_id', 'split_group_size', 'is_group_representative', 'review_idx',
            'view_auto', 'view_final', 'view_confidence', 'view_method', 'view_note', 'manual_review_flag', 'manual_review_reason',
            'width', 'height', 'dims', 'aspect_ratio', 'total_pixels', 'resolution_band', 'orientation', 'fmt', 'pil_mode', 'jpeg_quality',
            'has_exif', 'dpi_tag', 'bits_per_pixel', 'border_top', 'border_bottom', 'border_left', 'border_right', 'border_max', 'border_colour',
            'corner_mean', 'zero_frac', 'background_noise_std', 'bright_small_objects', 'has_calibration_disc_proxy', 'upsample_residual',
            'upsampled_2x_suspected', 'laplacian_var_512', 'brightness_mean', 'contrast_std',
            'single_knee_subset', 'single_knee_subset_exclusion_reason', 'bilateral_subset', 'bilateral_subset_exclusion_reason',
            'bilateral_format_matched', 'bilateral_format_matched_exclusion_reason', 'single_knee_presentation_overlap']
F[man_cols].rename(columns={'fmt': 'image_format', 'pil_mode': 'colour_mode', 'review_idx': 'visual_review_id'}).to_csv(OUT / 'image_presentation_manifest.csv', index=False)
BIAS.to_csv(OUT / 'image_dimension_bias_report.csv', index=False)
DIST.to_csv(OUT / 'class_presentation_distribution.csv', index=False)
sub_cols = ['record_id', 'label', 'filename', 'cleaned_path', 'split_group_id', 'is_group_representative', 'view_final', 'view_confidence',
            'width', 'height', 'orientation', 'fmt', 'manual_review_flag']
F[F.single_knee_subset][sub_cols].to_csv(OUT / 'single_knee_subset.csv', index=False)
B_ = F[F.bilateral_subset][sub_cols + ['bilateral_format_matched']]
B_.to_csv(OUT / 'bilateral_knee_subset.csv', index=False)
MR = F[F.manual_review_flag][['record_id', 'label', 'filename', 'cleaned_path', 'split_group_id', 'is_group_representative', 'review_idx',
                              'view_final', 'view_confidence', 'manual_review_reason']].rename(columns={'review_idx': 'visual_review_id'})
MR.to_csv(OUT / 'manual_review_images.csv', index=False)
SUB.to_csv(OUT / 'subset_feasibility.csv', index=False)
PROBE.to_csv(OUT / 'shortcut_probe_results.csv', index=False)

# ---------------- figures ----------------
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'axes.axisbelow': True})
def save(fig, name): fig.tight_layout(); fig.savefig(FIG / name, dpi=170, facecolor='white'); plt.close(fig)
Rr = F[rep]

# view by class (100% stacked, counts labelled)
fig, ax = plt.subplots(figsize=(7.5, 2.4))
vt = pd.crosstab(Rr.label, Rr.view_final).reindex(index=CLASSES, columns=['single_knee', 'bilateral'], fill_value=0)
left = np.zeros(3)
for lvl, colr in [('single_knee', '#257de0'), ('bilateral', '#f47230')]:
    v = vt[lvl].values; pc = 100 * v / vt.sum(1).values
    ax.barh(CLASSES, pc, left=left, color=colr, edgecolor='white', linewidth=1.5, label=lvl.replace('_', '-'))
    for yi, (l0, p_, n_) in enumerate(zip(left, pc, v)):
        if p_ > 7: ax.text(l0 + p_ / 2, yi, f'{n_} ({p_:.0f}%)', ha='center', va='center', color='white', fontsize=8)
    left += pc
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel('% of distinct radiographs in class'); ax.grid(axis='y', visible=False)
ax.legend(frameon=False, ncol=2, loc='lower left', bbox_to_anchor=(0, 1.0)); ax.set_title('Single- vs bilateral-knee view by class', loc='left', color=INK, pad=20)
save(fig, 'view_by_class.png')

# width x height scatter (log), 3 classes
import b2_figures
b2_figures.dimensions_scatter(Rr)

# continuous distributions
fig, axs = plt.subplots(1, 4, figsize=(7.5, 2.6))
for ax, (var, ttl, logy) in zip(axs, [('total_pixels', 'Total pixels', True), ('aspect_ratio', 'Aspect ratio (w/h)', False),
                                      ('upsample_residual', 'Upsampling residual', False), ('border_max', 'Largest border band', False)]):
    data = [Rr.loc[Rr.label == c, var].dropna().values for c in CLASSES]
    bp = ax.boxplot(data, widths=.55, patch_artist=True, flierprops=dict(markersize=2, alpha=.4))
    for patch, c in zip(bp['boxes'], CLASSES): patch.set_facecolor(COL[c]); patch.set_edgecolor('white')
    for med in bp['medians']: med.set_color(INK)
    ax.set_xticks([1, 2, 3], ['Norm.', 'Openia', 'Orosis'], fontsize=7); ax.set_title(ttl, fontsize=8.5, loc='left', color=INK)
    if logy: ax.set_yscale('log')
    ax.grid(axis='x', visible=False)
save(fig, 'continuous_by_class.png')

# categorical small multiples
fig, axs = plt.subplots(1, 4, figsize=(7.5, 2.6))
for ax, (var, lvl, ttl) in zip(axs, [('orientation', 'landscape', 'Landscape'), ('fmt', 'PNG', 'PNG format'), ('has_exif', True, 'EXIF present'),
                                      ('upsampled_2x_suspected', True, '2x upsampled')]):
    vals = [100 * (Rr.loc[Rr.label == c, var] == lvl).mean() for c in CLASSES]
    bars = ax.bar(['Norm.', 'Openia', 'Orosis'], vals, color=[COL[c] for c in CLASSES], width=.6)
    for b_, v in zip(bars, vals): ax.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f'{v:.0f}%', ha='center', fontsize=7.5, color=INK)
    ax.set_ylim(0, max(max(vals) * 1.25, 10)); ax.set_title(ttl, fontsize=8.5, loc='left', color=INK); ax.tick_params(axis='x', labelsize=7); ax.grid(axis='x', visible=False)
axs[0].set_ylabel('% of distinct radiographs')
save(fig, 'categorical_by_class.png')

# probe results (all 505)
b2_figures.probe_chart(PROBE)

# subset counts
s = SUB.iloc[:5]
fig, ax = plt.subplots(figsize=(7.5, 2.9))
x = np.arange(len(s)); w = .26
for k, c in enumerate(CLASSES):
    v = s[f'{c}_distinct'].values
    bars = ax.bar(x + (k - 1) * w, v, w - .02, color=COL[c], label=c)
    for b_, vv in zip(bars, v): ax.text(b_.get_x() + b_.get_width() / 2, vv + 3, str(vv), ha='center', fontsize=7, color=INK)
ax.set_xticks(x, [t.replace(', ', ',\n') for t in s.subset], fontsize=7.5); ax.set_ylabel('Distinct radiographs'); ax.legend(frameon=False, ncol=3)
ax.set_title('Distinct radiographs per class in candidate subsets', loc='left', color=INK); ax.grid(axis='x', visible=False)
save(fig, 'subset_counts.png')

# reviewed view examples per class (manual-review contact sheet for flagged images)
mr = F[F.manual_review_flag & rep]
if len(mr):
    n = len(mr); ncol = 6; nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(11, 2.6 * nrow), squeeze=False)
    for ax in axs.ravel(): ax.axis('off')
    for ax, (_, r) in zip(axs.ravel(), mr.iterrows()):
        ax.imshow(r.thumb, cmap='gray', aspect='auto'); ax.set_title(f'{r.review_idx} {r.record_id}\n{r.manual_review_reason[:60]}', fontsize=6)
    fig.tight_layout(); fig.savefig(OUT / 'manual_review_contact_sheet.png', dpi=90, facecolor='white'); plt.close(fig)

summary = {
    'n_files': len(F), 'n_distinct': int(rep.sum()),
    'view_counts': pd.crosstab(Rr.label, Rr.view_final).to_dict(),
    'view_conf': Rr.view_confidence.value_counts().to_dict(), 'view_overrides': int((Rr.view_auto != Rr.view_final).sum()),
    'nonrep_disagree': int(((~rep) & (F.view_auto != F.view_final)).sum()),
    'n_manual_review_files': int(F.manual_review_flag.sum()), 'n_manual_review_distinct': int((F.manual_review_flag & rep).sum()),
    'upsampled_by_class': Rr.groupby('label').upsampled_2x_suspected.sum().to_dict(),
    'upsample_ranges': {d_: [float(Rr[Rr.dims == d_].upsample_residual.min()), float(Rr[Rr.dims == d_].upsample_residual.max())]
                        for d_ in ['4860x3988', '4360x5320', '5320x4360', '2430x1994', '2180x2660', '1024x1024'] if (Rr.dims == d_).any()},
    'shared_single_knee_formats': sorted(shared_sk),
}
(WORK / 'b2_summary.json').write_text(json.dumps(summary, indent=1, default=str))
print(json.dumps(summary, indent=1, default=str))
print(SUB.to_string())
print(PROBE[['dataset', 'feature_family', 'balanced_accuracy_mean', 'macro_auc_mean', 'permuted_label_balanced_accuracy']].round(3).to_string())
