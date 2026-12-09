"""Aggregation, statistics, model selection and figures for the ResNet-50 baseline.

    python analyze.py select    # after all 20 CV folds: amended multi-criteria rule -> model_selection_record.json, best_model.pth
    python analyze.py results   # after the one-time test evaluation: CSV deliverables + figures
Development data only for everything except the final_test_* outputs.
"""
import json
import shutil
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn import metrics as skm  # noqa: E402

import common as K  # noqa: E402
import training_script as TS  # noqa: E402

EXPS = ['E1', 'E2', 'E3', 'E4']
COL = {'E1': '#257de0', 'E2': '#f47230', 'E3': '#00b894', 'E4': '#f2a600', 'E1u': '#8c8c8c'}
LAB = {'E1': 'E1 standard', 'E2': 'E2 resolution aug.', 'E3': 'E3 marker-masked', 'E4': 'E4 combined',
       'E1u': 'E1u unweighted loss'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
CLS = {'Normal': '#257de0', 'Osteoporosis': '#00b894'}
LEVELS = [1.0] + TS.RES_LEVELS
PCOL = lambda f: 'p_osteo' if f == 1.0 else f'p_osteo_res{f}'  # noqa: E731
COMPARISONS = [('E2', 'E1'), ('E3', 'E1'), ('E4', 'E1'), ('E4', 'E2')]
N_TRAIN, N_TEST = 187, 47      # approximate CV fold sizes (234 development images, 5 folds)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6, 'legend.frameon': False})
M_KEYS = ['accuracy', 'balanced_accuracy', 'precision_osteoporosis', 'recall_sensitivity_osteoporosis', 'specificity',
          'f1_osteoporosis', 'precision_normal', 'recall_normal', 'f1_normal', 'macro_f1', 'roc_auc', 'pr_auc_osteoporosis',
          'log_loss']
NICE = {'accuracy': 'Accuracy', 'balanced_accuracy': 'Balanced accuracy', 'precision_osteoporosis': 'Precision (Osteoporosis)',
        'recall_sensitivity_osteoporosis': 'Sensitivity / recall (Osteoporosis)', 'specificity': 'Specificity',
        'f1_osteoporosis': 'F1 (Osteoporosis)', 'roc_auc': 'ROC-AUC', 'pr_auc_osteoporosis': 'PR-AUC (Osteoporosis)'}


# ------------------------------------------------------------------------------------------------ data
def cv_predictions():
    fs = sorted((K.RUNS / 'cv').glob('*_predictions.csv'))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def marker_ids():
    mk = pd.read_csv(K.MARK / 'masking_log.csv').set_index('image_id').n_markers_masked
    return set(mk[mk > 0].index)


def completeness(P):
    rows = []
    for e in EXPS:
        for f in range(5):
            d = P[(P.experiment == e) & (P.fold == f)] if len(P) else P
            ok = len(d) > 0 and d.p_osteo.notna().all()
            rows.append({'experiment': e, 'repeat': 0, 'fold': f, 'completed': bool(ok), 'n_held_out': len(d)})
    return pd.DataFrame(rows)


def fold_table(P):
    rows = []
    for (e, r, f), d in P.groupby(['experiment', 'repeat', 'fold']):
        rows.append({'experiment': e, 'repeat': r, 'fold': f, **TS.metrics(d.y, d.p_osteo)})
    return pd.DataFrame(rows)


def summary_table(F, P):
    rows = []
    for e in EXPS:
        d = F[F.experiment == e]
        r = {'experiment': e, 'description': TS.EXPERIMENTS[e]['name'], 'n_folds': len(d)}
        for k in M_KEYS:
            r[f'{k}_mean'], r[f'{k}_sd'] = d[k].mean(), d[k].std(ddof=1)
            r[f'{k}_min'], r[f'{k}_max'] = d[k].min(), d[k].max()
        pm = TS.metrics(P[P.experiment == e].y, P[P.experiment == e].p_osteo)
        for k in ('roc_auc', 'pr_auc_osteoporosis', 'balanced_accuracy'):
            r[f'{k}_pooled_oof'] = pm[k]
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ statistics
def nadeau_bengio(d, n_train=N_TRAIN, n_test=N_TEST):
    """Corrected resampled t-test for k-fold differences (Nadeau & Bengio 2003)."""
    d = np.asarray(d, float); k = len(d)
    v = d.var(ddof=1)
    if v == 0:
        return np.nan, np.nan
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * v)
    return t, 2 * stats.t.sf(abs(t), k - 1)


def paired_bootstrap_auc(P, a, b, n=2000, seed=TS.SEED):
    A = P[P.experiment == a].set_index('image_id'); B = P[P.experiment == b].set_index('image_id').loc[A.index]
    y = A.y.values; pa, pb = A.p_osteo.values, B.p_osteo.values
    rng = np.random.default_rng(seed)
    i0, i1 = np.nonzero(y == 0)[0], np.nonzero(y == 1)[0]
    diffs = []
    for _ in range(n):
        s = np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))])
        diffs.append(skm.roc_auc_score(y[s], pa[s]) - skm.roc_auc_score(y[s], pb[s]))
    diffs = np.array(diffs)
    return skm.roc_auc_score(y, pa) - skm.roc_auc_score(y, pb), np.quantile(diffs, .025), np.quantile(diffs, .975)


def comparisons(F, P):
    rows = []
    for a, b in COMPARISONS:
        A = F[F.experiment == a].set_index('fold'); B = F[F.experiment == b].set_index('fold')
        for m in ('roc_auc', 'balanced_accuracy', 'recall_sensitivity_osteoporosis', 'specificity'):
            d = (A[m] - B[m]).dropna()
            t, p = nadeau_bengio(d.values)
            rows.append({'comparison': f'{a} vs {b}', 'metric': m, 'mean_fold_difference': d.mean(), 'sd_fold_difference': d.std(ddof=1),
                         'folds_a_better': int((d > 0).sum()), 'folds_equal': int((d == 0).sum()), 'n_folds': len(d),
                         'nb_corrected_t': t, 'nb_p_value': p})
    C = pd.DataFrame(rows)
    # Holm across the 4 pre-specified comparisons, per metric
    C['nb_p_holm'] = np.nan
    for m, g in C.groupby('metric'):
        ps = g.nb_p_value.values; order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
        for rank, i in enumerate(order):
            run = max(run, min(1, (len(ps) - rank) * ps[i])); adj[i] = run
        C.loc[g.index, 'nb_p_holm'] = adj
    boot = []
    for a, b in COMPARISONS:
        d, lo, hi = paired_bootstrap_auc(P, a, b)
        boot.append({'comparison': f'{a} vs {b}', 'metric': 'roc_auc', 'pooled_oof_auc_difference': d, 'bootstrap_ci_low': lo,
                     'bootstrap_ci_high': hi})
    return C.merge(pd.DataFrame(boot), on=['comparison', 'metric'], how='left')


# ------------------------------------------------------------------------------------------------ shortcut analyses
def resolution_table(P, source):
    """Per experiment x level x class (and both classes): probability shift, performance, prediction consistency."""
    rows = []
    for e, d in P.groupby('experiment'):
        base = d.p_osteo.values
        for f in LEVELS:
            pc = d[PCOL(f)].values
            perf = TS.metrics(d.y, pc)
            agree = float(((pc >= .5) == (base >= .5)).mean())
            r = {'evaluation': source, 'experiment': e, 'resolution_pct': int(round(100 * f)), 'class': 'both', 'n': len(d),
                 'mean_p_osteo': float(pc.mean()), 'mean_delta_p_vs_100': float((pc - base).mean()),
                 'mean_abs_delta_p_vs_100': float(np.abs(pc - base).mean()), 'prediction_consistency_vs_100': agree,
                 'roc_auc': perf['roc_auc'], 'balanced_accuracy': perf['balanced_accuracy'],
                 'sensitivity': perf['recall_sensitivity_osteoporosis'], 'specificity': perf['specificity'],
                 'predicted_osteoporosis_rate': float((pc >= .5).mean())}
            if 'fold' in d:
                fa = [TS.metrics(g.y, g[PCOL(f)])['roc_auc'] for _, g in d.groupby('fold')]
                r['roc_auc_fold_mean'], r['roc_auc_fold_sd'] = float(np.mean(fa)), float(np.std(fa, ddof=1))
            rows.append(r)
            for lab, g in d.groupby('label'):
                pg, bg = g[PCOL(f)].values, g.p_osteo.values
                rows.append({'evaluation': source, 'experiment': e, 'resolution_pct': int(round(100 * f)), 'class': lab, 'n': len(g),
                             'mean_p_osteo': float(pg.mean()), 'mean_delta_p_vs_100': float((pg - bg).mean()),
                             'mean_abs_delta_p_vs_100': float(np.abs(pg - bg).mean()),
                             'prediction_consistency_vs_100': float(((pg >= .5) == (bg >= .5)).mean()),
                             'class_recall': float(((pg >= .5) == (g.y.values == 1)).mean()),
                             'predicted_osteoporosis_rate': float((pg >= .5).mean())})
    return pd.DataFrame(rows)


def resolution_sensitivity_index(R):
    """Mean absolute change in P(Osteoporosis) at 40 %, averaged over the two classes (criterion C2)."""
    s = R[(R.resolution_pct == 40) & (R['class'] != 'both')]
    return s.groupby('experiment').mean_abs_delta_p_vs_100.mean()


def marker_table(P, F):
    """Masking probe on unmasked models + paired masked-vs-unmasked training comparison + masking QA."""
    mk = marker_ids()
    rows = []
    for e in ['E1', 'E2']:
        d = P[P.experiment == e]
        g = d[d.image_id.isin(mk)]
        dm = d.copy(); dm.loc[dm.image_id.isin(mk), 'p_osteo'] = dm.loc[dm.image_id.isin(mk), 'p_osteo_marker_masked']
        base, masked = TS.metrics(d.y, d.p_osteo), TS.metrics(dm.y, dm.p_osteo)
        for lab, gl in [('both', g)] + list(g.groupby('label')):
            dp = gl.p_osteo_marker_masked - gl.p_osteo
            rows.append({'analysis': 'counterfactual: markers masked at inference only', 'experiment': e, 'class': lab,
                         'n_images_affected': len(gl), 'mean_delta_p': dp.mean(), 'mean_abs_delta_p': dp.abs().mean(),
                         'max_abs_delta_p': dp.abs().max(),
                         'n_prediction_flips': int(((gl.p_osteo_marker_masked >= .5) != (gl.p_osteo >= .5)).sum()),
                         'pooled_auc_original': base['roc_auc'] if lab == 'both' else np.nan,
                         'pooled_auc_masked_inputs': masked['roc_auc'] if lab == 'both' else np.nan,
                         'pooled_bal_acc_original': base['balanced_accuracy'] if lab == 'both' else np.nan,
                         'pooled_bal_acc_masked_inputs': masked['balanced_accuracy'] if lab == 'both' else np.nan})
    for a, b in [('E3', 'E1'), ('E4', 'E2')]:
        A = F[F.experiment == a].set_index('fold'); B = F[F.experiment == b].set_index('fold')
        pa, pb = P[P.experiment == a].set_index('image_id'), P[P.experiment == b].set_index('image_id')
        gi = [i for i in pa.index if i in mk]
        dp = pa.loc[gi, 'p_osteo'] - pb.loc[gi, 'p_osteo']
        rows.append({'analysis': f'trained on masked inputs ({a}) vs unmasked ({b})', 'experiment': f'{a} vs {b}', 'class': 'both',
                     'n_images_affected': len(gi), 'mean_delta_p': dp.mean(), 'mean_abs_delta_p': dp.abs().mean(),
                     'max_abs_delta_p': dp.abs().max(),
                     'n_prediction_flips': int(((pa.loc[gi, 'p_osteo'] >= .5) != (pb.loc[gi, 'p_osteo'] >= .5)).sum()),
                     'cv_auc_mean_difference': (A.roc_auc - B.roc_auc).mean(),
                     'cv_bal_acc_mean_difference': (A.balanced_accuracy - B.balanced_accuracy).mean()})
    dec = pd.read_csv(K.MARK / 'marker_review_decisions.csv')
    qa = {'analysis': 'masking quality review', 'experiment': 'all', 'class': 'both',
          'n_images_affected': int(dec[dec.decision == 'marker'].image_id.nunique()),
          'note': (f"source detector boxes accepted {int(((dec.source == 'source_detector') & (dec.decision == 'marker')).sum())}, "
                   f"rejected as bone {int((dec.decision == 'not_marker').sum())}; markers missed by the detector and added on review "
                   f"{int(((dec.source == 'manual_review') & (dec.decision == 'marker')).sum())}; 3 masks overlap the distal tibial shaft "
                   "(IMG_0006, IMG_0121, IMG_0155: letter replaced by a smooth inpainted patch); 1 non-marker radiopaque object left "
                   "unmasked (IMG_0133); review by visual inspection, not by a radiologist")}
    rows.append(qa)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ reproducibility
def reproducibility():
    """E1 CV folds: archived first pass (separate process, interrupted later during E2) vs the rerun. Same code path for
    training and the shared probe columns, same seed, same data, same machine."""
    rows = []
    first = K.RUNS / 'cv_first_pass'
    for f in range(5):
        a = pd.read_csv(first / f'E1_r0_f{f}_predictions.csv'); b = pd.read_csv(K.RUNS / 'cv' / f'E1_r0_f{f}_predictions.csv')
        assert (a.image_id.values == b.image_id.values).all()
        ha = pd.read_csv(first / f'E1_r0_f{f}_history.csv'); hb = pd.read_csv(K.RUNS / 'cv' / f'E1_r0_f{f}_history.csv')
        same = (ha.train_loss.values == hb.train_loss.values)
        first_diff_epoch = int(np.argmin(same) + 1) if not same.all() else None
        ma, mb = TS.metrics(a.y, a.p_osteo), TS.metrics(b.y, b.p_osteo)
        for col in ['p_osteo', 'p_osteo_res0.6', 'p_osteo_res0.4']:
            d = (a[col] - b[col]).abs()
            r = {'experiment': 'E1', 'fold': f, 'output': col, 'n_images': len(a), 'max_abs_prob_difference': d.max(),
                 'mean_abs_prob_difference': d.mean(), 'pearson_correlation': float(np.corrcoef(a[col], b[col])[0, 1]),
                 'classification_changes': int(((a[col] >= .5) != (b[col] >= .5)).sum())}
            if col == 'p_osteo':
                r.update(roc_auc_first=ma['roc_auc'], roc_auc_rerun=mb['roc_auc'], roc_auc_difference=mb['roc_auc'] - ma['roc_auc'],
                         balanced_accuracy_first=ma['balanced_accuracy'], balanced_accuracy_rerun=mb['balanced_accuracy'],
                         balanced_accuracy_difference=mb['balanced_accuracy'] - ma['balanced_accuracy'],
                         first_epoch_with_different_train_loss=first_diff_epoch,
                         max_train_loss_difference=float(np.abs(ha.train_loss - hb.train_loss).max()))
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(K.OUT / 'reproducibility_analysis.csv', index=False)
    return R


def noise_vs_configuration(P):
    """Run-to-run variation (E1 first pass vs E1 rerun: same configuration, seed, data, machine; separate process)
    set against the differences between configurations, on the same held-out images and folds."""
    first = pd.concat([pd.read_csv(K.RUNS / 'cv_first_pass' / f'E1_r0_f{f}_predictions.csv') for f in range(5)], ignore_index=True)
    first['experiment'] = 'E1 first pass'
    D = pd.concat([P, first], ignore_index=True)

    def rsi(d):
        dd = (d['p_osteo_res0.4'] - d.p_osteo).abs()
        return dd.groupby(d.y).mean().mean()

    def fold_means(d):
        m = [TS.metrics(g.y, g.p_osteo) for _, g in d.groupby('fold')]
        return np.mean([x['roc_auc'] for x in m]), np.mean([x['balanced_accuracy'] for x in m])

    rows = []
    pairs = [('E1 first pass', 'E1', 'run-to-run (same configuration, separate process)'),
             ('E1', 'E2', 'configuration'), ('E1', 'E3', 'configuration'), ('E1', 'E4', 'configuration'), ('E2', 'E4', 'configuration'),
             ('E2', 'E3', 'configuration')]
    for a, b, kind in pairs:
        A = D[D.experiment == a].sort_values(['fold', 'image_id']); B = D[D.experiment == b].sort_values(['fold', 'image_id'])
        assert (A.image_id.values == B.image_id.values).all() and (A.fold.values == B.fold.values).all()
        d = (B.p_osteo.values - A.p_osteo.values)
        (auc_a, bal_a), (auc_b, bal_b) = fold_means(A), fold_means(B)
        rows.append({'comparison': f'{b} vs {a}', 'kind': kind, 'n_images': len(A),
                     'mean_abs_prob_difference': np.abs(d).mean(), 'median_abs_prob_difference': np.median(np.abs(d)),
                     'p95_abs_prob_difference': np.quantile(np.abs(d), .95), 'max_abs_prob_difference': np.abs(d).max(),
                     'images_abs_diff_over_0.10': int((np.abs(d) > .10).sum()),
                     'classification_changes': int(((A.p_osteo.values >= .5) != (B.p_osteo.values >= .5)).sum()),
                     'diff_mean_fold_roc_auc': auc_b - auc_a, 'diff_mean_fold_balanced_accuracy': bal_b - bal_a,
                     'diff_resolution_sensitivity_index_40pct': rsi(B) - rsi(A)})
    R = pd.DataFrame(rows)
    R.to_csv(K.OUT / 'run_to_run_vs_configuration.csv', index=False)
    return R


# ------------------------------------------------------------------------------------------------ selection
def cmd_select():
    rule = json.loads((K.OUT / 'selection_rule_amended.json').read_text())
    P = cv_predictions()
    comp = completeness(P)
    if not comp.completed.all():
        raise SystemExit('CV incomplete:\n' + comp[~comp.completed].to_string())
    F = fold_table(P); S = summary_table(F, P).set_index('experiment')
    R = resolution_table(P, 'cv_out_of_fold'); rsi = resolution_sensitivity_index(R)
    M = marker_table(P, F)
    auc, bal = S.roc_auc_mean, S.balanced_accuracy_mean
    equiv = [e for e in EXPS if auc.max() - auc[e] <= 0.02 and bal.max() - bal[e] <= 0.03]
    # C5 balance
    bal_ok = [e for e in equiv if S.loc[e, 'recall_sensitivity_osteoporosis_mean'] >= .6 and S.loc[e, 'specificity_mean'] >= .6]
    pool = bal_ok or equiv
    # C3 marker value: masked variant only if it shows a development-data benefit
    probe = M[M.analysis.str.startswith('counterfactual') & (M['class'] == 'both')].set_index('experiment').mean_abs_delta_p
    mask_benefit = {}
    for masked, unmasked in [('E3', 'E1'), ('E4', 'E2')]:
        mask_benefit[masked] = bool(auc[masked] - auc[unmasked] > 0.02 or probe.get(unmasked, 0) >= 0.05)
    cand = [e for e in pool if not (e in ('E3', 'E4') and not mask_benefit[e] and
                                    {'E3': 'E1', 'E4': 'E2'}[e] in pool)]
    # C2 resolution sensitivity, C4 stability then simplicity
    best_rsi = min(rsi[e] for e in cand)
    near = [e for e in cand if rsi[e] - best_rsi <= 0.02]
    simple = {'E1': 0, 'E2': 1, 'E3': 1, 'E4': 2}
    sel = sorted(near, key=lambda e: (S.loc[e, 'roc_auc_sd'], simple[e]))[0]
    rec = {'written_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'rule_file': 'selection_rule_amended.json',
           'rule_written_at': rule['written_at'], 'cv_complete': True,
           'cv_mean_roc_auc': auc.round(4).to_dict(), 'cv_sd_roc_auc': S.roc_auc_sd.round(4).to_dict(),
           'cv_mean_balanced_accuracy': bal.round(4).to_dict(),
           'cv_mean_sensitivity': S.recall_sensitivity_osteoporosis_mean.round(4).to_dict(),
           'cv_mean_specificity': S.specificity_mean.round(4).to_dict(),
           'resolution_sensitivity_index_40pct': rsi.round(4).to_dict(),
           'marker_probe_mean_abs_delta_p_unmasked_models': probe.round(4).to_dict(), 'masking_shows_benefit': mask_benefit,
           'C1_performance_equivalent': equiv, 'C5_balanced': bal_ok, 'after_C3_masking_rule': cand,
           'after_C2_resolution_sensitivity': near, 'selected_experiment': sel,
           'preregistered_rule_outcome_for_reference': _prereg(auc, bal),
           'test_set_opened_before_this_record': False,   # enforced by the guard below
           'original_rule': json.loads((K.OUT / 'selection_rule_preregistration.json').read_text()),
           'amended_rule': rule,
           'disclosure': ('The selection rule was amended at ' + rule['written_at'] + ' on the researcher instruction not to select '
                          'automatically by highest AUC. The amendment was written AFTER the E1 cross-validation fold results of the '
                          'first (interrupted) pass had been observed (fold ROC-AUC 0.77-0.94) and after the fixed-split validation '
                          'results of all experiments were known, but BEFORE any E2-E4 cross-validation result existed. The test set '
                          'had not been opened.'),
           'selected_checkpoint': f'checkpoints/{sel}_best.pth (fixed split, lowest validation loss); copied to best_model.pth'}
    if (K.OUT / 'test_evaluation_log.json').exists():
        raise SystemExit('test set already evaluated - selection must not be re-run')
    for name in ('final_model_selection_record.json', 'model_selection_record.json'):
        (K.OUT / name).write_text(json.dumps(rec, indent=1))
    shutil.copyfile(K.CKPT / f'{sel}_best.pth', K.OUT / 'best_model.pth')
    print(json.dumps(rec, indent=1))


def _prereg(auc, bal):
    top = auc.idxmax(); pref = {'E4': 3, 'E3': 2, 'E2': 2, 'E1': 1}
    near = [e for e in EXPS if auc[top] - auc[e] <= 0.01]; bp = max(pref[e] for e in near)
    c = [e for e in near if pref[e] == bp]
    return c[0] if len(c) == 1 else bal.loc[c].idxmax()


# ------------------------------------------------------------------------------------------------ figures
def _save(fig, name, also_root=True):
    fig.savefig(K.FIG / name, dpi=170, bbox_inches='tight', facecolor='white')
    if also_root:
        fig.savefig(K.OUT / name, dpi=170, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def fig_training_curves(H, meta):
    exps = [e for e in EXPS + ['E1u'] if e in H.experiment.unique()]
    fig, ax = plt.subplots(len(exps), 2, figsize=(9.5, 2.35 * len(exps)), sharey='col', sharex=True)
    for j, e in enumerate(exps):
        d = H[H.experiment == e]; be = meta[e]['best_epoch']
        for i, (tr, va, yl) in enumerate([('train_loss', 'val_loss', 'Cross-entropy loss'), ('train_acc', 'val_acc', 'Accuracy')]):
            a = ax[j, i]
            a.axvspan(0.5, 5.5, color='#f2f2f2', zorder=0)
            a.plot(d.epoch, d[tr], color=INK2, lw=1.6, ls='--', label='training (augmented)')
            a.plot(d.epoch, d[va], color=COL[e], lw=2, label='validation')
            a.axvline(be, color=INK, lw=0.8, ls=':')
            a.set_title(f'{LAB[e]} - {yl.lower()}', color=INK, fontsize=9.5)
            a.text(be + 0.4, 0.04, f'selected epoch {be}', transform=a.get_xaxis_transform(), fontsize=7.5, color=INK, va='bottom')
            a.set_xlabel('Epoch' if j == len(exps) - 1 else '')
            a.set_ylabel(yl, fontsize=8.5)
            if i == 1 and j == 0:
                a.legend(fontsize=7.5, loc='upper left')
    fig.suptitle('Training and validation curves, fixed split\n(grey band = stage 1, head only; dotted line = selected checkpoint)',
                 fontsize=10.5, color=INK, x=0.01, ha='left')
    fig.tight_layout(); _save(fig, 'training_curves.png')


def _roc(ax, y, p, color, label, kind):
    if kind == 'roc':
        fpr, tpr, _ = skm.roc_curve(y, p); ax.plot(fpr, tpr, color=color, lw=2, label=f'{label}  AUC {skm.roc_auc_score(y, p):.2f}')
    else:
        pr, rc, _ = skm.precision_recall_curve(y, p)
        ax.plot(rc, pr, color=color, lw=2, drawstyle='steps-post', label=f'{label}  AP {skm.average_precision_score(y, p):.2f}')


def _frame(ax, kind, prev=None):
    if kind == 'roc':
        ax.plot([0, 1], [0, 1], color='#bbbbbb', lw=1, ls='--'); ax.set_xlabel('1 - specificity'); ax.set_ylabel('Sensitivity (Osteoporosis)')
        ax.legend(fontsize=7.3, loc='lower right')
    else:
        ax.axhline(prev, color='#bbbbbb', lw=1, ls='--'); ax.text(0.02, prev + 0.015, f'prevalence {prev:.2f}', fontsize=7, color=INK2)
        ax.set_xlabel('Recall (Osteoporosis)'); ax.set_ylabel('Precision (Osteoporosis)'); ax.legend(fontsize=7.3, loc='lower left')
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.02)


def fig_roc_pr(P, TP, sel):
    for kind, name in [('roc', 'roc_curves.png'), ('pr', 'precision_recall_curves.png')]:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
        for e in EXPS:
            d = P[P.experiment == e]; _roc(ax[0], d.y, d.p_osteo, COL[e], LAB[e], kind)
        _frame(ax[0], kind, P[P.experiment == 'E1'].y.mean()); ax[0].set_title('Development: CV pooled out-of-fold (n=234 per experiment)')
        if TP is not None:
            _roc(ax[1], TP.y, TP.p_osteo, COL[sel], f'{LAB[sel]} (selected)', kind)
            _frame(ax[1], kind, TP.y.mean()); ax[1].set_title('Locked test set, selected configuration only (n=42)')
        fig.suptitle(('ROC' if kind == 'roc' else 'Precision-recall') + ' curves - positive class Osteoporosis', fontsize=11,
                     x=0.01, ha='left', color=INK)
        fig.tight_layout(); _save(fig, name)


def fig_confusion(P, TP, sel):
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 7.2)); axs[1, 2].axis('off'); ax = list(axs.flat)[:5]
    panels = [(LAB[e], 'CV out-of-fold', P[P.experiment == e]) for e in EXPS] + [(f'{LAB[sel]} (selected)', 'locked test', TP)]
    for a, (name, src, d) in zip(ax, panels):
        cm = skm.confusion_matrix(d.y, (d.p_osteo >= 0.5).astype(int), labels=[0, 1])
        a.imshow(cm / cm.sum(1, keepdims=True), cmap='Blues', vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                v = cm[i, j] / cm[i].sum()
                a.text(j, i, f'{cm[i, j]}\n({100 * v:.0f}%)', ha='center', va='center', fontsize=9, color='white' if v > 0.55 else INK)
        a.set_xticks([0, 1], ['Normal', 'Osteop.']); a.set_yticks([0, 1], ['Normal', 'Osteop.']); a.grid(False)
        a.set_title(f'{name}\n{src} (n={len(d)})', fontsize=8.5); a.set_xlabel('Predicted (threshold 0.5)')
    ax[0].set_ylabel('Dataset label'); ax[3].set_ylabel('Dataset label')
    fig.suptitle('Confusion matrices (shading = row %, counts shown)', fontsize=11, x=0.01, ha='left', color=INK)
    fig.tight_layout(); _save(fig, 'confusion_matrices.png')


def fig_cv_comparison(F, sel):
    ms = ['roc_auc', 'pr_auc_osteoporosis', 'balanced_accuracy', 'recall_sensitivity_osteoporosis', 'specificity', 'f1_osteoporosis']
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.4), sharey=True)
    for k, m in enumerate(ms):
        a = ax.flat[k]
        for i, e in enumerate(EXPS):
            y = len(EXPS) - 1 - i; v = F[F.experiment == e][m].values
            a.scatter(v, np.full(len(v), y), s=20, color=COL[e], alpha=0.5, lw=0, zorder=3)
            a.errorbar(v.mean(), y, xerr=v.std(ddof=1), fmt='o', ms=8, color=COL[e], mec='white', mew=1.5, lw=2, zorder=4)
            a.text(v.mean(), y + 0.3, f'{v.mean():.2f}', ha='center', fontsize=7.3, color=INK)
        a.set_title(NICE[m].replace(' (Osteoporosis)', '\n(Osteoporosis)'), fontsize=9); a.set_xlim(0.3, 1.02)
        a.set_yticks(range(len(EXPS)), [LAB[e] + (' *' if e == sel else '') for e in EXPS[::-1]]); a.grid(axis='y', visible=False)
        a.set_ylim(-0.6, len(EXPS) - 0.3)
    fig.suptitle('Cross-validation comparison: mean ± SD over 5 folds (faint dots = folds; * = selected configuration)',
                 fontsize=11, x=0.01, ha='left', color=INK)
    fig.tight_layout(); _save(fig, 'cv_comparison.png')


def fig_foldwise(F):
    ms = [('roc_auc', 'ROC-AUC'), ('balanced_accuracy', 'Balanced accuracy'), ('recall_sensitivity_osteoporosis', 'Sensitivity'),
          ('specificity', 'Specificity')]
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    ax = ax.flat
    for a, (m, name) in zip(ax, ms):
        for e in EXPS:
            d = F[F.experiment == e].sort_values('fold')
            a.plot(d.fold + 1, d[m], marker='o', ms=6, color=COL[e], lw=1.8, label=LAB[e], mec='white', mew=1)
        a.set_title(name); a.set_xticks(range(1, 6)); a.set_xlabel('Fold (same held-out images for every experiment)', fontsize=8.5)
        a.set_ylim(0.2, 1.02)
    ax[0].legend(fontsize=7.5, loc='lower right')
    fig.suptitle('Fold-wise performance (CV repeat 0): lines connect the same held-out fold', fontsize=11, x=0.01, ha='left', color=INK)
    fig.tight_layout(); _save(fig, 'foldwise_performance.png')


def fig_resolution(R, RT, sel):
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.3))
    for e in EXPS:
        for k, lab in enumerate(['Normal', 'Osteoporosis']):
            d = R[(R.experiment == e) & (R['class'] == lab)].sort_values('resolution_pct')
            ax[k].plot(d.resolution_pct, d.mean_p_osteo, marker='o', ms=6, color=COL[e], lw=2, label=LAB[e], mec='white', mew=1)
        d = R[(R.experiment == e) & (R['class'] == 'both')].sort_values('resolution_pct')
        ax[2].plot(d.resolution_pct, d.roc_auc, marker='o', ms=6, color=COL[e], lw=2, label=LAB[e], mec='white', mew=1)
    if RT is not None:
        for k, lab in enumerate(['Normal', 'Osteoporosis']):
            d = RT[RT['class'] == lab].sort_values('resolution_pct')
            ax[k].plot(d.resolution_pct, d.mean_p_osteo, marker='D', ms=5, color=INK2, lw=1.2, ls='--', mfc='white',
                       label=f'{LAB[sel]}, locked test')
        d = RT[RT['class'] == 'both'].sort_values('resolution_pct')
        ax[2].plot(d.resolution_pct, d.roc_auc, marker='D', ms=5, color=INK2, lw=1.2, ls='--', mfc='white', label=f'{LAB[sel]}, locked test')
    for k, lab in enumerate(['Normal', 'Osteoporosis']):
        ax[k].set_title(f'Mean P(Osteoporosis), {lab} images'); ax[k].set_ylim(0, 1); ax[k].axhline(0.5, color='#bbbbbb', lw=1, ls=':')
    ax[2].set_title('ROC-AUC (both classes)'); ax[2].set_ylim(0.4, 1.0); ax[2].axhline(0.5, color='#bbbbbb', lw=1, ls=':')
    for a in ax:
        a.set_xlabel('Input resolution (% of 224 px, down- then up-sampled)'); a.set_xticks([20, 40, 60, 80, 100]); a.invert_xaxis()
    ax[0].legend(fontsize=7.3, loc='upper right')
    fig.suptitle('Resolution sensitivity: same held-out images at five predefined resolutions (CV out-of-fold; dashed = test)',
                 fontsize=11, x=0.01, ha='left', color=INK)
    fig.tight_layout(); _save(fig, 'resolution_sensitivity.png')


# ------------------------------------------------------------------------------------------------ results
def cmd_results():
    rec = json.loads((K.OUT / 'model_selection_record.json').read_text()); sel = rec['selected_experiment']
    meta = {e: json.loads((K.RUNS / f'{e}_metadata.json').read_text()) for e in EXPS + ['E1u']}
    H = pd.concat([pd.read_csv(K.RUNS / f'{e}_history.csv') for e in meta], ignore_index=True)
    H.to_csv(K.OUT / 'training_history.csv', index=False)
    P = cv_predictions(); comp = completeness(P); comp.to_csv(K.OUT / 'cv_run_completeness.csv', index=False)
    F = fold_table(P); F.to_csv(K.OUT / 'fold_level_results.csv', index=False)
    S = summary_table(F, P); S.to_csv(K.OUT / 'cross_validation_summary.csv', index=False)
    Cmp = comparisons(F, P); Cmp.to_csv(K.OUT / 'experiment_statistical_comparisons.csv', index=False)
    print(noise_vs_configuration(P).round(4).to_string())
    R = resolution_table(P, 'cv_out_of_fold')
    TP = pd.read_csv(K.RUNS / 'test_predictions.csv') if (K.RUNS / 'test_predictions.csv').exists() else None
    RT = resolution_table(TP, 'locked_test_selected_only') if TP is not None else None
    RT_sel = RT[RT.experiment == sel] if RT is not None else None
    pd.concat([R, RT] if RT is not None else [R]).to_csv(K.OUT / 'resolution_sensitivity_results.csv', index=False)
    M = marker_table(P, F)
    if TP is not None and not TS.EXPERIMENTS[sel]['masked']:
        mk = marker_ids(); g = TP[TP.image_id.isin(mk)]; dp = g.p_osteo_marker_masked - g.p_osteo
        M = pd.concat([M, pd.DataFrame([{'analysis': 'counterfactual on locked test (selected model)', 'experiment': sel, 'class': 'both',
                                         'n_images_affected': len(g), 'mean_delta_p': dp.mean(), 'mean_abs_delta_p': dp.abs().mean(),
                                         'max_abs_delta_p': dp.abs().max(),
                                         'n_prediction_flips': int(((g.p_osteo_marker_masked >= .5) != (g.p_osteo >= .5)).sum())}])])
    M.to_csv(K.OUT / 'marker_masking_results.csv', index=False)

    # model comparison table
    rsi = resolution_sensitivity_index(R)
    rows = []
    for e in EXPS + ['E1u']:
        r = {'experiment': e, 'description': meta[e]['name'], 'marker_masked': meta[e]['masked'], 'resolution_aug': meta[e]['res_aug'],
             'class_weighted': meta[e]['class_weighted'], 'fixed_split_best_epoch': meta[e]['best_epoch'],
             'fixed_validation_roc_auc': meta[e]['validation_metrics']['roc_auc'],
             'fixed_validation_balanced_accuracy': meta[e]['validation_metrics']['balanced_accuracy'],
             'selected': e == sel}
        if e in EXPS:
            s = S[S.experiment == e].iloc[0]
            for k in ('roc_auc', 'pr_auc_osteoporosis', 'balanced_accuracy', 'recall_sensitivity_osteoporosis', 'specificity', 'f1_osteoporosis'):
                r[f'cv_{k}_mean'], r[f'cv_{k}_sd'] = s[f'{k}_mean'], s[f'{k}_sd']
            r['cv_roc_auc_pooled_oof'] = s.roc_auc_pooled_oof
            r['resolution_sensitivity_mean_abs_dp_at_40pct'] = rsi[e]
            r['cv_auc_at_40pct_resolution'] = R[(R.experiment == e) & (R.resolution_pct == 40) & (R['class'] == 'both')].roc_auc.iloc[0]
        else:
            r['note'] = 'class-weighting investigation only (fixed split); not cross-validated, not eligible for selection'
        rows.append(r)
    MC = pd.DataFrame(rows); MC.to_csv(K.OUT / 'final_model_comparison.csv', index=False)
    MC.to_csv(K.OUT / 'experiment_comparison.csv', index=False)
    # cross_validation_results.csv = fold rows + summary rows (Milestone 3 naming)
    pd.concat([F.assign(row_type='fold'), S.assign(row_type='summary')], ignore_index=True).to_csv(K.OUT / 'cross_validation_results.csv', index=False)
    cm = []
    for e in meta:
        v = pd.read_csv(K.RUNS / f'{e}_validation_predictions.csv')
        cm.append({'experiment': e, 'evaluation_set': 'fixed validation (n=42)', **TS.metrics(v.y, v.p_osteo)})
        if e in EXPS:
            p = P[P.experiment == e]; cm.append({'experiment': e, 'evaluation_set': 'CV pooled out-of-fold (n=234)', **TS.metrics(p.y, p.p_osteo)})
    if TP is not None:
        cm.append({'experiment': sel, 'evaluation_set': 'locked test (n=42), selected only', **TS.metrics(TP.y, TP.p_osteo)})
    pd.DataFrame(cm).to_csv(K.OUT / 'classification_metrics.csv', index=False)
    if (K.OUT / 'final_test_results.csv').exists():
        shutil.copyfile(K.OUT / 'final_test_results.csv', K.OUT / 'test_evaluation_results.csv')
    cfg = {'shared_configuration': TS.BASE, 'experiments': TS.EXPERIMENTS, 'random_seed': TS.SEED, 'resolution_levels': LEVELS,
           'per_experiment': {e: {k: meta[e][k] for k in ('best_epoch', 'epochs_run', 'class_weights', 'optimizer', 'selection',
                                                          'training_seconds')} for e in meta},
           'cv': {'definition': 'Preprocessing_Results/cv_folds_development_pool.csv', 'repeats_run': [0],
                  'epochs': 'fixed = selected epoch of the same experiment on the fixed validation split'},
           'selected_experiment': sel}
    (K.OUT / 'model_configurations.json').write_text(json.dumps(cfg, indent=1, default=float))

    fig_training_curves(H, meta)
    fig_roc_pr(P, TP, sel)
    if TP is not None:
        fig_confusion(P, TP, sel)
    fig_cv_comparison(F, sel)
    fig_foldwise(F)
    fig_resolution(R, RT_sel, sel)
    shutil.copyfile(K.FIG / 'cv_comparison.png', K.OUT / 'experiment_comparison.png')
    print(S[['experiment', 'roc_auc_mean', 'roc_auc_sd', 'balanced_accuracy_mean', 'recall_sensitivity_osteoporosis_mean', 'specificity_mean']].round(3))
    print(Cmp[Cmp.metric == 'roc_auc'].round(3).to_string())


if __name__ == '__main__':
    {'select': cmd_select, 'results': cmd_results}[sys.argv[1]]()
