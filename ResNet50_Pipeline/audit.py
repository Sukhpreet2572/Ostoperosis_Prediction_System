"""Independent audit of the CV outputs and the selection inputs (run BEFORE model selection), and of the
selected checkpoint (run after selection, before the test evaluation). Re-computes every selection quantity from the
raw prediction files without using the functions in analyze.py, and compares.

    python audit.py pre      # CV completeness, pairing, Holm family, selection criteria re-computation
    python audit.py post     # selected checkpoint == selected experiment's lowest-validation-loss checkpoint
Writes ResNet50_Results/audit_report.txt (appends).
"""
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

import common as K

EXPS = ['E1', 'E2', 'E3', 'E4']
LOG = []


def check(name, ok, detail=''):
    LOG.append(f"{'PASS' if ok else 'FAIL'}  {name}" + (f'  [{detail}]' if detail else ''))
    print(LOG[-1])
    return ok


def pre():
    cv = pd.read_csv(K.CV_CSV); cv = cv[cv.repeat == 0]
    sp = pd.read_csv(K.SPLIT_CSV)
    dev = set(sp[sp.assigned_split != 'test'].image_id)
    test = set(sp[sp.assigned_split == 'test'].image_id)
    P = {}
    for e in EXPS:
        for f in range(5):
            pf, hf = K.RUNS / 'cv' / f'{e}_r0_f{f}_predictions.csv', K.RUNS / 'cv' / f'{e}_r0_f{f}_history.csv'
            ok = pf.exists() and hf.exists()
            if ok:
                d = pd.read_csv(pf); h = pd.read_csv(hf)
                cols = ['p_osteo', 'p_osteo_marker_masked', 'p_osteo_res0.8', 'p_osteo_res0.6', 'p_osteo_res0.4', 'p_osteo_res0.2']
                ok = all(c in d for c in cols) and d[cols].notna().all().all() and d[cols].apply(lambda s: s.between(0, 1).all()).all()
                ok = ok and len(h) == json.loads((K.RUNS / f'{e}_metadata.json').read_text())['best_epoch'] and h.train_loss.notna().all()
                exp_ids = set(cv[cv.fold == f].record_id)
                ok = ok and set(d.image_id) == exp_ids and d.image_id.is_unique
                P[(e, f)] = d
            check(f'{e} fold {f}: predictions + history present, 6 probability columns valid, '
                  f'epochs = fixed-split best epoch, held-out ids = cv_folds fold {f}', ok)
    for e in EXPS:
        ids = pd.concat([P[(e, f)].image_id for f in range(5) if (e, f) in P])
        check(f'{e}: every development image held out exactly once', ids.is_unique and set(ids) == dev, f'{ids.nunique()} images')
        check(f'{e}: no test image in CV predictions', not (set(ids) & test))
    # pairing for comparisons
    for f in range(5):
        base = list(P[('E1', f)].image_id)
        check(f'fold {f}: same held-out images in the same order for E1-E4',
              all(list(P[(e, f)].image_id) == base for e in EXPS))
    labels_ok = all((P[(e, f)].y.values == P[('E1', f)].y.values).all() for e in EXPS for f in range(5))
    check('labels identical across experiments for every held-out image', labels_ok)
    # independent recomputation of fold AUCs vs analyze outputs
    import analyze as A
    Pall = A.cv_predictions(); F = A.fold_table(Pall)
    diffs = []
    for e in EXPS:
        for f in range(5):
            d = P[(e, f)]
            diffs.append(abs(roc_auc_score(d.y, d.p_osteo) - F[(F.experiment == e) & (F.fold == f)].roc_auc.iloc[0]))
            diffs.append(abs(balanced_accuracy_score(d.y, (d.p_osteo >= .5).astype(int)) -
                             F[(F.experiment == e) & (F.fold == f)].balanced_accuracy.iloc[0]))
    check('fold ROC-AUC and balanced accuracy match an independent sklearn recomputation', max(diffs) < 1e-12, f'max diff {max(diffs):.1e}')
    # Holm family
    C = A.comparisons(F, Pall)
    fam_ok = all(set(g.comparison) == {'E2 vs E1', 'E3 vs E1', 'E4 vs E1', 'E4 vs E2'} and len(g) == 4 for _, g in C.groupby('metric'))
    check('Holm family = exactly the 4 pre-specified comparisons, separately for each metric', fam_ok, f'metrics {sorted(C.metric.unique())}')
    holm_ok = True
    for m, g in C.groupby('metric'):
        p = g.nb_p_value.values; o = np.argsort(p); adj = np.minimum(1, np.maximum.accumulate((4 - np.arange(4)) * p[o]))
        ref = np.empty(4); ref[o] = adj
        holm_ok &= np.allclose(ref, g.nb_p_holm.values, equal_nan=True)
    check('Holm-adjusted p-values match an independent step-down computation', holm_ok)
    nb_ok = True
    for _, r in C.iterrows():
        a, b = r.comparison.split(' vs ')
        d = np.array([F[(F.experiment == a) & (F.fold == f)][r.metric].iloc[0] - F[(F.experiment == b) & (F.fold == f)][r.metric].iloc[0] for f in range(5)])
        nb_ok &= np.isclose(d.mean(), r.mean_fold_difference)
    check('paired fold differences recomputed fold-by-fold (same fold index)', nb_ok)
    # selection criteria recomputation
    mk = pd.read_csv(K.MARK / 'masking_log.csv'); mk = set(mk[mk.n_markers_masked > 0].image_id)
    rsi = {}
    for e in EXPS:
        d = pd.concat([P[(e, f)] for f in range(5)])
        per_cls = [np.abs(g['p_osteo_res0.4'] - g.p_osteo).mean() for _, g in d.groupby('label')]
        rsi[e] = float(np.mean(per_cls))
    R = A.resolution_sensitivity_index(A.resolution_table(Pall, 'cv'))
    check('resolution-sensitivity index (C2) = mean over classes of mean |dP| at 40 %, recomputed independently',
          all(abs(R[e] - rsi[e]) < 1e-12 for e in EXPS), str({k: round(v, 4) for k, v in rsi.items()}))
    probe = {}
    for e in ['E1', 'E2']:
        d = pd.concat([P[(e, f)] for f in range(5)]); g = d[d.image_id.isin(mk)]
        probe[e] = float((g.p_osteo_marker_masked - g.p_osteo).abs().mean())
    M = A.marker_table(Pall, F)
    mm = M[M.analysis.str.startswith('counterfactual') & (M['class'] == 'both')].set_index('experiment').mean_abs_delta_p
    check('marker criterion (C3) = mean |dP| on marker images when masked at inference (unmasked models), recomputed',
          all(abs(mm[e] - probe[e]) < 1e-12 for e in probe), str({k: round(v, 4) for k, v in probe.items()}))
    n_mk_dev = len(mk & dev)
    check('marker images in the CV pool counted once per unmasked model', all(
        int(M[(M.experiment == e) & (M['class'] == 'both') & M.analysis.str.startswith('counterfactual')].n_images_affected.iloc[0]) == n_mk_dev
        for e in ['E1', 'E2']), f'{n_mk_dev} development images with a reviewed marker')
    check('test set not opened (no test evaluation log, no test predictions)',
          not (K.OUT / 'test_evaluation_log.json').exists() and not (K.RUNS / 'test_predictions.csv').exists())
    # E3/E4 marker probe is uninformative by construction (inputs already masked): confirm
    same = all(np.allclose(P[(e, f)].p_osteo, P[(e, f)].p_osteo_marker_masked) for e in ['E3', 'E4'] for f in range(5))
    check('E3/E4 marker probe equals their own predictions (inputs already masked), so it is excluded from C3', same)


def post():
    rec = json.loads((K.OUT / 'final_model_selection_record.json').read_text())
    sel = rec['selected_experiment']
    ck = K.CKPT / f'{sel}_best.pth'
    h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()  # noqa: E731
    check('best_model.pth is byte-identical to the selected experiment checkpoint', h(K.OUT / 'best_model.pth') == h(ck), sel)
    import torch
    m = torch.load(K.OUT / 'best_model.pth', weights_only=False)['metadata']
    hist = pd.read_csv(K.RUNS / f'{sel}_history.csv')
    check('checkpoint metadata names the selected experiment', m['experiment'] == sel)
    check('checkpoint epoch = epoch with the lowest fixed-split validation loss', m['best_epoch'] == int(hist.loc[hist.val_loss.idxmin(), 'epoch']),
          f"epoch {m['best_epoch']}")
    check('selection record written before any test evaluation', not (K.OUT / 'test_evaluation_log.json').exists())


if __name__ == '__main__':
    mode = sys.argv[1]
    {'pre': pre, 'post': post}[mode]()
    with open(K.OUT / 'audit_report.txt', 'a', encoding='utf-8') as f:
        f.write(f'\n=== audit {mode} - {time.strftime("%Y-%m-%d %H:%M:%S")} ===\n' + '\n'.join(LOG) + '\n')
    n_fail = sum(l.startswith('FAIL') for l in LOG)
    print(f'{len(LOG)} checks, {n_fail} failed')
