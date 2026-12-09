"""Build ResNet50_Results/resnet50_baseline_report.pdf (+ copy resnet50_training_report.pdf) and
final_baseline_recommendations.txt. Every number is read from the saved result files; nothing is retrained or re-evaluated."""
import json
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RImage, Table, TableStyle, PageBreak, KeepTogether

import common as K

O = K.OUT
FIG = K.FIG
EXPS = ['E1', 'E2', 'E3', 'E4']
LAB = {'E1': 'E1 standard', 'E2': 'E2 resolution aug.', 'E3': 'E3 marker-masked', 'E4': 'E4 combined', 'E1u': 'E1u unweighted loss'}

# ------------------------------------------------------------------ inputs
S = pd.read_csv(O / 'cross_validation_summary.csv').set_index('experiment')
F = pd.read_csv(O / 'fold_level_results.csv')
C = pd.read_csv(O / 'experiment_statistical_comparisons.csv')
FM = pd.read_csv(O / 'final_model_comparison.csv').set_index('experiment')
T = pd.read_csv(O / 'final_test_results.csv').iloc[0]
RES = pd.read_csv(O / 'resolution_sensitivity_results.csv')
MK = pd.read_csv(O / 'marker_masking_results.csv')
REP = pd.read_csv(O / 'reproducibility_analysis.csv')
NV = pd.read_csv(O / 'run_to_run_vs_configuration.csv')
COMP = pd.read_csv(O / 'cv_run_completeness.csv')
SEL = json.loads((O / 'final_model_selection_record.json').read_text())
TLOG = json.loads((O / 'test_evaluation_log.json').read_text())
ENV = json.loads((O / 'environment_and_verification.json').read_text())
META = {e: json.loads((K.RUNS / f'{e}_metadata.json').read_text()) for e in EXPS + ['E1u']}
DEC = pd.read_csv(K.MARK / 'marker_review_decisions.csv')
MLOG = pd.read_csv(K.MARK / 'masking_log.csv')
AUDIT = (O / 'audit_report.txt').read_text()
sel = SEL['selected_experiment']
cfg = META[sel]['config']

# ------------------------------------------------------------------ styles (same family as the preprocessing report)
ss = getSampleStyleSheet()
body = ParagraphStyle('b', parent=ss['BodyText'], fontSize=9.2, leading=12.4, spaceAfter=4)
small = ParagraphStyle('s', parent=body, fontSize=7.6, leading=9.6, textColor=colors.HexColor('#444444'))
cell = ParagraphStyle('c', parent=body, fontSize=7.4, leading=9, spaceAfter=0)
h1 = ParagraphStyle('h1', parent=ss['Heading1'], fontSize=14, spaceBefore=8, spaceAfter=6, textColor=colors.HexColor('#193a56'))
h2 = ParagraphStyle('h2', parent=ss['Heading2'], fontSize=11, spaceBefore=6, spaceAfter=4, textColor=colors.HexColor('#193a56'))
title = ParagraphStyle('t', parent=ss['Title'], fontSize=17, leading=21, textColor=colors.HexColor('#193a56'))
callout = ParagraphStyle('k', parent=body, backColor=colors.HexColor('#fff4e5'), borderColor=colors.HexColor('#f2a600'),
                         borderWidth=.6, borderPadding=6, spaceBefore=6, spaceAfter=10)
okbox = ParagraphStyle('ok', parent=callout, backColor=colors.HexColor('#eaf6ef'), borderColor=colors.HexColor('#2e9e5b'))
infobox = ParagraphStyle('in', parent=callout, backColor=colors.HexColor('#eef3f8'), borderColor=colors.HexColor('#193a56'))
W = A4[0] - 3.2 * cm


def P(t, st=body): return Paragraph(t, st)


def tbl(rows, widths, fs=7.6, header=True, bold_rows=()):
    st_ = ParagraphStyle('x', parent=cell, fontSize=fs, leading=fs + 1.7)
    data = [[c if isinstance(c, Paragraph) else Paragraph(str(c), st_) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    s = [('GRID', (0, 0), (-1, -1), .3, colors.HexColor('#c8c8c8')), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
         ('LEFTPADDING', (0, 0), (-1, -1), 3), ('RIGHTPADDING', (0, 0), (-1, -1), 3), ('TOPPADDING', (0, 0), (-1, -1), 2),
         ('BOTTOMPADDING', (0, 0), (-1, -1), 2), ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f6f8fa')])]
    if header: s.append(('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e3ebf2')))
    for r in bold_rows: s.append(('BACKGROUND', (0, r), (-1, r), colors.HexColor('#fdf0e6')))
    t.setStyle(TableStyle(s)); return t


def img(path, width, max_h=None):
    with Image.open(path) as im: w, h = im.size
    hh = width * h / w
    if max_h and hh > max_h: width, hh = width * max_h / hh, max_h
    return RImage(str(path), width=width, height=hh)


def figure(path, caption, width=W, max_h=None):
    return KeepTogether([img(path, width, max_h), P(caption, small), Spacer(1, 6)])


def f3(x): return f'{x:.3f}'
def f2(x): return f'{x:.2f}'
def ms(e, m): return f"{S.loc[e, m + '_mean']:.3f} ± {S.loc[e, m + '_sd']:.3f}"
def ci(m): return f"{T[m]:.3f} ({T[m + '_ci_low']:.3f}–{T[m + '_ci_high']:.3f})"


# ------------------------------------------------------------------ derived numbers
n_dev = int(COMP.groupby('experiment').n_held_out.sum().iloc[0])
fold_n = COMP[COMP.experiment == 'E1'].n_held_out.tolist()
res = RES[(RES.evaluation == 'cv_out_of_fold')]
rtest = RES[RES.evaluation == 'locked_test_selected_only']
def rv(d, e, pct, cls, col): return float(d[(d.experiment == e) & (d.resolution_pct == pct) & (d['class'] == cls)][col].iloc[0])
rsi = SEL['resolution_sensitivity_index_40pct']
rep_p = REP[REP.output == 'p_osteo']
nv = NV.set_index('comparison'); rr = nv.loc['E1 vs E1 first pass']
src_tab = pd.crosstab(DEC.source, DEC.decision)
mk_cls = pd.crosstab(DEC[DEC.decision == 'marker'].source, DEC[DEC.decision == 'marker'].label)
n_mark = int((DEC.decision == 'marker').sum()); det_found = int(src_tab.loc['source_detector', 'marker'])
det_rej = int(src_tab.loc['source_detector', 'not_marker']); man_add = int(src_tab.loc['manual_review', 'marker'])
det_cov = {c: (int(mk_cls.loc['source_detector', c]), int(mk_cls[c].sum())) for c in ['Normal', 'Osteoporosis']}
MLOG['has'] = MLOG.n_markers_masked > 0
prev = MLOG.groupby('label').has.mean()
mk = MK.set_index(['analysis', 'experiment', 'class'])
cf = MK[MK.analysis.str.startswith('counterfactual: markers')].set_index(['experiment', 'class'])
cft = MK[MK.analysis.str.startswith('counterfactual on locked')].iloc[0]
tr = MK[MK.analysis.str.startswith('trained on')].set_index('experiment')
cmp_ = C.set_index(['comparison', 'metric'])
tp, fn_, tn, fp = int(T.tp), int(T.fn), int(T.tn), int(T.fp)

story = []
# ================================================================== title page
story += [P('ResNet-50 Baseline: Cross-Validation, Shortcut Analyses and Final Test Evaluation', title),
          P('Exploratory classification of dataset-labelled Normal and Osteoporosis knee radiographs', h2),
          P('Project: <i>Robust and Uncertainty-Aware Osteoporosis Risk Classification from Knee X-rays with an AI Health Assistant</i>. '
            f"Milestone 3 baseline. Report generated from the saved result files in <i>ResNet50_Results/</i>. "
            f"Selection record written {SEL['written_at']}; test set evaluated once at {TLOG['evaluated_at']}.", body),
          P('<b>Status: exploratory binary Normal-versus-Osteoporosis pilot, not a clinically validated diagnostic system.</b> '
            'Labels are the dataset folder names (not DXA-confirmed); patient-level independence between images cannot be confirmed; '
            'the sample is small (276 images, 42 in the test set); and known acquisition/presentation differences between the classes '
            '(source resolution, laterality-marker frequency) remain partly confounded with the label. No result in this report is '
            'evidence of clinical diagnostic ability.', callout)]

story += [P('Summary', h1)]
summ = [
    f"<b>Cross-validation completed:</b> all 20 experiment-fold runs (E1-E4 × 5 folds, repeat 0) finished with valid predictions and "
    f"training histories; each of the {n_dev} development images was held out exactly once per experiment (pre-selection audit: 43 checks, 0 failed).",
    f"<b>CV performance (mean ± SD over 5 folds):</b> ROC-AUC {ms('E1', 'roc_auc')} (E1), {ms('E2', 'roc_auc')} (E2), "
    f"{ms('E3', 'roc_auc')} (E3), {ms('E4', 'roc_auc')} (E4). The differences between configurations (≤ 0.013) are about one-fifth "
    "of the fold-to-fold SD. No paired comparison is statistically distinguishable (all Holm-adjusted p = 1.0; exploratory, 5 folds).",
    f"<b>Selected configuration: {LAB[sel]}</b>, chosen with the amended multi-criteria rule on development data only. "
    f"The originally pre-registered rule would have chosen <b>{SEL['preregistered_rule_outcome_for_reference']}</b>. "
    "The amendment was written after the first-pass E1 fold results had been seen (disclosed in Section 9).",
    f"<b>Single locked-test evaluation ({sel}, threshold 0.5, n = 42):</b> ROC-AUC {ci('roc_auc')}, balanced accuracy "
    f"{ci('balanced_accuracy')}, sensitivity {tp}/{tp + fn_} = {T.recall_sensitivity_osteoporosis:.3f}, specificity {tn}/{tn + fp} = "
    f"{T.specificity:.3f} (95 % bootstrap CIs). The intervals are wide.",
    "<b>Shortcut sensitivity persists.</b> Lowering resolution lowers P(Osteoporosis) in every configuration. With resolution "
    f"augmentation (E2) this shift is about 30 % smaller than for E1, but at 40 % resolution the CV sensitivity of E2 still falls from "
    f"{rv(res, 'E2', 100, 'both', 'sensitivity'):.2f} to {rv(res, 'E2', 40, 'both', 'sensitivity'):.2f}. Masking laterality markers "
    f"raises P(Osteoporosis), so markers act as Normal-associated cues; E2 is more marker-sensitive than E1 (mean |ΔP| "
    f"{cf.loc[('E2', 'both'), 'mean_abs_delta_p']:.3f} vs {cf.loc[('E1', 'both'), 'mean_abs_delta_p']:.3f}).",
    f"<b>Run-to-run variation is not negligible.</b> The same configuration, seed and data, run in a separate process, gave per-image "
    f"probability differences of up to {rep_p.max_abs_prob_difference.max():.2f} and {int(rep_p.classification_changes.sum())} changed "
    f"classifications out of {n_dev}. This affects AUC by only ~0.002 on average, but it is a lower bound on training variability: "
    "seed-to-seed variation was not measured.",
]
story += [P('• ' + s_) for s_ in summ]
story += [P('MC Dropout, Deep Ensembles, calibration and Grad-CAM have <b>not</b> been started. They await researcher review and approval.', infobox)]
story += [PageBreak()]

# ================================================================== 1 data & protocol
sc = ENV['split_counts']
story += [P('1. Data, splits and evaluation protocol', h1)]
story += [tbl([['Partition', 'Normal', 'Osteoporosis', 'Total', 'Use'],
               ['Train', sc['Normal']['train'], sc['Osteoporosis']['train'], sc['Normal']['train'] + sc['Osteoporosis']['train'],
                'fixed-split training'],
               ['Validation', sc['Normal']['validation'], sc['Osteoporosis']['validation'],
                sc['Normal']['validation'] + sc['Osteoporosis']['validation'], 'early stopping / checkpoint only'],
               ['Development pool (train + validation)', sc['Normal']['train'] + sc['Normal']['validation'],
                sc['Osteoporosis']['train'] + sc['Osteoporosis']['validation'], n_dev, '5-fold group CV (repeat 0); model selection'],
               ['Test (locked)', sc['Normal']['test'], sc['Osteoporosis']['test'], sc['Normal']['test'] + sc['Osteoporosis']['test'],
                'opened once, selected model only']],
              [5.2 * cm, 1.8 * cm, 2.2 * cm, 1.5 * cm, W - 10.7 * cm])]
story += [Spacer(1, 4), P(
    f"Inputs are the locked 224 × 224 grayscale <i>knee_crop</i> PNGs from the preprocessing milestone, replicated to three channels and "
    "ImageNet-normalised. Original and cleaned images were never modified; marker-masked copies are separate derived files "
    "(<i>derived_inputs/knee_crop_marker_masked</i>). One image per <i>split_group_id</i>; no group crosses partitions or CV folds. "
    f"CV folds hold out {', '.join(map(str, fold_n))} images. Patient identifiers are not available, so <b>patient-level independence "
    "is not confirmed</b>; two images of the same patient in different groups cannot be excluded.")]
story += [P(f"<b>Test-set lock.</b> Before the single test evaluation, the SHA-256 of every test image was recomputed and matched "
            f"<i>test_set_lock.json</i> (n = {TLOG['lock']['n_test']}, combined hash <font face='Courier'>{TLOG['lock']['combined_sha256'][:16]}…</font>, "
            f"status: {TLOG['lock']['status']}). The test set was evaluated exactly once ({TLOG['evaluations_of_test_set']} evaluation logged), "
            "after the selection record had been written. No threshold was tuned and no other experiment was run on it.", okbox)]

# ================================================================== 2 model & training
story += [P('2. Model, transfer learning and augmentation', h1)]
a = cfg['architecture']; tl = cfg['transfer_learning']; ab = cfg['augmentation_base']; ar = cfg['augmentation_resolution']
story += [tbl([['Component', 'Setting'],
               ['Backbone', f"ResNet-50, {a['weights']}; {a['batchnorm']}"],
               ['Head', a['head'] + ' (Normal = 0, Osteoporosis = 1)'],
               ['Stage 1', f"train fc only, lr {tl['stage1']['lr']}, {tl['stage1']['epochs']} epochs"],
               ['Stage 2', f"train layer4 + fc, lr {tl['stage2']['lr']}, {tl['stage2']['schedule']}"],
               ['Optimiser / loss', f"AdamW (weight decay {cfg['optimizer']['weight_decay']}); CrossEntropyLoss, {cfg['class_weighting']}"],
               ['Batch / epochs', f"batch {cfg['batch_size']}; at most {cfg['max_epochs']} epochs; early stopping on {cfg['early_stopping']['monitor']}, "
                                  f"patience {cfg['early_stopping']['patience']}; checkpoint = {cfg['early_stopping']['checkpoint']}"],
               ['CV training', 'each fold trains for a fixed number of epochs = that experiment\'s fixed-split best epoch, same schedule, '
                               'no early stopping on the held-out fold'],
               ['Decision threshold', f"{cfg['threshold']} on P(Osteoporosis), never tuned"],
               ['Base augmentation (training only)', f"rotation ±{ab['rotation_deg']:.0f}°, translation ±{100 * ab['translate_frac']:.0f} %, "
                f"scale {ab['scale'][0]}–{ab['scale'][1]}, brightness/contrast ×{ab['brightness_factor'][0]}–{ab['brightness_factor'][1]}, "
                f"Gaussian noise p {ab['gaussian_noise']['p']} (σ ≤ {ab['gaussian_noise']['sigma'][1]}); {ab['flips']}"],
               ['Resolution augmentation (E2, E4)', f"p {ar['p']}: scale factor {ar['scale_factor'][0]}–{ar['scale_factor'][1]}, {ar['down']} "
                f"down-sampling, {ar['up']} up-sampling; mild blur p {ar['mild_blur']['p']} (σ {ar['mild_blur']['sigma'][0]}–{ar['mild_blur']['sigma'][1]})"],
               ['Class imbalance', 'balanced class weights; no SMOTE or duplication. E1u (unweighted) run on the fixed split as the class-weight investigation'],
               ['Reproducibility', f"seed {META[sel]['random_seed']}; torch.use_deterministic_algorithms(True); CPU only "
                                   f"({ENV['environment']['cpu_name']}, {ENV['environment']['torch_threads']} threads), torch {ENV['environment']['torch']}"]],
              [4.2 * cm, W - 4.2 * cm])]
story += [Spacer(1, 6), P('Experiments', h2)]
story += [tbl([['ID', 'Configuration', 'Marker-masked inputs', 'Resolution aug.', 'Fixed-split best epoch', 'Fixed-val AUC', 'Fixed-val bal. acc.']] +
              [[e, FM.loc[e, 'description'], 'yes' if FM.loc[e, 'marker_masked'] else 'no', 'yes' if FM.loc[e, 'resolution_aug'] else 'no',
                int(FM.loc[e, 'fixed_split_best_epoch']), f3(FM.loc[e, 'fixed_validation_roc_auc']), f3(FM.loc[e, 'fixed_validation_balanced_accuracy'])]
               for e in EXPS + ['E1u']],
              [1 * cm, 5.6 * cm, 2.2 * cm, 1.9 * cm, 2.2 * cm, 1.7 * cm, W - 14.6 * cm])]
story += [P('Fixed-split validation (n = 42) was used to choose each checkpoint, so these values are optimistic and were not used for '
            'model selection. E1u is the class-weighting investigation (validation AUC '
            f"{FM.loc['E1u', 'fixed_validation_roc_auc']:.3f} vs {FM.loc['E1', 'fixed_validation_roc_auc']:.3f} weighted, balanced accuracy "
            f"{FM.loc['E1u', 'fixed_validation_balanced_accuracy']:.3f} vs {FM.loc['E1', 'fixed_validation_balanced_accuracy']:.3f}): no material benefit either way on 42 images, so balanced weighting was kept as specified. E1u was not cross-validated.", small)]
story += [figure(FIG / 'training_curves.png', 'Figure 1. Fixed-split training and validation curves (<i>training_curves.png</i>). Validation loss '
                 'rises after epochs 10-14 in every run (over-fitting of a 23.5 M-parameter network to 192 images); the checkpoint is the epoch '
                 'with the lowest validation loss. Training curves use augmented inputs.', max_h=22 * cm)]
story += [PageBreak()]

# ================================================================== 3 CV results
story += [P('3. Cross-validation results (development pool, repeat 0)', h1)]
mets = [('roc_auc', 'ROC-AUC'), ('pr_auc_osteoporosis', 'PR-AUC'), ('balanced_accuracy', 'Bal. acc.'),
        ('recall_sensitivity_osteoporosis', 'Sensitivity'), ('specificity', 'Specificity'), ('f1_osteoporosis', 'F1 (Ost.)'),
        ('accuracy', 'Accuracy')]
rows = [['Exp.'] + [m[1] for m in mets] + ['Pooled OOF AUC']]
for e in EXPS:
    rows.append([e + (' (sel.)' if e == sel else '')] + [ms(e, m) for m, _ in mets] + [f3(S.loc[e, 'roc_auc_pooled_oof'])])
story += [tbl(rows, [1.5 * cm] + [(W - 3.6 * cm) / 7] * 7 + [2.1 * cm], fs=7.1, bold_rows=[EXPS.index(sel) + 1])]
story += [P('Mean ± SD over the 5 held-out folds; threshold 0.5. Pooled OOF = all 234 out-of-fold predictions ranked together '
            '(differs slightly from the fold mean because fold models are not calibrated to one another). Full table: '
            '<i>cross_validation_summary.csv</i>; per fold: <i>fold_level_results.csv</i>.', small)]
frows = [['Fold (n)'] + [f'{e} AUC' for e in EXPS] + [f'{e} bal. acc.' for e in EXPS]]
for f in range(5):
    d = F[F.fold == f].set_index('experiment')
    frows.append([f'{f + 1} ({int(d.n.iloc[0])})'] + [f3(d.loc[e, 'roc_auc']) for e in EXPS] + [f3(d.loc[e, 'balanced_accuracy']) for e in EXPS])
story += [Spacer(1, 4), tbl(frows, [1.8 * cm] + [(W - 1.8 * cm) / 8] * 8, fs=7.3)]
story += [P('Fold numbers 1-5 correspond to fold index 0-4 in the CSV files. The same held-out images are used for every experiment within a fold.', small)]
story += [figure(FIG / 'cv_comparison.png', 'Figure 2. Mean ± SD over folds with the individual folds (faint dots) '
                 '(<i>cv_comparison.png</i>, also saved as <i>experiment_comparison.png</i>). SD bars that cross 1.0 reflect the wide fold spread, '
                 'not values above 1.')]
story += [figure(FIG / 'foldwise_performance.png', 'Figure 3. Fold-wise performance (<i>foldwise_performance.png</i>). Fold 1 is the hardest for '
                 'every configuration (AUC 0.77-0.78) and fold 4 the easiest (0.95-0.97): the fold effect is larger than any configuration effect. '
                 'Threshold-dependent metrics (sensitivity, specificity) swing much more than AUC, e.g. E3 sensitivity 0.29 in fold 5.')]
story += [figure(FIG / 'roc_curves.png', 'Figure 4. ROC curves (<i>roc_curves.png</i>). Left: pooled CV out-of-fold predictions per experiment. '
                 'Right: the locked test set, selected configuration only.', max_h=7.6 * cm)]
story += [figure(FIG / 'precision_recall_curves.png', 'Figure 5. Precision-recall curves (<i>precision_recall_curves.png</i>); AP = average '
                 'precision; dashed line = Osteoporosis prevalence.', max_h=7.6 * cm)]
story += [figure(FIG / 'confusion_matrices.png', 'Figure 6. Confusion matrices at threshold 0.5 (<i>confusion_matrices.png</i>): '
                 'pooled CV out-of-fold for E1-E4 (n = 234 each) and the locked test set for the selected configuration (n = 42).')]

# ================================================================== 4 statistics
story += [PageBreak(), P('4. Paired comparisons between configurations (exploratory)', h1)]
crow = [['Comparison', 'Metric', 'Mean fold diff.', 'SD', 'Folds better', 'NB t', 'p', 'p (Holm)', 'Pooled OOF ΔAUC (95 % CI)']]
mlab = {'roc_auc': 'ROC-AUC', 'balanced_accuracy': 'Bal. acc.', 'recall_sensitivity_osteoporosis': 'Sensitivity', 'specificity': 'Specificity'}
for r in C.itertuples():
    crow.append([r.comparison, mlab[r.metric], f'{r.mean_fold_difference:+.3f}', f3(r.sd_fold_difference), f'{r.folds_a_better}/5',
                 f2(r.nb_corrected_t), f3(r.nb_p_value), f3(r.nb_p_holm),
                 '' if pd.isna(r.pooled_oof_auc_difference) else f'{r.pooled_oof_auc_difference:+.3f} ({r.bootstrap_ci_low:+.3f} to {r.bootstrap_ci_high:+.3f})'])
story += [tbl(crow, [1.8 * cm, 1.8 * cm, 1.8 * cm, 1.1 * cm, 1.5 * cm, 1.1 * cm, 1.1 * cm, 1.4 * cm, W - 11.6 * cm], fs=7)]
story += [P('Paired fold differences (first − second experiment) on identical held-out images. Nadeau-Bengio corrected resampled t-test '
            '(n_test/n_train = 47/187, 4 df); Holm adjustment across the family of four pre-specified comparisons, '
            'separately for each metric. "Folds better" counts folds where the first experiment is strictly higher (ties not counted). '
            'Pooled OOF ΔAUC: paired stratified bootstrap (2,000 resamples) of the pooled out-of-fold AUC difference. '
            'Source: <i>experiment_statistical_comparisons.csv</i>.', small)]
story += [P('<b>Interpretation.</b> No comparison is distinguishable from zero: every Holm-adjusted p-value is 1.0 and every bootstrap '
            'interval for the pooled AUC difference includes 0. With five folds the test has very little power; the corrected test has 4 '
            'degrees of freedom. The absence of a significant difference is therefore <b>not</b> evidence that the configurations are '
            'equivalent. All inference here is exploratory.', callout)]
story += [PageBreak()]

# ================================================================== 5 reproducibility
story += [P('5. Reproducibility: run-to-run variation vs configuration differences', h1)]
story += [P('The first CV pass was interrupted after the five E1 folds, when the resolution sweep was extended; those five folds were '
            'archived (<i>runs/cv_first_pass/</i>) and all 20 folds were re-run. Both sets of outputs are kept. The E1 first pass and the '
            'E1 rerun used identical code paths for training, the same seed, data, folds and machine, but different processes. Within one '
            'process training is bit-identical (determinism check passed); across processes the CPU math libraries (MKL/oneDNN) produced '
            'tiny floating-point differences that first changed the training loss at epoch 6 and then propagated.')]
rrows = [['Fold', 'n', 'Max |ΔP|', 'Mean |ΔP|', 'Pearson r', 'Class changes', 'AUC first → rerun', 'ΔAUC', 'Bal. acc. first → rerun', 'Δ bal. acc.',
          'Max |ΔP| at 40 % res.']]
for f in range(5):
    r = REP[(REP.fold == f) & (REP.output == 'p_osteo')].iloc[0]; r4 = REP[(REP.fold == f) & (REP.output == 'p_osteo_res0.4')].iloc[0]
    rrows.append([f + 1, int(r.n_images), f3(r.max_abs_prob_difference), f3(r.mean_abs_prob_difference), f'{r.pearson_correlation:.4f}',
                  int(r.classification_changes), f'{r.roc_auc_first:.3f} → {r.roc_auc_rerun:.3f}', f'{r.roc_auc_difference:+.4f}',
                  f'{r.balanced_accuracy_first:.3f} → {r.balanced_accuracy_rerun:.3f}', f'{r.balanced_accuracy_difference:+.4f}',
                  f3(r4.max_abs_prob_difference)])
story += [tbl(rrows, [0.9 * cm, 0.8 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm, 2.3 * cm, 1.3 * cm, 2.3 * cm, 1.4 * cm, W - 14.6 * cm], fs=7)]
story += [P('Source: <i>reproducibility_analysis.csv</i> (also includes the 60 % resolution output). The first pass computed only the 60 % '
            'and 40 % resolution probes, so only those can be compared.', small)]
story += [P(f"<b>The run-to-run differences are not negligible.</b> In folds 3 and 5 single-image probabilities moved by "
            f"{rep_p.max_abs_prob_difference.nlargest(2).min():.2f}-{rep_p.max_abs_prob_difference.max():.2f} "
            f"(and by up to {REP[REP.output != 'p_osteo'].max_abs_prob_difference.max():.2f} under the 40 % resolution probe), and "
            f"{int(rep_p.classification_changes.sum())} images changed class at threshold 0.5 without any change in data, seed or "
            "configuration. For any single image near the decision boundary the prediction is therefore not reproducible to better than "
            "about ±0.13. This is a lower bound on training variability: a different seed, data order or hardware would be expected to "
            "change predictions more, and seed-to-seed variation has not been measured.", callout)]
nrows = [['Comparison (same 234 images)', 'Mean |ΔP|', 'Median', '95th pct.', 'Max', '|ΔP| > 0.10', 'Class changes', 'Δ mean fold AUC',
          'Δ mean fold bal. acc.', 'Δ RSI (40 %)']]
for _, r in NV.iterrows():
    nrows.append([r.comparison + (' (run-to-run)' if r.kind.startswith('run') else ''), f3(r.mean_abs_prob_difference), f3(r.median_abs_prob_difference),
                  f3(r.p95_abs_prob_difference), f3(r.max_abs_prob_difference), int(r['images_abs_diff_over_0.10']), r.classification_changes,
                  f'{r.diff_mean_fold_roc_auc:+.4f}', f'{r.diff_mean_fold_balanced_accuracy:+.4f}', f'{r.diff_resolution_sensitivity_index_40pct:+.4f}'])
story += [Spacer(1, 4), KeepTogether([tbl(nrows, [3.6 * cm, 1.4 * cm, 1.3 * cm, 1.4 * cm, 1.2 * cm, 1.4 * cm, 1.4 * cm, 1.7 * cm, 1.8 * cm, W - 15.2 * cm],
                                          fs=7, bold_rows=[1]),
                                      P('Source: <i>run_to_run_vs_configuration.csv</i>. RSI = resolution-sensitivity index (Section 6). Differences '
                                        'are second minus first experiment.', small)])]
cfg_rows = NV[NV.kind == 'configuration']
story += [P(f"<b>What the comparison shows.</b> At the level of individual images, changing the configuration moves predictions far more "
            f"than re-running it: mean |ΔP| {cfg_rows.mean_abs_prob_difference.min():.2f}-{cfg_rows.mean_abs_prob_difference.max():.2f} vs "
            f"{rr.mean_abs_prob_difference:.3f} (7-10 ×), and {int(cfg_rows.classification_changes.min())}-{int(cfg_rows.classification_changes.max())} "
            f"class changes vs {int(rr.classification_changes)}. The configurations therefore learn materially different decision functions. "
            f"At the level of summary metrics the picture is different: the run-to-run change in mean fold AUC ({rr.diff_mean_fold_roc_auc:+.4f}) "
            f"is the same order of magnitude as the AUC differences between configurations ({cfg_rows.diff_mean_fold_roc_auc.abs().min():.4f}-"
            f"{cfg_rows.diff_mean_fold_roc_auc.abs().max():.4f}). E4 vs E1 ({nv.loc['E4 vs E1', 'diff_mean_fold_roc_auc']:+.4f}) is barely above it. "
            f"The larger balanced-accuracy differences (up to {cfg_rows.diff_mean_fold_balanced_accuracy.abs().max():.3f}; E3 vs E2 is only "
            f"{nv.loc['E3 vs E2', 'diff_mean_fold_balanced_accuracy']:+.4f}) and RSI differences "
            f"(up to {cfg_rows.diff_resolution_sensitivity_index_40pct.abs().max():.3f}) are well above the single measured run-to-run change "
            f"({rr.diff_mean_fold_balanced_accuracy:+.4f} and {rr.diff_resolution_sensitivity_index_40pct:+.4f}). That measurement is one pair "
            "of runs, so it is not a variance estimate. In particular the E4-vs-E2 RSI gap that decided criterion C2 "
            f"({abs(nv.loc['E4 vs E2', 'diff_resolution_sensitivity_index_40pct']):.4f}, just outside the 0.02 band) cannot be said to exceed "
            "seed-level noise.")]

# ================================================================== 6 resolution
story += [PageBreak(), P('6. Resolution sensitivity', h1)]
story += [P('Each held-out image was down-sampled to 80/60/40/20 % of 224 px (antialiased bilinear) and up-sampled back (bilinear), then '
            'passed through the same fold model, with no retraining. The same sweep was applied once to the locked test set for the '
            f"selected model. Resolution-sensitivity index (RSI, criterion C2) = mean over the two classes of the mean |ΔP(Osteoporosis)| "
            f"at 40 %. RSI: " + ', '.join(f'{e} {rsi[e]:.3f}' for e in EXPS) + '.')]
rrw = [['Exp.', 'Res.', 'Normal: mean P', 'Normal: mean ΔP', 'Normal: consistency', 'Ost.: mean P', 'Ost.: mean ΔP', 'Ost.: consistency',
        'AUC', 'Bal. acc.', 'Sens.', 'Spec.']]
hl = []
for e in EXPS:
    for pct in [100, 80, 60, 40, 20]:
        rrw.append([e, f'{pct} %', f2(rv(res, e, pct, 'Normal', 'mean_p_osteo')), f"{rv(res, e, pct, 'Normal', 'mean_delta_p_vs_100'):+.3f}",
                    f2(rv(res, e, pct, 'Normal', 'prediction_consistency_vs_100')), f2(rv(res, e, pct, 'Osteoporosis', 'mean_p_osteo')),
                    f"{rv(res, e, pct, 'Osteoporosis', 'mean_delta_p_vs_100'):+.3f}", f2(rv(res, e, pct, 'Osteoporosis', 'prediction_consistency_vs_100')),
                    f3(rv(res, e, pct, 'both', 'roc_auc')), f3(rv(res, e, pct, 'both', 'balanced_accuracy')),
                    f2(rv(res, e, pct, 'both', 'sensitivity')), f2(rv(res, e, pct, 'both', 'specificity'))])
        if pct == 40: hl.append(len(rrw) - 1)
for pct in [100, 80, 60, 40, 20]:
    rrw.append([f'{sel} test', f'{pct} %', f2(rv(rtest, sel, pct, 'Normal', 'mean_p_osteo')), f"{rv(rtest, sel, pct, 'Normal', 'mean_delta_p_vs_100'):+.3f}",
                f2(rv(rtest, sel, pct, 'Normal', 'prediction_consistency_vs_100')), f2(rv(rtest, sel, pct, 'Osteoporosis', 'mean_p_osteo')),
                f"{rv(rtest, sel, pct, 'Osteoporosis', 'mean_delta_p_vs_100'):+.3f}", f2(rv(rtest, sel, pct, 'Osteoporosis', 'prediction_consistency_vs_100')),
                f3(rv(rtest, sel, pct, 'both', 'roc_auc')), f3(rv(rtest, sel, pct, 'both', 'balanced_accuracy')),
                f2(rv(rtest, sel, pct, 'both', 'sensitivity')), f2(rv(rtest, sel, pct, 'both', 'specificity'))])
story += [tbl(rrw, [1.4 * cm, 1 * cm] + [(W - 2.4 * cm) / 10] * 10, fs=6.9, bold_rows=hl)]
story += [P('CV rows: pooled out-of-fold, n = 234 (131 Normal, 103 Osteoporosis); test rows: n = 42 (24 / 18). Mean ΔP = mean change in '
            'P(Osteoporosis) relative to 100 %; consistency = fraction of images whose class at threshold 0.5 is unchanged. 40 % rows are shaded. '
            'Source: <i>resolution_sensitivity_results.csv</i>.', small)]
story += [figure(FIG / 'resolution_sensitivity.png', 'Figure 7. Resolution sensitivity (<i>resolution_sensitivity.png</i>): mean P(Osteoporosis) '
                 'by class and ROC-AUC across the five resolutions; dashed grey = selected model on the locked test set.')]
e1o, e2o = rv(res, 'E1', 40, 'Osteoporosis', 'mean_delta_p_vs_100'), rv(res, 'E2', 40, 'Osteoporosis', 'mean_delta_p_vs_100')
story += [P('<b>Findings.</b> (1) Reducing resolution moves every configuration towards "Normal", much more for Osteoporosis images than for '
            f"Normal images (40 %: E1 mean ΔP {e1o:+.2f} for Osteoporosis vs {rv(res, 'E1', 40, 'Normal', 'mean_delta_p_vs_100'):+.2f} for Normal). "
            f"(2) Resolution augmentation reduces but does not remove this: at 40 % E2 shifts Osteoporosis images by {e2o:+.2f} and E4 by "
            f"{rv(res, 'E4', 40, 'Osteoporosis', 'mean_delta_p_vs_100'):+.2f}. E2 keeps {rv(res, 'E2', 40, 'Osteoporosis', 'prediction_consistency_vs_100'):.0%} "
            f"of Osteoporosis classifications vs {rv(res, 'E1', 40, 'Osteoporosis', 'prediction_consistency_vs_100'):.0%} for E1. "
            '(3) Ranking is almost unaffected down to 40 % (AUC changes ≤ 0.02 in CV, and is stable on the test set); the loss is a '
            'systematic shift of the probabilities, so threshold-0.5 sensitivity collapses (E2: '
            f"{rv(res, 'E2', 100, 'both', 'sensitivity'):.2f} → {rv(res, 'E2', 40, 'both', 'sensitivity'):.2f} in CV, "
            f"{rv(rtest, sel, 100, 'both', 'sensitivity'):.2f} → {rv(rtest, sel, 40, 'both', 'sensitivity'):.2f} on test). "
            '(4) Masking markers does not change resolution sensitivity (E3 ≈ E1).')]
story += [P('<b>Caution in interpretation.</b> The models\' evidence for "Osteoporosis" depends on fine-scale image content. That content '
            'could be trabecular bone texture, which would be clinically relevant, or the texture, noise and sharpness signature of the '
            'acquisition source. The preprocessing analysis found the source differs by class: Normal images come from larger originals, '
            'median crop side 752 vs 475 source pixels, separation AUC 0.80. These probes cannot tell the two apart. Lower resolution '
            'sensitivity in E2/E4 is a robustness property only. It is <b>not</b> evidence that clinically meaningful information is '
            'preserved. It may equally mean that the model has learned to rely less on fine detail, including any genuine trabecular signal.',
            callout)]

# ================================================================== 7 markers
story += [P('7. Laterality-marker analysis', h1)]
story += [P('Four separate questions are kept apart: (a) how well the automatic detector found markers, (b) what manual review '
            'changed, (c) how good the masks are, and (d) how predictions change when markers are masked.')]
story += [P('(a) Detector coverage', h2)]
story += [tbl([['', 'Normal', 'Osteoporosis', 'All'],
               ['Markers confirmed on review (images)', det_cov['Normal'][1], det_cov['Osteoporosis'][1], n_mark],
               ['Found by the source detector', f"{det_cov['Normal'][0]} ({det_cov['Normal'][0] / det_cov['Normal'][1]:.0%})",
                f"{det_cov['Osteoporosis'][0]} ({det_cov['Osteoporosis'][0] / det_cov['Osteoporosis'][1]:.0%})",
                f"{det_found} ({det_found / n_mark:.0%})"],
               ['Detector false positives (bone, rejected)', '', '', det_rej],
               ['Prevalence of a marker in the knee crop', f"{prev['Normal']:.1%}", f"{prev['Osteoporosis']:.1%}", f"{MLOG.has.mean():.1%}"]],
              [6.5 * cm, 3 * cm, 3 * cm, W - 12.5 * cm])]
story += [P(f"The source detector found {det_found / n_mark:.0%} of the markers. Its coverage was much lower for Osteoporosis images "
            f"({det_cov['Osteoporosis'][0]}/{det_cov['Osteoporosis'][1]}) than for Normal images ({det_cov['Normal'][0]}/{det_cov['Normal'][1]}), "
            "so the earlier detector-based estimate of class imbalance in marker frequency was distorted. A more sensitive detector produced "
            f"{len(pd.read_csv(K.MARK / 'marker_candidates.csv'))} candidates, mostly bone edges and noise, and was not used to build masks. "
            'Detector coverage is not the same as masking effectiveness. Effectiveness depends on the reviewed box set below.', small)]
story += [P('(b) Manual review and (c) mask quality', h2)]
story += [P(f"Every image was visually reviewed on 2× zoom sheets. {det_found} detector boxes were accepted, {det_rej} rejected as bone, "
            f"{man_add} missed markers were added manually and boxes were tightened. One radiopaque non-marker object (IMG_0133) was left "
            f"unmasked. Masks cover the box plus a 2-px margin and are filled by OpenCV Telea inpainting (radius 5). Masked area per affected "
            f"image: median {MLOG[MLOG.has].masked_fraction.median():.1%} of the crop (max {MLOG[MLOG.has].masked_fraction.max():.1%}). "
            '<b>Known limitations:</b> 3 masks overlap the distal tibial shaft (IMG_0006, IMG_0121, IMG_0155), where the letter is replaced '
            'by a smooth inpainted patch that removes bone texture and may itself be a detectable artefact. The review was a visual '
            'inspection by a non-radiologist, so faint or partly cropped markers may have been missed, and inpainting leaves a smooth '
            'region that a network could learn to recognise.')]
story += [figure(K.MARK / 'masking_closeups.png', 'Figure 8. Masking close-ups (top: original crop; bottom: masked). The first three '
                 'columns show the tibial-shaft overlap cases, where the inpainted patch lies over bone.', max_h=6.2 * cm)]
story += [P('(d) Prediction changes', h2)]
mrows = [['Analysis', 'Images', 'Mean ΔP (signed)', 'Mean |ΔP|', 'Max |ΔP|', 'Class changes', 'Notes']]
for e in ['E1', 'E2']:
    for cls in ['both', 'Normal', 'Osteoporosis']:
        r = cf.loc[(e, cls)]
        mrows.append([f'{e} model, markers masked at inference ({cls})', int(r.n_images_affected), f'{r.mean_delta_p:+.3f}',
                      f3(r.mean_abs_delta_p), f3(r.max_abs_delta_p), int(r.n_prediction_flips),
                      f'pooled AUC {r.pooled_auc_original:.3f} → {r.pooled_auc_masked_inputs:.3f}' if cls == 'both' else ''])
for e in ['E3 vs E1', 'E4 vs E2']:
    r = tr.loc[e]
    mrows.append([f'{e}: trained on masked vs unmasked inputs', int(r.n_images_affected), f'{r.mean_delta_p:+.3f}', f3(r.mean_abs_delta_p),
                  f3(r.max_abs_delta_p), int(r.n_prediction_flips),
                  f'Δ mean fold AUC {r.cv_auc_mean_difference:+.3f}, bal. acc. {r.cv_bal_acc_mean_difference:+.3f}'])
mrows.append([f'{sel} on locked test, markers masked at inference', int(cft.n_images_affected), f'{cft.mean_delta_p:+.3f}',
              f3(cft.mean_abs_delta_p), f3(cft.max_abs_delta_p), int(cft.n_prediction_flips), 'post-selection probe, reported only'])
story += [tbl(mrows, [5.4 * cm, 1.3 * cm, 1.9 * cm, 1.5 * cm, 1.5 * cm, 1.5 * cm, W - 13.1 * cm], fs=7)]
story += [P('Images = images with a reviewed marker (CV: 59 development images, 49 Normal / 10 Osteoporosis; test: 10). "Trained on masked" rows '
            'compare two different models on the same marker images, so they include configuration-level variation, which is large '
            '(Section 5). Source: <i>marker_masking_results.csv</i>.', small)]
story += [P(f"<b>Findings.</b> Masking markers at inference almost always <i>raises</i> P(Osteoporosis) (signed ΔP ≈ |ΔP|). Markers are "
            f"more frequent in Normal images ({prev['Normal']:.0%} vs {prev['Osteoporosis']:.0%}), and the models have learned them as weak "
            f"evidence for Normal. The effect is small for E1 (mean |ΔP| {cf.loc[('E1', 'both'), 'mean_abs_delta_p']:.3f}, no class change) and "
            f"larger for E2 ({cf.loc[('E2', 'both'), 'mean_abs_delta_p']:.3f}, {int(cf.loc[('E2', 'both'), 'n_prediction_flips'])} class changes, "
            f"max {cf.loc[('E2', 'both'), 'max_abs_delta_p']:.2f}). On the locked test set the selected E2 model changed {int(cft.n_prediction_flips)} "
            f"of {int(cft.n_images_affected)} marker-image classifications, max |ΔP| {cft.max_abs_delta_p:.2f}. Training on masked inputs (E3, E4) "
            'did not improve mean CV AUC by more than 0.02 (C3 benefit criterion). E4 qualified as "beneficial" only through the E2 '
            'counterfactual (|ΔP| ≥ 0.05), and was then excluded at C1. A marker shortcut is present in the selected model. Its measured '
            'size is modest, but it is real.', callout)]

# ================================================================== 8 audit
story += [PageBreak(), P('8. Pre-selection audit', h1)]
pre_lines = [l_ for l_ in AUDIT.splitlines() if l_.startswith(('PASS', 'FAIL'))]
n_pass = sum(l_.startswith('PASS') for l_ in pre_lines); n_fail = sum(l_.startswith('FAIL') for l_ in pre_lines)
story += [P(f"<i>audit.py</i> was run before selection (<b>pre</b>) and after selection, before the test set was opened (<b>post</b>): "
            f"{n_pass} checks passed, {n_fail} failed. Full log: <i>audit_report.txt</i>.", okbox if n_fail == 0 else callout)]
story += [tbl([['Audit item (instruction)', 'How it was checked', 'Result'],
               ['All 20 experiment-fold runs complete', 'predictions + history present; 6 probability columns in [0, 1]; history length = fixed-split best epoch', '20/20 PASS'],
               ['Each held-out image appears exactly once per experiment', '234 ids per experiment, no duplicates, no test ids', '4/4 PASS'],
               ['Paired comparisons use the same images and folds', 'identical held-out ids, order and labels across E1-E4 in every fold', '5/5 + labels PASS'],
               ['Metrics correct', 'fold AUC and balanced accuracy recomputed independently with scikit-learn', 'max diff 0'],
               ['Holm family = 4 comparisons per metric', 'family membership checked; step-down p recomputed independently', 'PASS'],
               ['C2 resolution criterion as specified', 'RSI recomputed from raw predictions (mean over classes of mean |ΔP| at 40 %)', 'PASS'],
               ['C3 marker criterion as specified', 'mean |ΔP| on marker images for unmasked models recomputed; E3/E4 probe excluded (inputs already masked)', 'PASS'],
               ['Selected checkpoint', 'best_model.pth byte-identical to checkpoints/E2_best.pth; metadata experiment = E2; epoch 12 = argmin validation loss', 'PASS'],
               ['Test set untouched before selection', 'no test log or test predictions existed when selection ran', 'PASS']],
              [5 * cm, W - 7.2 * cm, 2.2 * cm], fs=7.3)]
story += [Spacer(1, 4), P('<b>Deviations and code corrections recorded.</b> (1) CV fold models were not saved in the first pass, so the full '
            '100-20 % sweep could not be applied retrospectively; the first pass (E1 complete, E2 interrupted) was archived and all 20 folds '
            're-run. This is the origin of the reproducibility comparison. (2) Cross-process floating-point non-determinism was found and is '
            'reported (Section 5) rather than removed by restarting folds. (3) <i>loss.item()</i> replaced <i>float(loss)</i> and dead code '
            'was removed, with no numerical effect. (4) The amended rule does not fix the order of C2 and C3; all three readings '
            '(implemented, C2 before C3, strict C3) select E2. (5) The original pre-registration said all four experiments would be '
            'reported on the test set. That was superseded by the researcher instruction to evaluate only the selected model, and only '
            'E2 was evaluated. (6) After the test evaluation, <i>run_to_run_vs_configuration.csv</i> was added. It is descriptive, '
            'reads only CV predictions and does not affect selection.')]

# ================================================================== 9-10 selection
story += [P('9. Model-selection rules', h1)]
pr = SEL['original_rule']; am = SEL['amended_rule']
story += [tbl([['', 'Original (pre-registered)', 'Amended (applied)'],
               ['Written', pr['written_at'] + ' - ' + pr['status'], am['written_at'] + ' - information available: ' + am['information_available_when_written']],
               ['Rule', pr['rule'], '<br/>'.join(f'<b>{k.split("_")[0]}</b> {v}' for k, v in am['criteria'].items())],
               ['Outcome on development data', SEL['preregistered_rule_outcome_for_reference'] + ' (reference only)', sel + ' (applied)']],
              [2.6 * cm, (W - 2.6 * cm) * 0.38, (W - 2.6 * cm) * 0.62], fs=7)]
story += [P('<b>Disclosure.</b> ' + SEL['disclosure'] + ' The amendment followed the researcher instruction "Do not automatically '
            'select the model with the highest AUC". Under the original rule E4 would have been chosen, because its mean CV AUC is within '
            '0.01 of the best and that rule preferred the most controlled configuration. The amended rule excludes E4 at C1 because its '
            'balanced accuracy is 0.046 below the best. The amendment was written before any E2-E4 CV result existed, but after E1 '
            'results were known. It cannot be called fully pre-specified.', callout)]
story += [P('10. Application of the amended rule (development data only)', h1)]
sr = [['Criterion', 'Values', 'Candidates after step']]
sr.append(['C1 equivalence (AUC within 0.02, bal. acc. within 0.03 of best)',
           'AUC ' + ', '.join(f'{e} {SEL["cv_mean_roc_auc"][e]:.4f}' for e in EXPS) + '; bal. acc. ' +
           ', '.join(f'{e} {SEL["cv_mean_balanced_accuracy"][e]:.4f}' for e in EXPS), ', '.join(SEL['C1_performance_equivalent'])])
sr.append(['C5 balance (sensitivity and specificity ≥ 0.60)', 'sens. ' + ', '.join(f'{e} {SEL["cv_mean_sensitivity"][e]:.3f}' for e in EXPS) +
           '; spec. ' + ', '.join(f'{e} {SEL["cv_mean_specificity"][e]:.3f}' for e in EXPS), ', '.join(SEL['C5_balanced'])])
sr.append(['C3 marker-masking value', 'unmasked-model marker |ΔP|: ' + ', '.join(f'{k} {v:.4f}' for k, v in SEL['marker_probe_mean_abs_delta_p_unmasked_models'].items()) +
           '; benefit: ' + ', '.join(f'{k} {v}' for k, v in SEL['masking_shows_benefit'].items()) + ' (E3 kept: its counterpart E1 is not a candidate)',
           ', '.join(SEL['after_C3_masking_rule'])])
sr.append(['C2 resolution sensitivity (within 0.02 of lowest)', 'RSI ' + ', '.join(f'{e} {rsi[e]:.4f}' for e in SEL['after_C3_masking_rule']),
           ', '.join(SEL['after_C2_resolution_sensitivity'])])
sr.append(['C4 stability, then simplicity', 'AUC SD ' + ', '.join(f'{e} {SEL["cv_sd_roc_auc"][e]:.4f}' for e in SEL['after_C2_resolution_sensitivity']),
           f'<b>{sel}</b>'])
story += [tbl(sr, [5 * cm, W - 8 * cm, 3 * cm], fs=7.2)]
story += [P(f"Selected: <b>{LAB[sel]}</b>, checkpoint {SEL['selected_checkpoint']}. Record: <i>final_model_selection_record.json</i> "
            f"(identical copy <i>model_selection_record.json</i>), written {SEL['written_at']}, before the test set was opened "
            f"({TLOG['evaluated_at']}). Note that the margins separating candidates are small relative to the measured run-to-run noise "
            "(Section 5): the choice of E2 over E3 or E4 is a defensible application of the rule, not a demonstration that E2 is better.")]

# ================================================================== 11 test
story += [PageBreak(), P('11. Final evaluation on the locked test set (single evaluation)', h1)]
tm = [('roc_auc', 'ROC-AUC'), ('pr_auc_osteoporosis', 'PR-AUC (Osteoporosis)'), ('balanced_accuracy', 'Balanced accuracy'), ('accuracy', 'Accuracy'),
      ('recall_sensitivity_osteoporosis', 'Sensitivity / recall (Osteoporosis)'), ('specificity', 'Specificity (= recall Normal)'),
      ('precision_osteoporosis', 'Precision (Osteoporosis)'), ('f1_osteoporosis', 'F1 (Osteoporosis)'), ('precision_normal', 'Precision (Normal)'),
      ('f1_normal', 'F1 (Normal)'), ('macro_f1', 'Macro F1'), ('log_loss', 'Log loss')]
story += [KeepTogether([tbl([['Metric', 'Value', '95 % CI'], *[[lab, f3(T[m]), f"{T[m + '_ci_low']:.3f} – {T[m + '_ci_high']:.3f}"] for m, lab in tm]],
                            [6 * cm, 2.5 * cm, 3.5 * cm], fs=7.8),
                        P(f"{LAB[sel]}, checkpoint {T.checkpoint} (epoch {int(T.best_epoch)}), n = {int(T.n)} (24 Normal, 18 Osteoporosis), "
                          f"threshold 0.5. Confusion matrix: TN {tn}, FP {fp}, FN {fn_}, TP {tp}. CIs: stratified percentile bootstrap, "
                          "2,000 resamples (one image per split group, so image and group resampling coincide). Source: "
                          "<i>final_test_results.csv</i> (copy <i>test_evaluation_results.csv</i>); per-image predictions "
                          "<i>runs/test_predictions.csv</i>.", small)])]
story += [P('<b>Interpretation.</b> The test result is consistent with cross-validation: test AUC '
            f"{T.roc_auc:.3f} vs CV pooled out-of-fold {S.loc[sel, 'roc_auc_pooled_oof']:.3f} and fold mean {S.loc[sel, 'roc_auc_mean']:.3f}. "
            f"It is lower than the fixed-split validation AUC ({FM.loc[sel, 'fixed_validation_roc_auc']:.3f}), which was optimistic because the "
            'same 42 validation images chose the checkpoint. With 18 Osteoporosis and 24 Normal test images, one image moves sensitivity by '
            '0.056 and specificity by 0.042. The sensitivity interval runs from 0.50 to 0.94. These numbers describe agreement with '
            'dataset folder labels on this dataset. They are not diagnostic accuracy, not a DXA-referenced measure, and not evidence of '
            'performance on other sites, devices or populations.', callout)]
story += [P(f"Shortcut probes on the test set (reported, not used for any decision): at 40 % resolution the selected model's sensitivity "
            f"falls to {rv(rtest, sel, 40, 'both', 'sensitivity'):.2f} while AUC stays at {rv(rtest, sel, 40, 'both', 'roc_auc'):.2f}; masking "
            f"the markers in the 10 test images that have one changed {int(cft.n_prediction_flips)} classifications.")]

# ================================================================== 12 limitations
story += [P('12. Limitations', h1)]
lims = ['<b>Small sample.</b> 276 images (234 development, 42 test). The CIs are wide and five-fold comparisons have very low power.',
        '<b>No confirmed patient-level independence.</b> The data carry no patient identifiers. Grouping removes duplicate and near-duplicate '
        'images, but the same patient may appear in different groups, so CV and test estimates may be optimistic.',
        '<b>Folder-derived labels, not DXA-confirmed.</b> "Osteoporosis" means "stored in the Osteoporosis folder of the source dataset". '
        'The labelling criteria, and whether knee radiographs reflect the reference standard (DXA T-score at hip or spine), are unknown.',
        '<b>Known acquisition and presentation shortcuts.</b> Source resolution and laterality-marker frequency differ by class. The models '
        'respond to both (Sections 6-7). Other unmeasured site, device or processing cues may also be present.',
        '<b>Run-to-run non-determinism and a single CV repeat.</b> Per-image probabilities vary by up to 0.13 between identical runs. '
        'Only repeat 0 of the CV design was run, and seed-to-seed variability is unmeasured.',
        '<b>Marker masking is imperfect.</b> The review was by a non-radiologist, 3 masks overlap bone, and inpainted patches may themselves be detectable.',
        '<b>Selection-rule amendment after partial results.</b> This is disclosed in Section 9. The original rule would have chosen E4.',
        '<b>Probabilities are uncalibrated.</b> The resolution sweep shows large probability shifts. No calibration has been done, and the '
        'calibration milestone has not started.',
        '<b>Single architecture and two classes.</b> Osteopenia is excluded, and nothing here applies to three-class or risk-score use.']
story += [P('• ' + l_) for l_ in lims]

# ================================================================== 13 answers
story += [PageBreak(), P('13. Answers to the review questions', h1)]
qa1 = [
    ('Which configuration is most stable?', f"No configuration is clearly the most stable. E4 has the smallest fold SD of ROC-AUC "
     f"({S.loc['E4', 'roc_auc_sd']:.3f}) and specificity; E2 has the smallest SD of balanced accuracy ({S.loc['E2', 'balanced_accuracy_sd']:.3f}) "
     f"and sensitivity ({S.loc['E2', 'recall_sensitivity_osteoporosis_sd']:.3f}); E3 is the least stable on sensitivity "
     f"(SD {S.loc['E3', 'recall_sensitivity_osteoporosis_sd']:.3f}; E1 {S.loc['E1', 'recall_sensitivity_osteoporosis_sd']:.3f}, "
     f"E4 {S.loc['E4', 'recall_sensitivity_osteoporosis_sd']:.3f}). "
     "With five folds these SD differences are themselves very uncertain."),
    ('Does resolution augmentation improve generalisation?', f"Not demonstrably. E2 vs E1: mean fold AUC {cmp_.loc[('E2 vs E1', 'roc_auc'), 'mean_fold_difference']:+.3f}, "
     f"balanced accuracy {cmp_.loc[('E2 vs E1', 'balanced_accuracy'), 'mean_fold_difference']:+.3f} (Holm p = 1.0; pooled ΔAUC CI "
     f"{cmp_.loc[('E2 vs E1', 'roc_auc'), 'bootstrap_ci_low']:+.3f} to {cmp_.loc[('E2 vs E1', 'roc_auc'), 'bootstrap_ci_high']:+.3f}). "
     "It does reduce resolution sensitivity (RSI 0.29 → 0.20). That is robustness to one degradation, not evidence of better generalisation "
     "to new sites, which was not tested."),
    ('Does marker masking help?', 'No measurable performance benefit. E3 vs E1: AUC +0.010, Holm p = 1.0; E4 vs E2: AUC −0.010. Masking removes a '
     'cue that the unmasked models do use, which is a validity argument rather than a performance one. It needs reviewed annotations for every '
     'new image, and inpainting adds its own artefact.'),
    ('Is resolution sensitivity still present?', f"Yes, in every configuration including the selected one. At 40 % resolution E2 lowers "
     f"P(Osteoporosis) for Osteoporosis images by {abs(e2o):.2f} on average (CV) and its threshold-0.5 sensitivity falls from "
     f"{rv(res, 'E2', 100, 'both', 'sensitivity'):.2f} to {rv(res, 'E2', 40, 'both', 'sensitivity'):.2f}, although ranking (AUC) is preserved."),
    ('How consistent are the five folds?', 'They are moderately inconsistent. Across configurations, fold AUC ranges from 0.77 to 0.97 (each configuration spans about 0.16-0.19). '
     'Fold 1 is hardest and fold 4 easiest for all four configurations, so variation between folds (SD 0.06-0.07) is about five times '
     'the differences between configurations. Balanced accuracy and sensitivity vary far more, e.g. E3 sensitivity 0.29-0.91.'),
    ('What is the final test performance?', f"{LAB[sel]}, single evaluation, n = 42: ROC-AUC {ci('roc_auc')}, balanced accuracy "
     f"{ci('balanced_accuracy')}, sensitivity {ci('recall_sensitivity_osteoporosis')}, specificity {ci('specificity')}, PR-AUC "
     f"{ci('pr_auc_osteoporosis')}, F1 {ci('f1_osteoporosis')}."),
    ('What limitations remain?', 'See Section 12. The main ones are the small sample, no confirmed patient independence, folder labels '
     'without DXA confirmation, the resolution and marker shortcuts, run-to-run non-determinism, and the post-hoc rule amendment.')]
story += [P('Baseline-analysis questions', h2)]
story += [tbl([['Question', 'Answer']] + [[P(f'<b>{q_}</b>', cell), a_] for q_, a_ in qa1], [4.6 * cm, W - 4.6 * cm], fs=7.6)]
qa2 = [
    ('Did ResNet-50 successfully learn the two classes?', 'It learned to separate the dataset labels well above chance: CV AUC '
     '0.86-0.88, test AUC 0.84. Part of what it learned is known to be non-anatomical, namely resolution and marker cues, so "learned '
     'the classes" means "learned to reproduce the folder labels on this dataset".'),
    ('Which experiment performed best?', 'None is distinguishable. E2 has the highest mean CV AUC (0.877) and balanced accuracy (0.784), '
     'with E3 equal on balanced accuracy. All differences are within fold variability and close to run-to-run noise. E2 was selected '
     'with the amended multi-criteria rule.'),
    ('Did resolution augmentation change performance?', 'Discrimination did not change measurably. It reduced the probability shift '
     'under down-sampling by about 30 % and gave more balanced threshold metrics in CV.'),
    ('Did marker masking change performance?', f"No measurable change in AUC (E3 vs E1 {cmp_.loc[('E3 vs E1', 'roc_auc'), 'mean_fold_difference']:+.3f}). "
     f"E3 had higher specificity ({S.loc['E3', 'specificity_mean']:.2f} vs {S.loc['E1', 'specificity_mean']:.2f}) and similar but more variable "
     f"sensitivity ({ms('E3', 'recall_sensitivity_osteoporosis')} vs {ms('E1', 'recall_sensitivity_osteoporosis')}). Masking at inference "
     "raises P(Osteoporosis) for the unmasked models."),
    ('Is there evidence of shortcut learning?', 'Yes. There is strong, class-asymmetric resolution sensitivity in all models, and '
     'markers act as Normal cues, more strongly in E2. Neither shortcut has been removed.'),
    ('How stable are the cross-validation results?', 'Fold SD of AUC is 0.06-0.07, the fold effect dominates the configuration effect, '
     'and identical re-runs change single-image probabilities by up to 0.13 (Section 5).'),
    ('How uncertain are the final test metrics?', 'Very uncertain: the 95 % CIs span about 0.25 for AUC (0.70-0.95) and about 0.45 for '
     'sensitivity (0.50-0.94).'),
    ('What limitations remain?', 'See Section 12.'),
    ('Is the model ready for robustness and uncertainty experiments?', 'Yes, technically, as a documented baseline for methodological '
     'experiments (MC Dropout, Deep Ensembles, calibration, Grad-CAM). Run-to-run non-determinism and the shortcut findings should '
     'shape those experiments. Researcher approval is required before starting them, and none has been started.')]
story += [P('Milestone 3 interpretation questions', h2)]
story += [tbl([['Question', 'Answer']] + [[P(f'<b>{q_}</b>', cell), a_] for q_, a_ in qa2], [4.6 * cm, W - 4.6 * cm], fs=7.6)]

# ================================================================== 14 recommendations + files
RECS = [
    'Treat E2 as the baseline for the next milestone, and report it as an exploratory pilot that reproduces folder labels, not as a diagnostic model.',
    'Before trusting comparisons between configurations, measure seed-to-seed variation (for example 3-5 seeds of E2 on the same folds), '
    'and if possible run CV repeats 1-2. Current margins are within the range that noise could explain.',
    'Use Deep Ensembles across seeds, which also turns the measured non-determinism into an uncertainty estimate. Evaluate MC Dropout '
    'and ensemble uncertainty on the resolution-degraded and marker-masked inputs, to see whether uncertainty rises where shortcuts act.',
    'Calibrate on development data only. The test set has now been used once and must not be reused for calibration or for model choice.',
    'Use Grad-CAM to check where attention falls on marker regions and on fine-texture versus coarse anatomy. Interpret the maps cautiously.',
    'Seek external data with DXA-confirmed labels and patient identifiers. No amount of internal analysis can resolve the label and '
    'independence limitations.',
    'Consider marker masking (E4-style) for any deployment-oriented variant only if a reliable automatic marker pipeline becomes available.']
story += [P('14. Recommendations', h1)] + [P(f'{i + 1}. {r_}') for i, r_ in enumerate(RECS)]
files = ['resnet50_baseline_report.pdf (this report; copy resnet50_training_report.pdf)', 'final_baseline_recommendations.txt',
         'final_model_selection_record.json, model_selection_record.json, selection_rule_preregistration.json, selection_rule_amended.json',
         'cross_validation_summary.csv, cross_validation_results.csv, fold_level_results.csv, cv_run_completeness.csv',
         'experiment_statistical_comparisons.csv, experiment_comparison.csv, final_model_comparison.csv',
         'resolution_sensitivity_results.csv, marker_masking_results.csv, reproducibility_analysis.csv, run_to_run_vs_configuration.csv',
         'final_test_results.csv, test_evaluation_results.csv, classification_metrics.csv, test_evaluation_log.json, runs/test_predictions.csv',
         'training_history.csv, model_configurations.json, environment_and_verification.json, audit_report.txt',
         'best_model.pth (= checkpoints/E2_best.pth), checkpoints/E1-E4, E1u_best.pth',
         'figures/: training_curves, cv_comparison (= experiment_comparison), foldwise_performance, roc_curves, precision_recall_curves, '
         'confusion_matrices, resolution_sensitivity (.png)',
         'training_script.py, training_notebook.ipynb; pipeline code in ResNet50_Pipeline/']
story += [P('15. Output files', h1)] + [P('• ' + f_, small) for f_ in files]
story += [Spacer(1, 8), P('<b>Status:</b> the baseline analysis and the single final evaluation are complete. MC Dropout, Deep Ensembles, '
                          'calibration and Grad-CAM have not been started. Work stops here pending researcher review and approval.', infobox)]


def footer(c, d_):
    c.saveState(); c.setFont('Helvetica', 7); c.setFillColor(colors.HexColor('#888888'))
    c.drawString(1.6 * cm, 1 * cm, 'Knee X-ray pilot - ResNet-50 baseline - exploratory, not clinically validated')
    c.drawRightString(A4[0] - 1.6 * cm, 1 * cm, f'Page {d_.page}'); c.restoreState()


out = O / 'resnet50_baseline_report.pdf'
doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm, bottomMargin=1.6 * cm,
                        title='ResNet-50 Baseline Report - exploratory knee X-ray pilot')
doc.build(story, onFirstPage=footer, onLaterPages=footer)
shutil.copyfile(out, O / 'resnet50_training_report.pdf')

# ------------------------------------------------------------------ recommendations text
txt = [
    'FINAL BASELINE RECOMMENDATIONS - ResNet-50, exploratory Normal vs Osteoporosis knee-radiograph pilot',
    '=' * 100,
    'Exploratory classification of dataset-labelled Normal and Osteoporosis knee radiographs.',
    'Exploratory binary Normal-versus-Osteoporosis pilot, not a clinically validated diagnostic system.', '',
    f"Selected configuration: {LAB[sel]} ({SEL['selected_checkpoint']})",
    f"Selection rule: amended multi-criteria rule (selection_rule_amended.json, written {am['written_at']}); applied to development CV data only "
    f"at {SEL['written_at']}.",
    f"Disclosure: {SEL['disclosure']}",
    f"The original pre-registered rule (written {pr['written_at']}) would have selected {SEL['preregistered_rule_outcome_for_reference']}.", '',
    'Cross-validation (5 folds, repeat 0, 234 development images), mean +/- SD:']
for e in EXPS:
    txt.append(f"  {e}: ROC-AUC {ms(e, 'roc_auc')}, balanced accuracy {ms(e, 'balanced_accuracy')}, sensitivity "
               f"{ms(e, 'recall_sensitivity_osteoporosis')}, specificity {ms(e, 'specificity')}, RSI@40% {rsi[e]:.3f}")
txt += ['  No paired comparison distinguishable (Holm-adjusted p = 1.0 for all; exploratory, low power).', '',
        f"Single locked-test evaluation ({TLOG['evaluated_at']}, SHA-256 lock verified, threshold 0.5, n = 42):"]
txt += [f"  {lab}: {T[m]:.3f} (95% CI {T[m + '_ci_low']:.3f}-{T[m + '_ci_high']:.3f})" for m, lab in tm[:8]]
txt += [f"  Confusion matrix: TN {tn}, FP {fp}, FN {fn_}, TP {tp}", '',
        'Key cautions:',
        f"  - Run-to-run (identical configuration, separate process): max per-image |dP| up to {rep_p.max_abs_prob_difference.max():.2f}, "
        f"{int(rep_p.classification_changes.sum())} classification changes / 234. Not negligible; seed variation unmeasured.",
        f"  - Resolution: at 40 % the selected model's CV sensitivity falls {rv(res, sel, 100, 'both', 'sensitivity'):.2f} -> "
        f"{rv(res, sel, 40, 'both', 'sensitivity'):.2f}; robustness to resolution is not evidence that clinical information is preserved.",
        f"  - Markers: masking raises P(Osteoporosis); selected model mean |dP| {cf.loc[(sel, 'both'), 'mean_abs_delta_p']:.3f} on 59 CV marker images, "
        f"{int(cft.n_prediction_flips)}/{int(cft.n_images_affected)} test marker-image classification changes.",
        '  - Small sample; no confirmed patient-level independence; folder-derived labels, not DXA-confirmed; known acquisition/presentation shortcuts.', '',
        'Recommendations:'] + [f'  {i + 1}. {r_}' for i, r_ in enumerate(RECS)] + [
        '', 'Next milestone (MC Dropout, Deep Ensembles, calibration, Grad-CAM) NOT started - awaiting researcher review and approval.']
(O / 'final_baseline_recommendations.txt').write_text('\n'.join(txt), encoding='utf-8')
print('ok', out)
