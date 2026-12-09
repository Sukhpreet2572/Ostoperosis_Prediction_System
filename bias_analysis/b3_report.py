"""B3: build Dataset_Bias_Analysis/dataset_bias_analysis.pdf and dataset_training_recommendations.txt
from the outputs of b2_analysis.py. Reads CSVs only; touches no image."""
from pathlib import Path
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RImage, Table, TableStyle, PageBreak, KeepTogether
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'Dataset_Bias_Analysis'
FIG = OUT / 'figures'
S = json.loads((OUT / '_work' / 'b2_summary.json').read_text())
M = pd.read_csv(OUT / 'image_presentation_manifest.csv')
R = M[M.is_group_representative].copy()
BIAS = pd.read_csv(OUT / 'image_dimension_bias_report.csv')
SUB = pd.read_csv(OUT / 'subset_feasibility.csv')
PROBE = pd.read_csv(OUT / 'shortcut_probe_results.csv')
MR = pd.read_csv(OUT / 'manual_review_images.csv')
CLASSES = ['Normal', 'Osteopenia', 'Osteoporosis']
EXCL_DIMS = ['4860x3988', '4360x5320', '5320x4360']

ss = getSampleStyleSheet()
body = ParagraphStyle('b', parent=ss['BodyText'], fontSize=9.2, leading=12.4, spaceAfter=4)
small = ParagraphStyle('s', parent=body, fontSize=7.6, leading=9.6, textColor=colors.HexColor('#444444'))
cell = ParagraphStyle('c', parent=body, fontSize=7.2, leading=8.8, spaceAfter=0)
h1 = ParagraphStyle('h1', parent=ss['Heading1'], fontSize=14, spaceBefore=8, spaceAfter=6, textColor=colors.HexColor('#193a56'))
h2 = ParagraphStyle('h2', parent=ss['Heading2'], fontSize=11, spaceBefore=6, spaceAfter=4, textColor=colors.HexColor('#193a56'))
title = ParagraphStyle('t', parent=ss['Title'], fontSize=18, leading=22, textColor=colors.HexColor('#193a56'))
callout = ParagraphStyle('k', parent=body, backColor=colors.HexColor('#fff4e5'), borderColor=colors.HexColor('#f2a600'),
                         borderWidth=.6, borderPadding=6, spaceBefore=6, spaceAfter=10)
W = A4[0] - 3.2 * cm


def P(t, st=body): return Paragraph(t, st)


def tbl(rows, widths, header=True, fs=7.6, zebra=True):
    data = [[c if isinstance(c, Paragraph) else Paragraph(str(c), ParagraphStyle('x', parent=cell, fontSize=fs, leading=fs + 1.6)) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [('GRID', (0, 0), (-1, -1), .3, colors.HexColor('#c8c8c8')), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
          ('LEFTPADDING', (0, 0), (-1, -1), 3), ('RIGHTPADDING', (0, 0), (-1, -1), 3), ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2)]
    if header: st += [('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e3ebf2'))]
    if zebra: st += [('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f6f8fa')])]
    t.setStyle(TableStyle(st)); return t


def img(path, width, max_h=None):
    with Image.open(path) as im: w, h = im.size
    hh = width * h / w
    if max_h and hh > max_h: width, hh = width * max_h / hh, max_h
    return RImage(str(path), width=width, height=hh)


def pct(a, b): return f'{100 * a / b:.0f}%' if b else '-'


# ---------------------------------------------------------------- derived numbers
vc = R.groupby(['view_final', 'label']).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
ncls = R.label.value_counts().reindex(CLASSES)
n_other = int((R.view_final.isin(['other', 'other_unclear', 'unclear'])).sum())
conf = R.view_confidence.value_counts()
ups = R[R.upsampled_2x_suspected].label.value_counts().reindex(CLASSES, fill_value=0)
ups_files = M[M.upsampled_2x_suspected].label.value_counts().reindex(CLASSES, fill_value=0)
excl_n = int(R.dims.isin(EXCL_DIMS).sum())
ups_in_excl = int((R.upsampled_2x_suspected & R.dims.isin(EXCL_DIMS)).sum())
ups_other = int(ups.sum()) - ups_in_excl
excl_unflagged = int((R.dims.isin(EXCL_DIMS) & ~R.upsampled_2x_suspected).sum())
min_res = M.groupby('label').upsample_residual.min()
max_flag = M.loc[M.upsampled_2x_suspected, 'upsample_residual'].max()
mp_max_no = max(R[R.label == c].total_pixels.max() for c in ['Normal', 'Osteoporosis']) / 1e6
n_above = int((R.total_pixels / 1e6 > mp_max_no + 1e-9).sum())
sk_op = R[(R.label == 'Osteopenia') & (R.view_final == 'single_knee')]
sk_op_top = sk_op.dims.value_counts()
view_flag_files = int(M.manual_review_reason.fillna('').str.contains('view').sum())
fmt = R.groupby(['label', 'image_format']).size().unstack(fill_value=0)
exif = R.groupby('label').has_exif.mean()
sub = SUB.set_index('subset')


def subrow(name):
    r = sub.loc[name]; return [int(r[f'{c}_distinct']) for c in CLASSES]


def probe(ds, fam):
    r = PROBE[(PROBE.dataset == ds) & (PROBE.feature_family == fam)]
    return r.iloc[0] if len(r) else None


p_all = probe('All 505 distinct radiographs', 'All pixel-visible presentation features (no intensity)')
p_dim = probe('All 505 distinct radiographs', 'Image dimensions & resolution')
p_sk = probe('Single-knee distinct', 'All pixel-visible presentation features (no intensity)')
p_nvo = probe('Single-knee, Normal vs Osteoporosis', 'All pixel-visible presentation features (no intensity)')
p_nvo_dim = probe('Single-knee, Normal vs Osteoporosis', 'Image dimensions & resolution')
p_bfm = probe('Bilateral format-matched distinct', 'All pixel-visible presentation features (no intensity)')
nvo = subrow('Single-knee, Normal vs Osteoporosis')
sk = subrow('Single-knee only'); bl = subrow('Bilateral only'); bfm = subrow('Bilateral, format-matched')

# ---------------------------------------------------------------- PDF
story = []
story += [P('Dataset Bias Analysis and Training-Feasibility Assessment', title),
          P('Knee X-ray osteoporosis risk classification &mdash; pre-training audit, stage 2', h2),
          P(f"Input: <i>Cleaned_Dataset/</i> and its manifests ({S['n_files']} retained files, {S['n_distinct']} distinct radiographs "
            "after grouping by <i>split_group_id</i>). Output: <i>Dataset_Bias_Analysis/</i>. Report date: 8 December 2026. "
            "No image was modified, no label was changed, and no classification model has been trained. "
            "The only models fitted here are small random-forest <i>probes</i> on non-anatomical image properties, "
            "used to measure how much class information those properties leak.", body)]

story += [P('Summary', h1)]
story += [P(f"<b>The dataset is not ready for three-class model development whose results could be read clinically.</b> "
            f"The class labels are strongly confounded with how the images were produced, not only with what they show:", body)]
bul = [
    f"<b>View.</b> {vc.loc['bilateral','Osteopenia']} of {ncls['Osteopenia']} Osteopenia radiographs ({pct(vc.loc['bilateral','Osteopenia'], ncls['Osteopenia'])}) "
    f"show both knees, against {pct(vc.loc['bilateral','Normal'], ncls['Normal'])} of Normal and {pct(vc.loc['bilateral','Osteoporosis'], ncls['Osteoporosis'])} of Osteoporosis.",
    f"<b>Resolution and processing.</b> {excl_n} Osteopenia radiographs use three pixel formats ({', '.join(EXCL_DIMS)}) found in no other class. "
    f"{ups['Osteopenia']} Osteopenia radiographs ({ups_in_excl} of them in those formats) carry a 2&times; upsampling fingerprint; "
    f"no Normal or Osteoporosis radiograph does.",
    f"<b>File metadata.</b> Osteopenia has no PNG files and no EXIF data ({int(fmt.get('PNG', pd.Series(0, index=CLASSES)).get('Normal', 0))} Normal and "
    f"{int(fmt.get('PNG', pd.Series(0, index=CLASSES)).get('Osteoporosis', 0))} Osteoporosis radiographs are PNG).",
    f"<b>Leakage is large.</b> From presentation features alone (dimensions, borders, background, processing artefacts; no anatomy, no intensity) "
    f"a random forest predicts the three classes with balanced accuracy <b>{p_all.balanced_accuracy_mean:.2f}</b> (macro AUC {p_all.macro_auc_mean:.2f}; "
    f"chance &asymp; 0.33, permuted-label baseline {p_all.permuted_label_balanced_accuracy:.2f}). Image size alone reaches {p_dim.balanced_accuracy_mean:.2f}.",
    f"<b>No subset removes the problem with useful numbers.</b> Single-knee only gives {sk[0]}/{sk[1]}/{sk[2]} distinct radiographs "
    f"(Normal/Osteopenia/Osteoporosis) but all {sk[1]} single-knee Osteopenia images are large Osteopenia-only formats that carry the upsampling fingerprint. "
    f"The bilateral images matched on format ({bfm[0]}/{bfm[1]}/{bfm[2]}) show no measurable leakage (balanced accuracy {p_bfm.balanced_accuracy_mean:.2f}), "
    f"but have only {bfm[0]} Normal radiographs.",
]
story += [P('&bull; ' + b, body) for b in bul]
story += [P(f"A three-class ResNet-50 can be trained technically, and it would almost certainly report high accuracy. "
            f"That accuracy could not be attributed to bone appearance. The most defensible first experiment is a two-class "
            f"<b>single-knee Normal vs Osteoporosis</b> model ({nvo[0]} vs {nvo[2]} distinct radiographs) with the preprocessing in Section 6, "
            f"framed as a methodological pilot. Even there, presentation features still separate the classes "
            f"(balanced accuracy {p_nvo.balanced_accuracy_mean:.2f} vs {p_nvo.permuted_label_balanced_accuracy:.2f} permuted), so shortcut controls are mandatory.", callout)]

story += [P('How to read this report', h2),
          P("Statements are of four kinds, and the text says which: <b>observed results</b> (counts and measurements taken from the files), "
            "<b>statistical findings</b> (tests and cross-validated probes, with their uncertainty), <b>methodological interpretations</b> "
            "(what the findings imply for model training; these are judgements, not measurements) and <b>research recommendations</b> "
            "(Sections 6&ndash;8). No statement here is a clinical finding, and nothing here has been validated clinically.", body)]

# ---- methods
meth = [
    ('Unit of analysis', f"Unless stated otherwise, one row per distinct radiograph: the representative of each <i>split_group_id</i> "
     f"({S['n_distinct']} rows: Normal {ncls['Normal']}, Osteopenia {ncls['Osteopenia']}, Osteoporosis {ncls['Osteoporosis']}). Using the "
     f"{S['n_files']} files would count resized copies of the same radiograph more than once. Distinct radiographs are not necessarily distinct patients."),
    ('Features', "Measured on each file without changing it: pixel dimensions, aspect ratio, orientation, single or bilateral view, "
     "uniform border bands, corner and background statistics, small bright objects, sharpness (Laplacian variance), a 2&times; upsampling residual, "
     "colour-channel difference, file format, colour mode, JPEG quality, DPI tag and EXIF presence, plus global brightness and contrast. "
     "None of them measures bone."),
    ('Univariate tests', "Kruskal&ndash;Wallis (effect size &epsilon;&sup2;) for continuous variables and Pearson chi-square (Cram&eacute;r's V) "
     "for categorical ones, together with mutual information with the class. P-values are not adjusted for the 33 variables tested per view. "
     "Every association in the Section 3 table has p &lt; 10<super>-15</super>, far below a Bonferroni threshold of 0.05/33 &asymp; 0.0015."),
    ('Shortcut probes', "Random forests (300 trees, min_samples_leaf = 2, balanced class weights) trained on one feature family at a time. "
     "Evaluation uses 5-fold stratified cross-validation repeated 5 times (25 folds), with balanced accuracy and macro one-vs-rest AUC. "
     "Because each distinct radiograph appears once, no radiograph is in both a training and a test fold. "
     "<b>Baseline:</b> in every fold the same forest is refitted on permuted training labels and scored on the true test labels."),
    ('What the probes are not', "They are not ResNet-50 or any image model, and they see no pixels of the knee. They estimate how much class "
     "information is <i>available</i> outside the anatomy. They do not show that a CNN would use it."),
    ('Corrected threshold', "The binary upsampling flag uses residual &lt; 0.70 (see Section 3). The probes use the continuous residual, "
     "so their results do not depend on this threshold. The flag affects the counts, the chi-square row and Figure 2c."),
]
story += [KeepTogether([P('Methods in brief', h1), tbl([['Item', 'Description']] + [[P(f'<b>{a}</b>', cell), b] for a, b in meth], [3.4 * cm, W - 3.4 * cm], fs=7.8)])]

# ---- 1 view
story += [P('1. Single-knee vs bilateral classification', h1)]
story += [P("<b>Method (observed).</b> Each distinct radiograph (the group representative of each <i>split_group_id</i>) was first classified by a "
            "column-intensity-profile heuristic that counts bright bone segments across the image width. All 505 representatives were then "
            "inspected visually in a blind review: thumbnails were shown under neutral IDs (V001&ndash;V505) without class labels, so view "
            "could not be judged with knowledge of diagnosis. The reviewer recorded only the projection (one knee, two knees, or other), "
            "never any judgement about bone density. Non-representative files inherit the view of their group, which is safe because the "
            "group members are the same radiograph.", body)]
rows = [['View', 'Normal', 'Osteopenia', 'Osteoporosis', 'Total']]
for v in vc.index:
    rows.append([v.replace('_', '-')] + [f"{vc.loc[v, c]} ({pct(vc.loc[v, c], ncls[c])})" for c in CLASSES] + [int(vc.loc[v].sum())])
rows.append(['other / unclear', 0, 0, 0, n_other])
rows.append(['Total'] + [int(ncls[c]) for c in CLASSES] + [int(ncls.sum())])
story += [tbl(rows, [3.4 * cm, 3.3 * cm, 3.3 * cm, 3.3 * cm, 2 * cm]), Spacer(1, 4)]
story += [P(f"<b>Observed.</b> Confidence: {int(conf.get('high', 0))} high, {int(conf.get('medium', 0))} medium, {int(conf.get('low', 0))} low. "
            f"The visual review changed the heuristic's call for {S['view_overrides']} radiograph (V309: two knees close together, "
            f"read as one). Seven further images were confirmed but rated medium confidence because the second knee is partly "
            f"cropped or the gap between knees is narrow; all eight ({view_flag_files} files including copies) are listed in <i>manual_review_images.csv</i>. "
            f"No lateral, oblique, skyline or non-knee projection was found, so the <i>other/unclear</i> category is empty. "
            f"This is a statement about projection only; laterality (left vs right) was not recorded.", body)]
story += [img(FIG / 'view_by_class.png', W * .72)]

# ---- 2 dimensions
story += [PageBreak(), P('2. Dimensions, resolution, format and orientation', h1)]
rows = [['Class', 'n', 'Width median (IQR)', 'Height median (IQR)', 'Megapixels median (range)', 'PNG', 'EXIF', 'Portrait / landscape / square']]
for c in CLASSES:
    d = R[R.label == c]
    o = d.orientation.value_counts()
    rows.append([c, len(d), f"{d.width.median():.0f} ({d.width.quantile(.25):.0f}&ndash;{d.width.quantile(.75):.0f})",
                 f"{d.height.median():.0f} ({d.height.quantile(.25):.0f}&ndash;{d.height.quantile(.75):.0f})",
                 f"{d.total_pixels.median() / 1e6:.2f} ({d.total_pixels.min() / 1e6:.2f}&ndash;{d.total_pixels.max() / 1e6:.1f})",
                 pct((d.image_format == 'PNG').sum(), len(d)), pct(d.has_exif.sum(), len(d)),
                 f"{o.get('portrait', 0)} / {o.get('landscape', 0)} / {o.get('square', 0)}"])
story += [tbl(rows, [2.2 * cm, .9 * cm, 2.6 * cm, 2.6 * cm, 2.9 * cm, 1.1 * cm, 1.1 * cm, 3.4 * cm]), Spacer(1, 4)]
top = R.groupby(['dims', 'label']).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
top = top.assign(t=top.sum(1)).sort_values('t', ascending=False).head(10)
rows = [['Pixel format (W&times;H)', 'Normal', 'Osteopenia', 'Osteoporosis', 'Classes present']]
for d, r in top.iterrows():
    rows.append([d] + [int(r[c]) for c in CLASSES] + [int((r[CLASSES] > 0).sum())])
story += [P('The ten most common pixel formats (distinct radiographs):', body), tbl(rows, [4 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm]), Spacer(1, 4)]
story += [P(f"<b>Observed.</b> Normal and Osteoporosis are mostly tall single-knee crops around 0.5&ndash;3 MP; many are about 1024 pixels high. "
            f"Osteopenia is dominated by large bilateral and single-knee films of up to {R[R.label == 'Osteopenia'].total_pixels.max() / 1e6:.1f} MP. "
            f"No Normal or Osteoporosis radiograph exceeds {mp_max_no:.1f} MP; all {n_above} distinct radiographs above that size are Osteopenia. The class-wise distributions are shown below and in Figure 2b; "
            f"full statistics are in <i>image_dimension_bias_report.csv</i>.", body)]
story += [img(FIG / 'dimensions_scatter.png', W * .78, max_h=9.5 * cm), P('Figure 2a. Width against height of each distinct radiograph (log axes).', small)]
story += [PageBreak(), img(FIG / 'continuous_by_class.png', W, max_h=12.5 * cm), P('Figure 2b. Continuous presentation variables by class (distinct radiographs). Norm. = Normal, Openia = Osteopenia, Orosis = Osteoporosis.', small),
          img(FIG / 'categorical_by_class.png', W, max_h=11 * cm), P('Figure 2c. Categorical presentation variables by class (% of distinct radiographs). The 2&times; upsampled panel uses the corrected 0.70 threshold.', small)]

# ---- 3 shortcut
story += [PageBreak(), P('3. Shortcut-learning risk', h1)]
story += [P("<b>Univariate associations (statistical).</b> Each presentation variable was tested against class on the 505 distinct radiographs "
            "(Kruskal&ndash;Wallis with &epsilon;&sup2; for continuous variables, chi-square with Cram&eacute;r's V for categorical ones) and repeated on "
            "all 799 files and on the single-knee subset. Because almost every variable is significant at n = 505, the effect size is the "
            "quantity to read: &epsilon;&sup2; or V above about 0.25 is a large association. The table lists the 14 largest effects on the 505 "
            "distinct radiographs.", body)]
b = BIAS[BIAS.dataset_view == 'distinct_radiographs_505'].dropna(subset=['effect_size']).sort_values('effect_size', ascending=False).head(14)
rows = [['Family', 'Variable', 'Test', 'Effect size', 'p', 'MI (bits)']]
for _, r in b.iterrows():
    rows.append([r.family, r.variable, r.test, f"{r.effect_size:.2f} ({'&epsilon;&sup2;' if r.effect_measure.startswith('eps') else 'V'})",
                 f"{r.p_value:.0e}", f"{r.mutual_information_bits:.2f}" if pd.notna(r.mutual_information_bits) else ''])
story += [tbl(rows, [4.6 * cm, 3.8 * cm, 2.4 * cm, 2.3 * cm, 1.6 * cm, 1.6 * cm]), Spacer(1, 6)]
story += [P("<b>Upsampling fingerprint (observed).</b> For each image we downsample by 2 (area), upsample back (bicubic) and measure the "
            "mean absolute residual divided by the image's standard deviation (&times;100). An image that was already enlarged 2&times; loses "
            "almost nothing in this round trip, so it scores low. "
            f"The lowest score of any Normal file is {min_res['Normal']:.2f}, and of any Osteoporosis file {min_res['Osteoporosis']:.2f}. "
            f"Using a threshold of <b>0.70</b>, {ups_files['Osteopenia']} Osteopenia files ({ups['Osteopenia']} distinct radiographs) are flagged, "
            f"and no Normal or Osteoporosis file. The highest flagged score is {max_flag:.2f}. Of the flagged radiographs, {ups_in_excl} are in the three "
            f"Osteopenia-only formats; the other {ups_other} are in other large Osteopenia formats of about 4700&ndash;4900 pixels. "
            f"{excl_unflagged} radiographs in the Osteopenia-only formats score above the threshold. "
            "The threshold was set after inspecting these distributions, to sit just below the minimum of the other two classes. "
            "It therefore describes this dataset and is not a validated detector. "
            "<b>Interpretation:</b> these images were probably enlarged before distribution. A CNN may pick up the smooth, interpolated texture "
            "even after resizing, so it is a plausible shortcut.", body)]
story += [P("<b>Multivariate probes (statistical).</b> To measure the combined leakage we trained random forests (300 trees, class-balanced, 5&times;5 "
            "repeated stratified cross-validation, one row per distinct radiograph) on each feature family. None of these features "
            "describe bone. A label-permuted run gives the chance baseline. If a family predicts class well, a CNN could exploit the "
            "same information.", body)]
story += [img(FIG / 'shortcut_probe.png', W * .92, max_h=10 * cm)]
rows = [['Dataset', 'Feature family', 'Bal. acc.', 'Macro AUC', 'Permuted']]
for _, r in PROBE.iterrows():
    rows.append([r.dataset, r.feature_family, f"{r.balanced_accuracy_mean:.2f}", f"{r.macro_auc_mean:.2f}", f"{r.permuted_label_balanced_accuracy:.2f}"])
story += [PageBreak(), P('Probe results (mean over 25 folds)', h2), tbl(rows, [4.6 * cm, 6.6 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm], fs=7)]
story += [Spacer(1, 6), P(f"<b>Interpretation.</b> Across the full dataset and the single-knee subset, presentation alone gives "
                          f"balanced accuracy of {p_all.balanced_accuracy_mean:.2f}&ndash;{p_sk.balanced_accuracy_mean:.2f}. "
                          f"The two-class single-knee Normal vs Osteoporosis subset still leaks ({p_nvo.balanced_accuracy_mean:.2f} vs "
                          f"{p_nvo.permuted_label_balanced_accuracy:.2f} permuted). This comes mainly from image size ({p_nvo_dim.balanced_accuracy_mean:.2f}), "
                          f"because many Osteoporosis crops are about 1024 pixels high while Normal crops are about 2656 pixels high. "
                          f"Resizing every image to a fixed input reduces, but does not remove, this cue, because native resolution changes "
                          f"sharpness and noise texture. Only the format-matched bilateral subset shows no detectable leakage "
                          f"({p_bfm.balanced_accuracy_mean:.2f}, at chance). Global brightness and contrast were kept in a separate family "
                          f"because they may partly reflect real bone density, so they cannot be read as pure shortcuts.", body)]

# ---- 4 subsets
story += [PageBreak(), P('4. Subset feasibility', h1)]
rows = [['Subset', 'Rule', 'Normal', 'Osteopenia', 'Osteoporosis', 'Total', 'Max/min ratio']]
for _, r in SUB.iterrows():
    rows.append([r.subset, r.rule, int(r.Normal_distinct), int(r.Osteopenia_distinct), int(r.Osteoporosis_distinct),
                 int(r.total_distinct), f"{r.imbalance_ratio_max_min:.2f}" if pd.notna(r.imbalance_ratio_max_min) else '-'])
story += [tbl(rows, [3.3 * cm, 5.4 * cm, 1.3 * cm, 1.7 * cm, 1.9 * cm, 1.1 * cm, 1.6 * cm], fs=7), Spacer(1, 4),
          P('Counts are distinct radiographs (one per <i>split_group_id</i>). No image is duplicated or oversampled to balance classes. '
            'Every file excluded from a subset has its reason in <i>single_knee_subset.csv</i>, <i>bilateral_knee_subset.csv</i> and '
            'the <i>*_exclusion_reason</i> columns of <i>image_presentation_manifest.csv</i>.', small)]
story += [img(FIG / 'subset_counts.png', W * .85, max_h=8.5 * cm)]
story += [P(f"<b>Interpretation.</b> <b>Single-knee only</b> ({sk[0]}/{sk[1]}/{sk[2]}). This subset keeps all three classes, but all {sk[1]} single-knee "
            f"Osteopenia radiographs are large Osteopenia-only formats ({sk_op_top.iloc[0]} at {sk_op_top.index[0]}), and every one carries the upsampling "
            f"fingerprint. The Osteopenia class can therefore be identified from format alone. "
            f"<b>Bilateral only</b> ({bl[0]}/{bl[1]}/{bl[2]}) is dominated by Osteopenia, and its {bl[0]} Normal radiographs are too few to learn or test from. "
            f"<b>Bilateral, format-matched</b> ({bfm[0]}/{bfm[1]}/{bfm[2]}) is the only cleanly matched set, but it is too small for anything beyond a sanity check. "
            f"<b>Single-knee Normal vs Osteoporosis</b> ({nvo[0]} vs {nvo[2]}) is the largest comparable two-class set. "
            f"<b>Splitting bilateral images</b> into two single-knee halves would raise the per-knee count, as the hypothetical row shows, "
            f"but both halves come from the same patient and acquisition. They must share a split group, and they add no new patients.", body)]

# ---- 5 manual review
reasons = MR.manual_review_reason.str.split('; ').explode().str.split(' \\(').str[0].value_counts()
story += [PageBreak(), P('5. Images flagged for manual review', h1)]
story += [P(f"<b>Observed.</b> {S['n_manual_review_files']} files ({S['n_manual_review_distinct']} distinct radiographs) are listed in "
            "<i>manual_review_images.csv</i>. A flag is a prompt for a human to look, not an exclusion. Nothing has been removed.", body)]
rows = [['Reason', 'Files']] + [[k, int(v)] for k, v in reasons.items()]
story += [tbl(rows, [11 * cm, 2 * cm])]
story += [Spacer(1, 6), img(OUT / 'manual_review_contact_sheet.png', W, max_h=15 * cm),
          P('Contact sheet of the flagged distinct radiographs (neutral IDs, labels not shown).', small)]

# ---- 6 preprocessing
story += [PageBreak(), P('6. Recommended preprocessing', h1)]
pre = [
    ('Undo the 2&times; upsampling first', f"Downsample by 2 (area interpolation) the {ups['Osteopenia']} radiographs that carry the upsampling fingerprint, "
     f"before any other step, so that native detail is comparable across classes. Inspect the {excl_unflagged} unflagged radiographs in Osteopenia-only formats "
     "before deciding how to treat them. Re-run the fingerprint afterwards and confirm that the class difference has gone. "
     "Without this step the next one cannot work: a fixed resize would keep interpolated texture only in Osteopenia."),
    ('Knee region of interest', "Crop to the knee joint, from the distal femoral metaphysis to the proximal tibial metaphysis, with a generous margin. "
     "A fixed anatomical crop removes most of the size, aspect-ratio and border differences between sources. Keep the full joint, "
     "trabecular regions and cortices, because these carry the bone-density signal. Do not crop tightly to the joint space. Build the ROI "
     "with a detector or a manually checked bounding box, and save it in a manifest rather than overwriting the images."),
    ('Bilateral images', "Split each bilateral film at the inter-knee gap into two single-knee images. Both halves keep the parent's <i>split_group_id</i>. "
     "Record the laterality as unknown unless markers are legible, and do not mirror one side to match the other without recording it."),
    ('Aspect ratio', "Preserve the aspect ratio. Letterbox-pad to a square with a constant value, then resize to the network input "
     "(e.g. 224 or 384 pixels). Never stretch: stretching would distort trabecular texture differently for tall and wide sources."),
    ('Grayscale', "Convert to a single luminance channel and replicate it to three channels only at the network input if ImageNet weights are used. "
     "This removes the RGB-vs-L file-mode difference."),
    ('Border and annotation stripping', "Trim uniform black or white borders before cropping, and mask burned-in text, markers and calibration objects "
     "if they fall inside the ROI. Border colour is associated with class."),
    ('Intensity normalisation', "Use per-image robust normalisation (clip to the 1st&ndash;99th percentile, then scale to [0, 1]). Optionally apply mild CLAHE, "
     "but apply it identically to all classes. Do not histogram-match to a class template. Because absolute brightness may carry "
     "genuine density information, run an ablation with and without normalisation."),
    ('Uniform re-encoding', "Write all derived images as lossless PNG with no metadata, so that format, JPEG quality, DPI and EXIF cannot reach the model "
     "through any loader."),
    ('Quality checks', "Before training, review the flagged images (Section 5) and decide on blur, low contrast, saturation and heavy padding "
     "with the clinical lead. Log every exclusion with its reason."),
    ('Augmentation', "Use small rotations, translations, small scale jitter and mild brightness and contrast changes. Add resolution augmentation "
     "(random down-then-up sampling) so that native resolution stops being informative. Do not use vertical flips. Use horizontal flips only "
     "if laterality is not a modelled factor."),
]
story += [tbl([['Step', 'Recommendation']] + [[P(f'<b>{a}</b>', cell), b] for a, b in pre], [3.6 * cm, W - 3.6 * cm], fs=7.6)]
story += [Spacer(1, 4), P("All of these are proposed for a derived copy of the data. <i>Cleaned_Dataset</i> and the original archive stay unchanged.", small)]

# ---- 7 feasibility
story += [PageBreak(), P('7. Training feasibility: technically possible vs clinically credible', h1)]
feas = [
    ['Three-class ResNet-50 on all 505', 'Yes. The pipeline is straightforward, but the data are small (144 is the smallest class).',
     'No. The classes are separable from presentation alone, so performance could not be attributed to bone.'],
    ['Single-knee Normal vs Osteoporosis ResNet-50', f'Yes ({nvo[0]} vs {nvo[2]}, grouped 5-fold CV).',
     'Only as a pilot, with ROI crop, resolution harmonisation and shortcut controls. Presentation still leaks before preprocessing.'],
    ['Three-class model on single-knee images', f'Yes ({sk[0]}/{sk[1]}/{sk[2]}).',
     'No, while all single-knee Osteopenia images come from Osteopenia-only upsampled formats.'],
    ['Robustness experiments', 'Yes: preprocessing ablations, resolution and format perturbation, ROI-only vs full image, occlusion of borders.',
     'Useful for showing the confound, which is a credible finding in itself. They cannot certify clinical robustness.'],
    ['Shortcut tests', 'Yes: train on presentation-only inputs (blurred, masked bone) and on format-matched subsets; inspect saliency.',
     'Yes, as evidence about the dataset. Strongly recommended before any headline accuracy.'],
    ['Uncertainty estimation (MC dropout, deep ensembles)', 'Yes. Ensembles of 5 are affordable at this size.',
     'Calibrated only to this data source. Uncertainty does not detect confident shortcut predictions.'],
    ['Calibration (temperature scaling, reliability diagrams, ECE)', 'Yes, on held-out grouped folds.',
     'Low precision: about 24&ndash;38 radiographs per class in each 5-fold test fold. Report confidence intervals.'],
    ['External validation', 'Not with the current data: there is no second source, no site metadata and no patient IDs.',
     'Essential for any clinical claim. It needs an independent dataset with DXA-confirmed T-scores.'],
]
story += [tbl([['Experiment', 'Technically possible?', 'Clinically credible conclusion?']] + feas, [4.3 * cm, 6 * cm, W - 10.3 * cm], fs=7.4)]
story += [Spacer(1, 6), P("<b>Evidence limits that no experiment here can fix.</b> The labels come from folder names. There is no evidence that they "
                          "are DXA-confirmed, and the data contain no T-scores, patient identifiers, ages, sexes, sites or acquisition dates. "
                          "The split groups prevent the same radiograph from leaking across folds, but they cannot prove patient independence: two "
                          "different radiographs of one patient may still fall into different folds. Any result is therefore a statement about "
                          "this image collection, not about osteoporosis detection.", body)]

# ---- 8 final
story += [P('8. Final recommendation', h1)]
story += [P("<b>Verdict: not ready for clinically interpretable three-class model development. It is conditionally ready for a "
            "restricted, explicitly exploratory pilot.</b>", callout)]
steps = [
    "Do not train a three-class model on the dataset as it stands, and do not report its accuracy as a measure of osteoporosis detection.",
    f"If a model is developed now, limit it to single-knee Normal vs Osteoporosis ({nvo[0]} vs {nvo[2]}). Apply the Section 6 preprocessing "
    "(ROI crop, aspect-preserving padding, grayscale, robust normalisation, lossless re-encoding, resolution augmentation) and use grouped "
    "cross-validation on <i>split_group_id</i>.",
    "Before reporting any accuracy, re-run the presentation probes on the preprocessed images and show that they fall close to chance. "
    "Add a bone-masked or blurred control model, and check saliency maps.",
    "Obtain Osteopenia images (and more Normal bilateral images) from the same sources and formats as the other classes, or obtain "
    "Osteopenia's original native-resolution files. Until then, Osteopenia cannot be separated from its acquisition pipeline.",
    "Obtain label provenance: DXA T-scores, or at least the clinical definition and the person who assigned each label. Obtain patient "
    "identifiers and site or scanner metadata, to support patient-level splits and external validation.",
    "Resolve the label conflicts and perceptual-duplicate decisions still pending from the cleaning stage before freezing any split.",
]
story += [P(f'{i}. {s}', body) for i, s in enumerate(steps, 1)]
answers = [
    ('Is three-class ResNet-50 training scientifically defensible now?', '<b>No.</b> Osteopenia is confounded with view, resolution, upsampling and file '
     f'format, and presentation features alone reach balanced accuracy {p_all.balanced_accuracy_mean:.2f}. A high score would not be interpretable.'),
    ('Is binary single-knee Normal vs Osteoporosis suitable as an exploratory pilot?', f'<b>Yes, as a pilot only</b> ({nvo[0]} vs {nvo[2]}). It must use the '
     f'Section 6 preprocessing and the shortcut controls. Its presentation probe ({p_nvo.balanced_accuracy_mean:.2f} vs {p_nvo.permuted_label_balanced_accuracy:.2f} '
     'permuted) shows the confound is smaller than in the three-class set, but it is not absent.'),
    ('Are additional or external data necessary?', '<b>Yes.</b> They are needed for any three-class model, for any clinical claim and for external validation. '
     'Specifically: Osteopenia from the same sources as the other classes, more Normal bilateral films, DXA-linked labels, and patient and site identifiers.'),
    ('Which preprocessing strategy?', 'Reverse the 2&times; upsampling, then crop the knee ROI (splitting bilateral films into halves that share a group), '
     'letterbox-pad with the aspect ratio preserved, convert to single-channel grayscale, apply robust per-image intensity normalisation, re-encode '
     'losslessly without metadata, and add resolution augmentation. All of this goes to a derived copy only.'),
]
story += [Spacer(1, 4), KeepTogether([P('Direct answers', h2),
          tbl([['Question', 'Answer']] + [[P(f'<b>{q}</b>', cell), a] for q, a in answers], [5.2 * cm, W - 5.2 * cm], fs=7.8)])]
nxt = [
    'Researcher sign-off on the pending label conflicts and perceptual-duplicate decisions, then freeze grouped 5-fold splits on <i>split_group_id</i>.',
    'Build the derived, preprocessed copy (Section 6). Re-run the presentation probes and the upsampling fingerprint on it; the target is near-chance probes.',
    'Control models: a classifier trained on bone-masked or heavily blurred images, and one trained on presentation features only. These give a floor that '
    'any real model must clearly beat.',
    'The pilot: single-knee Normal vs Osteoporosis ResNet-50 (ImageNet initialisation), grouped 5-fold CV, balanced accuracy and AUC with bootstrap '
    'confidence intervals, saliency maps and a calibration report.',
    'Robustness: preprocessing ablations (with and without ROI crop and intensity normalisation), resolution perturbation, and deep-ensemble uncertainty.',
    'Three-class modelling and external validation only after new Osteopenia data, DXA-linked labels and an independent test source are available.',
]
story += [Spacer(1, 4), P('Recommended next experiments, in order', h2)] + [P(f'{i}. {t}', body) for i, t in enumerate(nxt, 1)]


def footer(c, d):
    c.saveState(); c.setFont('Helvetica', 7); c.setFillColor(colors.HexColor('#888888'))
    c.drawString(1.6 * cm, 1 * cm, 'Dataset bias analysis & training-feasibility assessment - no model trained, no image modified')
    c.drawRightString(A4[0] - 1.6 * cm, 1 * cm, f'Page {d.page}'); c.restoreState()


doc = SimpleDocTemplate(str(OUT / 'dataset_bias_analysis.pdf'), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                        topMargin=1.5 * cm, bottomMargin=1.6 * cm, title='Dataset Bias Analysis and Training-Feasibility Assessment')
doc.build(story, onFirstPage=footer, onLaterPages=footer)

# ---------------------------------------------------------------- TXT
L = []
L += ['DATASET TRAINING RECOMMENDATIONS', '=' * 32, 'Knee X-ray osteoporosis risk classification - pre-training audit (8 December 2026)',
      'Source: Cleaned_Dataset/ (manifests, split_group_id). No image modified; no model trained.', '']
L += ['VERDICT', '-------', 'NOT READY for clinically interpretable three-class model development.',
      'CONDITIONALLY READY for a restricted exploratory pilot: single-knee Normal vs Osteoporosis, with the preprocessing and shortcut controls below.', '']
L += ['KEY NUMBERS (distinct radiographs)', '----------------------------------',
      f"Total: {S['n_files']} files, {S['n_distinct']} distinct (Normal {ncls['Normal']}, Osteopenia {ncls['Osteopenia']}, Osteoporosis {ncls['Osteoporosis']}).",
      f"Bilateral: Normal {vc.loc['bilateral','Normal']}, Osteopenia {vc.loc['bilateral','Osteopenia']}, Osteoporosis {vc.loc['bilateral','Osteoporosis']}. Other/unclear: {n_other}.",
      f"Single-knee: Normal {sk[0]}, Osteopenia {sk[1]}, Osteoporosis {sk[2]}.",
      f"Bilateral, format-matched: Normal {bfm[0]}, Osteopenia {bfm[1]}, Osteoporosis {bfm[2]}.",
      f"Osteopenia-only pixel formats ({', '.join(EXCL_DIMS)}): {excl_n} radiographs. 2x-upsampling fingerprint (residual < 0.70): {ups['Osteopenia']} Osteopenia, {ups['Normal']} Normal, {ups['Osteoporosis']} Osteoporosis.",
      f"Presentation-only probe, all 505: balanced accuracy {p_all.balanced_accuracy_mean:.2f} (permuted {p_all.permuted_label_balanced_accuracy:.2f}); "
      f"single-knee N vs OP: {p_nvo.balanced_accuracy_mean:.2f} (permuted {p_nvo.permuted_label_balanced_accuracy:.2f}); bilateral format-matched: {p_bfm.balanced_accuracy_mean:.2f}.", '']
L += ['PREPROCESSING (apply to a derived copy only)', '---------------------------------------------']
L += [f"{i}. {a}: {b}" for i, (a, b) in enumerate(pre, 1)]
L += ['', 'TRAINING FEASIBILITY', '--------------------']
for e, t, c in feas:
    L += [f"- {e}", f"    Technically possible: {t}", f"    Clinically credible:  {c}"]
L += ['', 'REQUIRED BEFORE ANY CLINICAL CLAIM', '----------------------------------']
L += [f"{i}. {s}".replace('<i>', '').replace('</i>', '') for i, s in enumerate(steps, 1)]
L += ['', 'DIRECT ANSWERS', '--------------'] + [line for q, a in answers for line in (f"Q: {q}", f"A: {a}", '')]
L += ['NEXT EXPERIMENTS (in order)', '---------------------------'] + [f"{i}. {t}" for i, t in enumerate(nxt, 1)]
L += ['', 'LIMITATIONS', '-----------',
      '- Labels are folder names; no evidence of DXA confirmation; no T-scores.',
      '- No patient identifiers: split_group_id prevents duplicate leakage but cannot guarantee patient independence.',
      '- No site/scanner/date metadata; external validation is impossible with current data.',
      '- Osteopenia is confounded with view (mostly bilateral), resolution, upsampling and file format.',
      '- View classification is projection-only (single vs bilateral); laterality was not recorded. 7 medium-confidence calls are flagged.',
      '- The upsampling threshold (0.70) was set after inspecting the data and is descriptive, not a validated detector.',
      '- Probe results show information is available to a model; they do not prove a CNN would use it.', '',
      'Files: dataset_bias_analysis.pdf, image_presentation_manifest.csv, image_dimension_bias_report.csv, class_presentation_distribution.csv,',
      '       single_knee_subset.csv, bilateral_knee_subset.csv, manual_review_images.csv, subset_feasibility.csv, shortcut_probe_results.csv']
import re, html
txt = html.unescape(re.sub(r'</?(i|b)>', '', '\n'.join(L)))
txt = txt.replace('–', '-').replace('×', 'x').replace('≈', '~').replace('ε²', 'eps2')
(OUT / 'dataset_training_recommendations.txt').write_text(txt + '\n', encoding='utf-8')
print('ok')
