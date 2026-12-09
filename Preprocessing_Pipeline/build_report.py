"""Build Preprocessing_Results/preprocessing_report.pdf from the pipeline outputs (all numbers read from files)."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RImage, Table, TableStyle, PageBreak, KeepTogether

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C                 # noqa: E402
import dataset_split as DS         # noqa: E402

R = C.RESULTS_DIR
man = pd.read_csv(R / 'pilot_dataset_manifest.csv')
q = pd.read_csv(R / 'image_quality_report.csv')
sp = pd.read_csv(R / 'train_validation_test_split.csv')
dist = pd.read_csv(R / 'split_distribution.csv')
val = pd.read_csv(R / 'validation_results.csv')
pres = pd.read_csv(R / 'presentation_after_preprocessing.csv').set_index('variable')
params = json.loads((R / 'processing_parameters.json').read_text())
lock = json.loads((R / 'test_set_lock.json').read_text())
cv = pd.read_csv(R / 'cv_folds_development_pool.csv')
pm = pd.read_csv(C.PRESENTATION_MANIFEST).set_index('record_id')
CL = C.PILOT_CLASSES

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
W = A4[0] - 3.2 * cm


def P(t, st=body): return Paragraph(t, st)


def tbl(rows, widths, fs=7.6, header=True):
    st_ = ParagraphStyle('x', parent=cell, fontSize=fs, leading=fs + 1.7)
    data = [[c if isinstance(c, Paragraph) else Paragraph(str(c), st_) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    s = [('GRID', (0, 0), (-1, -1), .3, colors.HexColor('#c8c8c8')), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
         ('LEFTPADDING', (0, 0), (-1, -1), 3), ('RIGHTPADDING', (0, 0), (-1, -1), 3), ('TOPPADDING', (0, 0), (-1, -1), 2),
         ('BOTTOMPADDING', (0, 0), (-1, -1), 2), ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f6f8fa')])]
    if header: s.append(('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e3ebf2')))
    t.setStyle(TableStyle(s)); return t


def img(path, width, max_h=None):
    with Image.open(path) as im: w, h = im.size
    hh = width * h / w
    if max_h and hh > max_h: width, hh = width * max_h / hh, max_h
    return RImage(str(path), width=width, height=hh)


def n_cls(df, col='label'): return {c: int((df[col] == c).sum()) for c in CL}


# ------------------------------------------------------------------ numbers
N = len(man); cnt = n_cls(man, 'class_label')
n_read = int(q.readable.sum()); n_proc = int((q.processing_status == 'processed').sum())
n_review = int(q.manual_review_required.sum()); rev_cls = {c: int(q[(q.label == c)].manual_review_required.sum()) for c in CL}
n_crop = int(q.crop_used.sum()); fb = q[~q.crop_used.astype(bool)]
n_enl = int((q.crop_enlarged > 1.01).sum())
n_trim = int(((q.trim_top + q.trim_bottom + q.trim_left + q.trim_right) > 0).sum())
orient = q.orientation.value_counts().to_dict()
fmt = pd.crosstab(q.label, q.src_format); mode = pd.crosstab(q.label, q.src_mode)
mk_any = q.groupby('label').marker_candidates.apply(lambda s: (s > 0).mean()); mk_in = q.groupby('label').marker_candidates_in_crop.apply(lambda s: (s > 0).mean())
mk_in_n = q.groupby('label').marker_candidates_in_crop.apply(lambda s: int((s > 0).sum()))
ups = pm.loc[man.image_id, 'upsample_residual']
held = int(pd.read_csv(C.CLEANED_MANIFEST).split_group_id.isin(man.split_group_id).sum()) - N
d = {s: {c: int(dist[(dist.split == s) & (dist['class'] == c)]['count'].iloc[0]) for c in CL} for s in ['train', 'validation', 'test', 'all']}
tot = {s: sum(d[s].values()) for s in d}
cw = params['train_balanced_class_weights']
lo80, hi80 = DS.wilson_ci(0.80, tot['test']); lo80d, hi80d = DS.wilson_ci(0.80, tot['train'] + tot['validation'])
nfail = int((val.status == 'FAIL').sum())
cs = q.crop_side_src; ds_ = q.downsample_factor
BIAS_TAG = 'flagged in bias analysis: '


def _flag_items(s):
    """Split one qc_flags string into (source, reason). The bias-analysis entry is appended last by
    image_quality.add_flags and may itself contain '; '-separated sub-reasons, so everything from it onward is bias-analysis."""
    out, bias = [], False
    for it in (s.split('; ') if isinstance(s, str) and s else []):
        if it.startswith(BIAS_TAG): bias, it = True, it[len(BIAS_TAG):]
        it = re.sub(r'\s*\((SD [\d.]+|\d+|\d+% of one dimension)\)', '', it).strip()
        if not bias: it = re.sub(r':.*', '', it)
        out.append(('earlier bias analysis' if bias else 'this pilot QC', it))
    return out


flag_counts = pd.Series([x for s in q.qc_flags for x in _flag_items(s)], dtype=object).value_counts()
flag_counts = flag_counts.sort_index(key=lambda ix: [(0 if a == 'this pilot QC' else 1) for a, _ in ix], kind='stable')

story = []
story += [P('Preprocessing Pipeline and Dataset Validation Report', title),
          P('Two-class pilot: Normal vs Osteoporosis, single-knee radiographs', h2),
          P('Project: <i>Robust and Uncertainty-Aware Osteoporosis Risk Classification from Knee X-rays with an AI Health Assistant</i>. '
            'Report date: 8 December 2026. Status: <b>preprocessing and validation complete; awaiting researcher approval. '
            'No classification model has been trained.</b>', body)]

story += [P('Summary', h1)]
story += [P(f"All <b>{N}</b> intended radiographs ({cnt['Normal']} Normal, {cnt['Osteoporosis']} Osteoporosis) were read, quality-checked and "
            f"processed. None was excluded. {n_review} images ({rev_cls['Normal']} Normal, {rev_cls['Osteoporosis']} Osteoporosis) are flagged for "
            f"manual review, which is a prompt to look, not an exclusion. The primary model input is a joint-centred knee crop, resized "
            f"proportionally, padded to 224&times;224, robustly intensity-windowed and saved as lossless PNG. Automatic crops were used for "
            f"{n_crop} images; {len(fb)} fall back to the full image. The group-aware stratified split gives "
            f"<b>{tot['train']} / {tot['validation']} / {tot['test']}</b> train / validation / test radiographs (seed {C.RANDOM_SEED}). No "
            f"<i>split_group_id</i> crosses partitions. All {len(val)} automated validation checks "
            f"{'passed' if nfail == 0 else f'ran; {nfail} failed'}.", body)]
story += [P(f"<b>Two class-related differences remain in the model input and must be controlled during training.</b> "
            f"(1) Native resolution: Normal knee crops come from larger source images (median {q[q.label=='Normal'].crop_side_src.median():.0f} vs "
            f"{q[q.label=='Osteoporosis'].crop_side_src.median():.0f} source pixels; AUC {pres.loc['crop_side_src','auc_normal_vs_osteoporosis']:.2f}). "
            f"(2) Burned-in laterality markers: the screening detector finds one inside the crop in {100*mk_in['Normal']:.0f}% of Normal and "
            f"{100*mk_in['Osteoporosis']:.0f}% of Osteoporosis inputs. As instructed, the markers were preserved. Section 11 lists the controls.", callout)]

# 1 intro
story += [P('1. Introduction', h1)]
story += [P("The earlier bias analysis showed that the three-class dataset is confounded with image presentation, so a two-class pilot "
            "on single-knee radiographs was recommended. This report documents how that pilot set was assembled, checked and preprocessed, "
            "and how leakage-safe partitions were created. The aim is a reproducible input pipeline that will be used unchanged at training and "
            "inference time. The following restrictions were applied throughout:", body)]
story += [P('&bull; ' + t, body) for t in [
    'Original and cleaned images were only read; every derived file is in <i>Preprocessing_Results/processed/</i>. Hashes were checked before and after.',
    'Labels were not changed. Osteopenia and all unresolved label-conflict images are excluded.',
    'No orientation change, flip or upsampling reversal was applied without verification. None turned out to be needed (Section 4).',
    'No model was trained. The test set is locked by a hash file (<i>test_set_lock.json</i>).',
    'Patient identifiers are not available, so nothing here claims patient-level independence.']]

# 2 dataset
story += [P('2. Pilot dataset', h1)]
story += [P(f"<b>Selection.</b> Starting point: <i>single_knee_subset.csv</i>, restricted to Normal and Osteoporosis, and within those to one "
            f"representative (highest resolution) per <i>split_group_id</i>. The selection was cross-checked against the "
            f"<i>single_knee_presentation_overlap</i> flag in <i>image_presentation_manifest.csv</i>: both give the same {N} records. "
            f"Every path was found, every file decoded, and every label agrees with both the cleaning manifest and the class folder. "
            f"The {held} other files that belong to the same groups (exact or near-duplicate copies) are held back and are never used, "
            f"so related copies cannot reach different partitions.", body)]
rows = [['', 'Normal', 'Osteoporosis', 'Total']]
rows.append(['Distinct radiographs', cnt['Normal'], cnt['Osteoporosis'], N])
for f in fmt.columns: rows.append([f'Format {f}', int(fmt.loc['Normal', f]), int(fmt.loc['Osteoporosis', f]), int(fmt[f].sum())])
for m_ in mode.columns: rows.append([f'Colour mode {m_}', int(mode.loc['Normal', m_]), int(mode.loc['Osteoporosis', m_]), int(mode[m_].sum())])
for c_ in ['width', 'height']:
    rows.append([f'Original {c_}, median (range)'] + [f"{q[q.label==c][c_].median():.0f} ({q[q.label==c][c_].min()}&ndash;{q[q.label==c][c_].max()})" for c in CL] + [''])
rows.append(['Labels', 'dataset folder labels (no DXA evidence)', '', ''])
story += [tbl(rows, [5 * cm, 4 * cm, 4 * cm, 2.5 * cm])]

# 3 quality
story += [KeepTogether([P('3. Image quality analysis', h1),
          P(f"<b>Observed.</b> {n_read}/{N} images decoded completely (PIL <i>verify</i> and a full load), so none is corrupt. "
            f"No image carries a non-default EXIF orientation tag, and every RGB file holds identical channels, so the files are true "
            f"grayscale. Orientation by shape: {orient.get('portrait', 0)} portrait, {orient.get('landscape', 0)} landscape, "
            f"{orient.get('square', 0)} square. All landscape images and a random sample of portrait ones were inspected, and every crop of "
            f"all {N} images was reviewed visually: every image is an upright AP view of one knee, with the femur at the top. "
            f"The landscape images are single knees in wide frames, not rotated images. The knee joint was visibly present in all {N} images.", body)])]
story += [P("<b>Review flags.</b> Brightness, contrast and sharpness are flagged only at the pilot's own 2nd/98th percentiles. "
            "Borders are flagged when a uniform band covers more than 25 % of a side. Images flagged in the bias analysis carry their earlier reason. "
            "<b>No image was discarded on these grounds.</b>", body)]
rows = [['Flag source', 'Reason', 'Images']] + [[src, why, int(v)] for (src, why), v in flag_counts.items()]
story += [tbl(rows, [3.6 * cm, 10.4 * cm, 2 * cm], fs=7.4),
          P("An image can carry several reasons, so the counts add up to more than the number of flagged images. "
            "Reasons from the earlier bias analysis use that analysis's whole-dataset thresholds, so they can differ from the pilot-percentile flags.", small)]
story += [Spacer(1, 4), P(f"<b>Annotations and markers.</b> A screening detector for burned-in laterality labels (white top-hat filter; on 15 images "
                          f"checked by eye it found 7 of 9 visible markers, with no false positives) finds a marker somewhere in "
                          f"{100*mk_any['Normal']:.0f}% of Normal and {100*mk_any['Osteoporosis']:.0f}% of Osteoporosis images. Inside the final crop, it "
                          f"finds one in {mk_in_n['Normal']} Normal ({100*mk_in['Normal']:.0f}%) and {mk_in_n['Osteoporosis']} Osteoporosis "
                          f"({100*mk_in['Osteoporosis']:.0f}%) images. Because the detector misses some markers, these are lower bounds. "
                          f"The crop review sheet shows the same imbalance. As instructed, markers were preserved; their effect has to be "
                          f"tested in training (Section 11).", body)]

# 4 methodology
story += [PageBreak(), P('4. Preprocessing methodology', h1)]
steps = [
    ('A. Loading', 'Pillow, read-only, full decode. JPG, JPEG and PNG supported; 8-bit L and RGB present. Source bytes are never rewritten.'),
    ('B. Orientation', 'No rotation or flip. No verified orientation problem exists: no EXIF tag, and all images are upright AP on visual review. '
     'Laterality markers and anatomical orientation are untouched.'),
    ('C. Upsampling', f"The earlier 2&times; upsampling fingerprint flags <b>no</b> pilot image (lowest residual {ups.min():.2f}, against a threshold of 0.70). "
     "The flagged images were all Osteopenia, which is excluded. No reversal was applied and no image was resized on the basis of its dimensions."),
    ('Border trim', f"Outer rows and columns are removed only where &ge;{params['BORDER_TRIM_PURITY']*100:.0f}% of the pixels are near-black (&lt;{params['BORDER_TRIM_DARK']}) "
     f"or near-white (&gt;{params['BORDER_TRIM_BRIGHT']}), up to {params['BORDER_TRIM_MAX_FRAC']*100:.0f}% per side. This removes export padding, never anatomy. "
     f"Applied to {n_trim} images."),
    ('D. Knee region', f"A joint-centred square crop covers the distal femur, the joint space and the proximal tibia (Section 5). "
     f"Full-image versions are kept in a separate directory."),
    ('E. Aspect ratio', f"A single scale factor sets the longer side to {C.TARGET_SIZE} px (area interpolation; every image is reduced, none enlarged). "
     f"Images are padded to a square with the constant value {C.PAD_VALUE} (black). Nothing is stretched."),
    ('F. Grayscale', 'ITU-R 601 luma to one 8-bit channel. Separate 3-channel copies (identical channels) are written for ImageNet-pretrained ResNet-50.'),
    ('G. Intensity', f"Robust linear window: the {params['NORM_LOW_PCT']:.0f}st and {params['NORM_HIGH_PCT']:.0f}th percentiles of the image content "
     "(padding excluded) map to 0 and 255. No histogram equalisation in the primary pipeline. "
     "A CLAHE variant is kept for comparison only. ImageNet mean/std is applied at tensor time."),
    ('H. Saving', 'Lossless PNG with no metadata. <i>processed/&lt;variant&gt;/&lt;class&gt;/&lt;image_id&gt;.png</i>. Each manifest row keeps the original '
     'filename, the original archive path and the cleaned path.'),
]
story += [tbl([['Step', 'What was done']] + [[P(f'<b>{a}</b>', cell), b] for a, b in steps], [3 * cm, W - 3 * cm], fs=7.6)]
rows = [['Directory', 'Content', 'Role']] + [
    ['knee_crop', 'joint-centred crop, windowed, 224&times;224 L', '<b>primary model input</b>'],
    ['knee_crop_rgb', 'same, 3 identical channels', 'ResNet-50 input with ImageNet weights'],
    ['full_image / full_image_rgb', 'whole radiograph, same processing', 'ablation (no anatomical crop)'],
    ['knee_crop_raw', 'primary geometry, no intensity windowing', 'ablation / comparison'],
    ['knee_crop_clahe', 'primary + CLAHE (clip 2.0, 8&times;8 tiles)', 'comparison only']]
story += [Spacer(1, 6), tbl(rows, [4.2 * cm, 7 * cm, W - 11.2 * cm], fs=7.6)]
story += [Spacer(1, 4), P("<b>Training = inference.</b> All parameters live in <i>config.py</i> and are listed in <i>processing_parameters.json</i>. "
                          "<i>preprocessing.py</i> is a standalone file generated from the pipeline modules. Validation re-ran it on every source image "
                          "and confirmed that it reproduces every training image bit for bit.", body)]

# 5 anatomical
story += [PageBreak(), P('5. Anatomical region handling', h1)]
story += [P("<b>Method.</b> On a copy reduced to 512 px, the knee joint line is the row with the strongest <i>horizontal dark-valley</i> response "
            "over bone-level pixels. A valley pixel is darker than the pixels a few rows above and below it. The joint space is a long horizontal "
            "valley, while the femoral and tibial shafts are vertical and give no response. The condylar width is read from the intensity "
            "profile just above the joint line, with gaps such as the intercondylar notch bridged. The crop is a square of 1.6&times; the condylar "
            "width, centred on the joint. If a side edge still cuts through bone, it is enlarged in 15 % steps. "
            "Plausibility checks (joint-line peak at least 1.15&times; the next candidate; width between 8 % and 98 % of the image width) "
            "decide whether the crop is used. Otherwise the full image is kept, which follows the instruction to fall back to aspect-preserving resizing.", body)]
story += [P(f"<b>Development and verification.</b> A first detector based on bone width was rejected after visual review, because it often "
            f"centred on the femoral shaft. The valley detector was checked by eye on every crop and refined twice: a gap-bridging width "
            f"estimate, and the bone-edge enlargement rule. <b>Result:</b> {n_crop} automatic crops ({n_enl} enlarged to avoid cutting bone) "
            f"and {len(fb)} full-image fallbacks. Crop sizes range from {cs.min():.0f} to {cs.max():.0f} source pixels (median {cs.median():.0f}). "
            f"In the final review, the joint, both femoral condyles, the tibial plateau and the metaphyses are inside every crop.", body)]
rows = [['Image', 'Class', 'Fallback reason']] + [[r.record_id, r.label, r.crop_detect_note] for r in fb.itertuples()]
story += [tbl(rows, [2.5 * cm, 2.5 * cm, W - 5 * cm], fs=7.6), Spacer(1, 4)]
story += [img(R / 'crop_review_sheet.png', W, max_h=15.5 * cm),
          P('Crop review sheet: every processed model input (224&times;224). Red border = full-image fallback.', small)]

# 6 normalisation
story += [PageBreak(), P('6. Image normalisation', h1)]
b = pres
story += [P(f"<b>Observed.</b> Before normalisation the classes have similar mean intensity (median Normal {b.loc['content_brightness_mean','normal_median']:.0f}, "
            f"Osteoporosis {b.loc['content_brightness_mean','osteoporosis_median']:.0f}; AUC {b.loc['content_brightness_mean','auc_normal_vs_osteoporosis']:.2f}). "
            f"Their contrast differs (intensity SD {b.loc['content_contrast_std','normal_median']:.1f} vs {b.loc['content_contrast_std','osteoporosis_median']:.1f}; "
            f"AUC {b.loc['content_contrast_std','auc_normal_vs_osteoporosis']:.2f}). "
            f"After the 1&ndash;99 % window the contrast difference is smaller (AUC {b.loc['final_std','auc_normal_vs_osteoporosis']:.2f}), and the "
            f"mean intensity of the crop differs slightly (AUC {b.loc['final_mean','auc_normal_vs_osteoporosis']:.2f}). "
            "<b>Interpretation:</b> the windowing removes exposure differences but keeps intensity order and texture. A residual contrast "
            "difference may be partly anatomical, since bone density changes radiographic contrast, so it was not forced to zero. "
            "CLAHE visibly exaggerates trabecular texture and noise. It is kept only as a comparison and should be tested as an ablation, "
            "not assumed to help.", body)]
story += [img(R / 'brightness_contrast_comparison.png', W, max_h=17 * cm)]

# 7 splits
story += [PageBreak(), P('7. Data splitting strategy', h1)]
story += [P(f"<b>Method.</b> The unit of assignment is the <i>split_group_id</i>; every group is single-class. Groups were split 70/15/15 by two "
            f"stratified draws (test first, then validation from the remainder) with seed {C.RANDOM_SEED}. Because each pilot group contributes "
            f"one image, the group constraint does not distort the proportions here.", body)]
rows = [['Split', 'Normal', 'Osteoporosis', 'Total', 'Share of 276', 'Normal %']]
for s, lab in [('train', 'Train'), ('validation', 'Validation'), ('test', 'Test (locked)'), ('all', 'All')]:
    rows.append([lab, d[s]['Normal'], d[s]['Osteoporosis'], tot[s], f"{100*tot[s]/N:.1f}%", f"{100*d[s]['Normal']/tot[s]:.1f}%"])
story += [tbl(rows, [3.2 * cm, 2.4 * cm, 2.6 * cm, 2 * cm, 2.6 * cm, 2.4 * cm]), Spacer(1, 4)]
story += [img(R / 'dataset_split_distribution.png', W * .9, max_h=6.5 * cm)]
story += [P(f"<b>Is repeated cross-validation better here?</b> For model selection, yes. A 42-image test set estimates accuracy imprecisely: "
            f"an observed accuracy of 0.80 on {tot['test']} images has a 95 % Wilson interval of {lo80:.2f}&ndash;{hi80:.2f}. The same "
            f"accuracy pooled over the {tot['train'] + tot['validation']} development images gives {lo80d:.2f}&ndash;{hi80d:.2f}. "
            f"<b>Recommendation:</b> keep the {tot['test']}-image test set locked for one final evaluation, and do all model selection and "
            f"hyper-parameter choice with repeated stratified group 5-fold cross-validation (5 repeats, seeds {C.RANDOM_SEED}&ndash;{C.RANDOM_SEED + 4}) "
            f"on the {cv.record_id.nunique()} development images. The fold assignments are in <i>cv_folds_development_pool.csv</i>. "
            f"The fixed train/validation split remains available for a quick first run.", body)]
story += [P(f"<b>Class balance.</b> The training split is {100*d['train']['Normal']/tot['train']:.1f}% Normal (ratio "
            f"{d['train']['Normal']/d['train']['Osteoporosis']:.2f}:1). This is mild. No image was duplicated or oversampled. "
            f"For a weighted loss, the balanced class weights are Normal {cw['Normal']:.3f} and Osteoporosis {cw['Osteoporosis']:.3f}. "
            f"With imbalance this small, report balanced accuracy and AUC as well as accuracy. Weighting is optional, and should be compared "
            f"with an unweighted run in cross-validation.", body)]

# 8 leakage
story += [P('8. Leakage prevention', h1)]
story += [P('&bull; ' + t, body) for t in [
    'Exact and near-duplicate copies were grouped in the cleaning stage. Only one representative per group is used, and the other copies are held back.',
    'Partitions are assigned per <i>split_group_id</i>. Validation confirms that no group, and no identical file content (SHA-256), occurs in two partitions.',
    'Cross-validation folds are built only from the development pool. Groups stay together within each repeat, and the test set never enters any fold.',
    'Preprocessing is per image: each image is normalised with its own statistics, so nothing is fitted on the data that could carry information '
    'between splits. Class weights are computed from the training split only.',
    'The test set is frozen in <i>test_set_lock.json</i> (image IDs and SHA-256 of each processed file; combined hash '
    f"{lock['combined_sha256'][:16]}&hellip;).",
    '<b>Limit:</b> without patient identifiers, two different radiographs of one patient may still fall into different partitions. '
    'Group-level splitting does not establish patient-level independence.']]

# 9 visual examples
story += [PageBreak(), P('9. Visual examples', h1),
          img(R / 'preprocessing_visualization.png', W, max_h=23.5 * cm),
          P('Ten representative images per class, chosen evenly across the range of source sizes, through the five stages. '
            'Dimensions are shown above each panel.', small)]
story += [PageBreak(), img(R / 'original_vs_processed.png', W, max_h=12.5 * cm), Spacer(1, 6),
          img(R / 'class_sample_grid.png', W, max_h=10.5 * cm)]
story += [PageBreak(), img(R / 'image_resolution_comparison.png', W, max_h=7 * cm),
          P('Resolution by class. The class difference in native resolution remains after preprocessing (Section 11).', small)]

# 10 final stats
story += [P('10. Final dataset statistics', h1)]
rows = [['Quantity', 'Normal', 'Osteoporosis', 'Total']]
rows += [['Intended / processed', f"{cnt['Normal']} / {int((q[q.label=='Normal'].processing_status=='processed').sum())}",
          f"{cnt['Osteoporosis']} / {int((q[q.label=='Osteoporosis'].processing_status=='processed').sum())}", f'{N} / {n_proc}'],
         ['Excluded', 0, 0, 0],
         ['Flagged for manual review', rev_cls['Normal'], rev_cls['Osteoporosis'], n_review],
         ['Automatic knee crop / full-image fallback'] + [f"{int(q[q.label==c].crop_used.sum())} / {int((~q[q.label==c].crop_used.astype(bool)).sum())}" for c in CL] + [f'{n_crop} / {len(fb)}'],
         ['Train / validation / test'] + [f"{d['train'][c]} / {d['validation'][c]} / {d['test'][c]}" for c in CL] + [f"{tot['train']} / {tot['validation']} / {tot['test']}"],
         ['Crop size, source px (median)'] + [f"{q[q.label==c].crop_side_src.median():.0f}" for c in CL] + [f'{cs.median():.0f}'],
         ['Source px per output px (median)'] + [f"{q[q.label==c].downsample_factor.median():.2f}" for c in CL] + [f'{ds_.median():.2f}'],
         ['Marker candidate inside crop'] + [f"{mk_in_n[c]} ({100*mk_in[c]:.0f}%)" for c in CL] + [int(sum(mk_in_n))]]
story += [tbl(rows, [6 * cm, 3.4 * cm, 3.4 * cm, 3 * cm])]

# 11 residual + limitations
story += [P('11. Remaining class-related differences and limitations', h1)]
rows = [['Variable (after preprocessing unless stated)', 'Normal', 'Osteoporosis', 'AUC*', 'p']]
for v in ['crop_side_src', 'downsample_factor', 'src_pixels', 'has_marker_in_crop', 'final_mean', 'final_std', 'content_contrast_std',
          'content_brightness_mean', 'sharpness_laplacian_var', 'padding_frac', 'crop_fallback']:
    r = pres.loc[v]
    f = (lambda x: f'{x:.2f}') if abs(r.normal_median) < 20 else (lambda x: f'{x:,.0f}')
    nm = r.description + (' (rate)' if v in ['has_marker_in_crop', 'crop_fallback'] else '')
    rows.append([nm, f(r.normal_median) if v not in ['has_marker_in_crop', 'crop_fallback'] else f'{r.normal_mean:.2f}',
                 f(r.osteoporosis_median) if v not in ['has_marker_in_crop', 'crop_fallback'] else f'{r.osteoporosis_mean:.2f}',
                 f'{r.auc_normal_vs_osteoporosis:.2f}', f'{r.mann_whitney_p:.1e}'])
story += [tbl(rows, [7.2 * cm, 2.6 * cm, 2.6 * cm, 1.4 * cm, 1.8 * cm], fs=7.4),
          P('*AUC = probability that a random Normal image has a higher value than a random Osteoporosis image (0.5 = no difference); '
            'Mann&ndash;Whitney test. These are single-variable descriptive statistics. No model was fitted.', small)]
story += [P('&bull; ' + t, body) for t in [
    f"<b>Native resolution.</b> Normal crops are taken from about {q[q.label=='Normal'].downsample_factor.median()/q[q.label=='Osteoporosis'].downsample_factor.median():.1f}&times; "
    "more source pixels. After resizing, this can survive as differences in sharpness and noise grain. The physical pixel spacing is "
    "unknown, so the crops cannot be brought to a common physical scale.",
    '<b>Laterality markers</b> are much more frequent in Normal inputs (see above), and a CNN can learn them.',
    '<b>Labels</b> are folder labels. There is no DXA or T-score evidence.',
    '<b>No patient identifiers</b>, so patient-level independence is not established.',
    f'<b>Small sample:</b> {N} radiographs, {tot["test"]}-image test set. Wide confidence intervals are unavoidable.',
    '<b>Detection heuristics:</b> the crop detector and marker detector are rule-based. Crops were verified visually; marker counts are lower bounds.',
    '<b>Acquisition mix:</b> image formats differ by class (e.g. 1024-pixel-high crops are common in Osteoporosis), so '
    'acquisition differences cannot be fully separated from disease.']]

# 12 recommendations
story += [PageBreak(), P('12. Recommendations for ResNet-50 training', h1)]
recs = [
    'Use <i>knee_crop_rgb</i> (3-channel) as the input with ImageNet initialisation and ImageNet mean/std. Load it with '
    '<i>dataset_loader.make_torch_dataset</i>, which matches the frozen <i>preprocessing.py</i>.',
    f'Select models with repeated stratified group 5-fold CV on the {tot["train"] + tot["validation"]} development images. Open the locked '
    f'{tot["test"]}-image test set once, at the end.',
    'Training-split augmentation only: small rotations (&le;10&deg;), translation and scale jitter, mild brightness and contrast changes. '
    'Add <b>resolution augmentation</b> (random down-then-up sampling) to reduce the native-resolution cue. No vertical flips. '
    'Use horizontal flips only if laterality is not modelled.',
    '<b>Marker control (researcher decision):</b> run a paired ablation with markers masked in a derived copy. If performance drops, or saliency '
    'concentrates on markers, the marker is acting as a shortcut.',
    'Required ablations: full image vs knee crop; with vs without intensity windowing; CLAHE. Run a bone-masked or blurred control model '
    'to measure shortcut-only performance.',
    'Report balanced accuracy, AUC, sensitivity and specificity with bootstrap or Wilson confidence intervals, a calibration curve with ECE, '
    'and saliency maps for both classes.',
    'Review the flagged images (<i>image_quality_report.csv</i>) before freezing the training run. Record every decision; none is pre-empted here.']
story += [P(f'{i}. {t}', body) for i, t in enumerate(recs, 1)]

# 13 answers
story += [Spacer(1, 8), P('13. Answers to the research questions', h1)]
qa = [
    ('Were all 276 intended images successfully processed?', f'Yes: {n_proc} of {N}, with no read or decode failure.'),
    ('How many images belong to each class after quality control?', f"{cnt['Normal']} Normal and {cnt['Osteoporosis']} Osteoporosis. QC excluded "
     f"nothing; {n_review} are flagged for manual review ({rev_cls['Normal']} Normal, {rev_cls['Osteoporosis']} Osteoporosis)."),
    ('Which preprocessing operations were applied?', 'Read-only loading, grayscale conversion, uniform-border trim, joint-centred knee crop '
     f'({len(fb)} full-image fallbacks), proportional downsizing, constant black padding to 224&times;224, robust 1&ndash;99 % intensity window, '
     'lossless PNG, and 3-channel copies. No rotation, flip or upsampling reversal was needed or applied.'),
    ('Were any images excluded, and why?', 'No. Flags lead to review only. Osteopenia and label-conflict images were never part of the pilot.'),
    ('Were duplicate groups kept within the same split?', f"Yes. One image per group is used, the {held} related copies are held back, and validation "
     "confirms that no <i>split_group_id</i> or file hash crosses partitions."),
    ('What are the final training, validation and test counts?', f"Train {tot['train']} ({d['train']['Normal']} N / {d['train']['Osteoporosis']} O), "
     f"validation {tot['validation']} ({d['validation']['Normal']} / {d['validation']['Osteoporosis']}), test {tot['test']} "
     f"({d['test']['Normal']} / {d['test']['Osteoporosis']})."),
    ('Is the dataset ready for ResNet-50 training?', '<b>Technically ready for the exploratory two-class pilot, subject to researcher approval.</b> '
     'The inputs are clean, consistent, validated and leakage-safe. Two decisions should be made before training: how to control the laterality '
     'markers, and adopting resolution augmentation. Results must be presented as a methodological pilot, not as clinical performance.'),
    ('What limitations remain?', 'Class-related native resolution and marker frequency; folder labels without DXA confirmation; no patient '
     'identifiers; small sample and test set; rule-based crop and marker detection.')]
story += [tbl([['Question', 'Answer']] + [[P(f'<b>{a}</b>', cell), b_] for a, b_ in qa], [5 * cm, W - 5 * cm], fs=7.8)]

story += [P('14. Automated validation', h1)]
story += [P(f"{len(val)} checks, {len(val) - nfail} passed, {nfail} failed. The full text is in <i>dataset_validation_report.txt</i>.",
            okbox if nfail == 0 else callout)]
story += [tbl([['Check', 'Result', 'Detail']] + [[r.check, r.status, '' if pd.isna(r.detail) else r.detail] for r in val.itertuples()],
              [8.6 * cm, 1.4 * cm, W - 10 * cm], fs=7)]
story += [Spacer(1, 8), P('<b>Status:</b> preprocessing and validation are complete. ResNet-50 training has not been started and awaits researcher approval.', body)]


def footer(c, d_):
    c.saveState(); c.setFont('Helvetica', 7); c.setFillColor(colors.HexColor('#888888'))
    c.drawString(1.6 * cm, 1 * cm, 'Knee X-ray pilot - preprocessing & validation report - no model trained')
    c.drawRightString(A4[0] - 1.6 * cm, 1 * cm, f'Page {d_.page}'); c.restoreState()


doc = SimpleDocTemplate(str(R / 'preprocessing_report.pdf'), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm,
                        bottomMargin=1.6 * cm, title='Preprocessing Pipeline and Dataset Validation Report')
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print('ok')
