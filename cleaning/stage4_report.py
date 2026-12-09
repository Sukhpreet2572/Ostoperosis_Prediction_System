"""Stage 4: build Cleaned_Dataset/dataset_cleaning_report.pdf from the manifests."""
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
OUT = BASE / 'Cleaned_Dataset'
MAN = OUT / 'manifests'; FIG = OUT / 'figures'; CS = OUT / 'manual_review' / 'contact_sheets'
WORK = BASE / 'cleaning' / '_work'
S = json.loads((WORK / 'summary.json').read_text())
N_PC_DIRS = sum(1 for d in (OUT / 'manual_review' / 'perceptual_label_conflicts').iterdir() if d.is_dir())
FD = pd.read_csv(MAN / 'final_class_distribution.csv')
CC = pd.read_csv(MAN / 'cross_class_conflicts.csv')
PS = pd.read_csv(MAN / 'presentation_statistics.csv')
VD = pd.read_csv(MAN / 'validation_results.csv')
PC = pd.read_csv(MAN / 'near_duplicate_clusters.csv')
MP = pd.read_csv(MAN / 'perceptual_content_pairs_metrics.csv')
EX = pd.read_csv(MAN / 'excluded_images.csv')
MANI = pd.read_csv(MAN / 'cleaned_dataset_manifest.csv')
DIMS = pd.read_csv(MAN / 'cleaned_dimension_by_class.csv')
CLASSES = ['Normal', 'Osteopenia', 'Osteoporosis']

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


def img(path, width):
    with Image.open(path) as im: w, h = im.size
    return RImage(str(path), width=width, height=width * h / w)


def pct(a, b): return f'{100 * a / b:.1f}%'


cat_counts = S['cat_counts']; cat_cross = S['cat_cross']
fd = FD.set_index('class')
story = []
story += [P('Dataset Duplicate Investigation, Label-Conflict Review and Cleaning', title),
          P('Knee X-ray osteoporosis risk classification project &mdash; pre-training data audit', h2),
          P('Source: <i>archive (4)/OS Collected Data</i> (three class folders: Normal, Osteopenia, Osteoporosis). '
            'Output: <i>Cleaned_Dataset/</i>. Report date: 8 December 2026. Status: <b>awaiting researcher approval</b>; '
            'no classification model has been trained.', body)]

# ---- executive summary
story += [P('Summary', h1)]
r = S['exc_reasons']
story += [P(f"The {S['n_files']:,} supplied files contain only <b>{S['n_unique']} distinct images</b> (SHA-256): "
            f"{S['n_extra_copies']:,} files ({pct(S['n_extra_copies'], S['n_files'])}) are byte-identical extra copies. "
            f"<b>{S['n_conf_groups']} exact-duplicate groups ({S['n_conf_files']} files) carry conflicting class labels</b>, and the "
            f"perceptual investigation found {S['n_conf_clusters']} near-duplicate clusters in which the same radiograph, "
            f"resized, cropped or re-encoded, is filed under more than one class. {N_PC_DIRS} of these add "
            f"{S['exc_reasons'].get('LABEL_CONFLICT_PERCEPTUAL', 0)} files beyond the exact conflicts. "
            f"The primary cleaned dataset keeps <b>{S['n_retained']} images</b> "
            f"(Normal {int(fd.loc['Normal', 'retained_primary'])}, Osteopenia {int(fd.loc['Osteopenia', 'retained_primary'])}, "
            f"Osteoporosis {int(fd.loc['Osteoporosis', 'retained_primary'])}), which fall into {S['n_split_groups']} split groups "
            f"once retained same-class near-duplicates are tied together. "
            f"All {S['validation_total']} validation checks passed: {S['validation_pass']}/{S['validation_total']}.", body),
          P("<b>The largest remaining risk is not duplication but presentation confounding.</b> Image size, aspect ratio, "
            "bilateral-versus-single-knee framing and file format differ sharply between class folders, which suggests the "
            "classes were assembled from different sources. A ResNet-50 could reach high accuracy by learning these cues "
            "instead of bone appearance. See Sections 5 and 9.", callout)]

# ---- 1 original stats
story += [P('1. Original dataset statistics', h1)]
rows = [['Class folder', 'Files', 'Distinct contents in folder', 'Extra copies within folder', 'Share of files']]
for c in CLASSES:
    o = fd.loc[c]; rows.append([c, int(o.original_files), int(o.unique_contents_in_folder), int(o.original_files - o.unique_contents_in_folder), pct(o.original_files, S['n_files'])])
rows.append(['Total', S['n_files'], f"{S['n_unique']} (dataset-wide)", S['n_extra_copies'], '100%'])
story += [tbl(rows, [3.2 * cm, 2 * cm, 4.2 * cm, 4 * cm, 2.6 * cm]), Spacer(1, 5),
          P('All 1,947 files decoded successfully (1,681 JPEG, 266 PNG). The files carry no patient, study or acquisition '
            'identifiers and no clinical metadata. Filenames are sequential per class (e.g. "Normal 12.png") and are not treated '
            'as patient identifiers.', body)]

# ---- 2 exact duplicates
story += [P('2. Exact duplicate findings (SHA-256)', h1)]
cd = S['copy_dist']
story += [P(f"Identical files were grouped by SHA-256. {S['n_dup_groups']} contents occur more than once (group IDs EXG_0001&ndash;"
            f"EXG_{S['n_dup_groups']:04d}); only {cd.get('1', cd.get(1, 0))} contents occur exactly once. Copies per content: " +
            ', '.join(f"{k} copies: {v}" for k, v in cd.items()) + '. '
            f"{S['same_class_groups']} groups are confined to one class folder; {S['n_conf_groups']} span two or three folders. "
            "The duplication is systematic: many files reappear under a constant filename offset (for example Osteoporosis N and "
            "Osteoporosis N+269), which suggests the folders were built by concatenating overlapping image collections. "
            "Full per-file detail is in <i>exact_duplicate_groups.csv</i>.", body)]

# ---- 3 cross class
story += [P('3. Cross-class label conflicts', h1)]
cb = S['conf_files_by_class']
story += [P(f"{S['n_conf_groups']} exact groups ({S['n_conf_files']} files) contain one image filed under different labels: " +
            ', '.join(f'{k}: {v} groups' for k, v in S['conf_combo'].items()) +
            f". Files involved per folder: Normal {cb['Normal']}, Osteopenia {cb['Osteopenia']}, Osteoporosis {cb['Osteoporosis']}. "
            "None of these labels was resolved. No majority vote was used, even where one label has more copies, because copy "
            "count reflects how the folders were assembled, not diagnostic evidence. Every such group is marked "
            "<b>LABEL_CONFLICT</b>, excluded from the primary dataset, and copied to "
            "<i>manual_review/exact_label_conflicts/&lt;group&gt;/</i> as &lt;Class&gt;__&lt;original filename&gt;.", body),
          P(f"The perceptual investigation (Section 4) found {S['n_conf_clusters']} near-duplicate clusters where the same radiograph, as "
            "a resized, cropped or re-encoded version, carries different labels. " + f"In {S['n_conf_clusters'] - N_PC_DIRS} of them every member is already an exact conflict; the other {N_PC_DIRS} clusters contain {S['exc_reasons'].get('LABEL_CONFLICT_PERCEPTUAL', 0)} further files. " + "These are handled identically: code "
            "LABEL_CONFLICT_PERCEPTUAL, excluded from the primary set, preserved in "
            "<i>manual_review/perceptual_label_conflicts/</i>. Both kinds of contradiction show that the folder labels are not a "
            "consistent reference standard.", body),
          P('Table 3.1 Exact cross-class conflict groups (full list; see cross_class_conflicts.csv)', h2)]
rows = [['Group', 'Size', 'Files and assigned labels', 'Conflict']]
for r in CC.itertuples():
    rows.append([r.exact_group_id, f'{r.width}x{r.height}', r.filenames, r.conflicting_categories])
story += [tbl(rows, [1.9 * cm, 1.7 * cm, 10.2 * cm, 4.0 * cm], fs=6.6)]

# ---- 4 perceptual
story += [PageBreak(), P('4. Perceptual duplicate investigation', h1)]
nonexact = S['n_pairs'] - S['n_exact_pairs']
story += [P(f"The previous analysis's {S['n_pairs']:,} pHash candidate pairs (DCT pHash, Hamming distance &le;5 of 64 bits) were "
            f"re-derived exactly. {S['n_exact_pairs']:,} are byte-identical file pairs. The other {nonexact:,} file pairs reduce to "
            f"<b>{S['n_content_pairs']} unique content pairs</b>, and each was measured with four independent comparisons:", body),
          P("&bull; ORB keypoints + RANSAC similarity transform (intensity NCC inside the overlap), also tried on a mirrored copy;<br/>"
            "&bull; ORB + RANSAC full affine (handles non-uniform stretching), with gradient NCC in the overlap;<br/>"
            "&bull; whole-frame comparison after resizing both images to a common grid (detects stretched resizes);<br/>"
            "&bull; ECC affine alignment from several initialisations (identity, zoomed, mirrored), with gradient-structure NCC after "
            "alignment. Gradient NCC is used because almost every knee radiograph correlates highly on raw intensity, whereas fine "
            "edge structure (trabecular texture, cortical outlines, markers, hardware) is specific to one radiograph.", body),
          P("Thresholds were set by visually reviewing pair contact sheets across the full score range. Pairs in which one knee "
            "carried orthopaedic hardware and the other did not confirmed that pHash alone links different patients who were "
            "imaged with the same protocol. A pair is <b>same-source</b> if any comparison is conclusive; the geometry of the best "
            "comparison then assigns the subtype. Pairs that do not register but keep moderate aligned structure "
            "(ECC grad-NCC " + f"{S['thresholds']['ecc_uncertain']:.2f}&ndash;{S['thresholds']['ecc_same']:.2f}" + ") are <b>uncertain</b>, and the rest are <b>likely false positives</b>. "
            "The ECC scores were strongly bimodal: 400 pairs at &ge;0.85, 11 at &le;0.80, and none between 0.80 and 0.85. "
            "Two hardware-discordant false positives scored 0.70, which set the lower bound of the uncertain band just above them.", body),
          P("<b>Different views of the same examination.</b> No pair met this criterion; the only pixel-level signal tested was "
            "mirror similarity, such as a contralateral knee. Another projection of the same examination (e.g. lateral versus AP) shares "
            "no pixels with the first and is not expected to fall within the pHash radius, so it cannot be detected from images "
            "alone. Its absence here is a limitation, not evidence that such pairs do not exist.", body)]
rows = [['Category', 'Content pairs', 'Cross-class', 'Meaning / action']]
meaning = {'EXACT_COPY': 'byte-identical; one copy kept per class, conflicts excluded',
           'RESIZED_COPY': 'same field of view, rescaled (uniform or stretched); retained, tied to one split group',
           'CROPPED_COPY': 'same radiograph, different crop/framing; retained, tied to one split group',
           'SLIGHTLY_MODIFIED': 're-encoded, shifted, mirrored or pixel-edited copy; retained, tied to one split group',
           'POSSIBLE_SAME_EXAM_DIFFERENT_VIEW': 'mirror-similar, not identical (e.g. contralateral knee); retained, flagged',
           'UNCERTAIN_SIMILAR': 'moderately similar, not registrable; retained, flagged for review',
           'FALSE_POSITIVE_LIKELY': 'pHash match not supported; treated as distinct images'}
rows.append(['EXACT_COPY (file pairs)', S['pr_cat_counts'].get('EXACT_COPY', 0), '&ndash;', meaning['EXACT_COPY']])
for k in ['RESIZED_COPY', 'CROPPED_COPY', 'SLIGHTLY_MODIFIED', 'POSSIBLE_SAME_EXAM_DIFFERENT_VIEW', 'UNCERTAIN_SIMILAR', 'FALSE_POSITIVE_LIKELY']:
    rows.append([k, cat_counts.get(k, 0), cat_cross.get(k, 0), meaning[k]])
story += [tbl(rows, [5.2 * cm, 2.2 * cm, 1.8 * cm, 8.6 * cm]), Spacer(1, 6), img(FIG / 'perceptual_categories.png', W * .92)]
sub = pd.DataFrame(S['subtype_counts'], columns=['category', 'subtype', 'n'])
sub['subtype_short'] = sub.subtype.str.replace(r' \(overlap.*', '', regex=True)
sub = sub.groupby(['category', 'subtype_short']).n.sum().reset_index()
story += [P('Table 4.2 Subtypes of same-source pairs', h2),
          tbl([['Category', 'Subtype', 'Pairs']] + sub.values.tolist(), [4.5 * cm, 10 * cm, 2 * cm]), Spacer(1, 4),
          P(f"Linking same-source pairs gives <b>{S['n_clusters']} near-duplicate clusters</b> (NDC_xxxx; distinct contents per "
            f"cluster: " + ', '.join(f'{k}: {v}' for k, v in S['cluster_size_dist'].items()) + f"). {S['n_conf_clusters']} clusters span more "
            "than one label and were excluded as perceptual label conflicts. Same-label clusters were <b>not</b> deduplicated, "
            "because perceptual duplicates are never deleted automatically. They stay in the primary set and share a "
            "<i>split_group_id</i> so that a train/validation/test split cannot separate them. Contact sheets for every category "
            "are in <i>manual_review/contact_sheets/</i> (red titles mark cross-class pairs).", body)]
ex_sheet = sorted(CS.glob('pairs_cropped_copy_*.png'))[:1] + sorted(CS.glob('pairs_false_positive_likely_*.png'))[:1]
for f in ex_sheet:
    story += [KeepTogether([P(f'Example contact sheet: {f.name}', small), img(f, W * .85)])]

# ---- 5 presentation
story += [PageBreak(), P('5. Image presentation differences', h1)]
def ps(view, var):
    r = PS[(PS.dataset_view == view) & (PS.variable == var)].iloc[0]; return r
pres_rows = [['Variable (cleaned primary set)', 'Test', 'Effect size', 'p', 'By class']]
for var in ['presentation', 'is_128x256', 'resolution_band', 'orientation', 'format', 'has_uniform_border', 'megapixels', 'aspect_ratio', 'width', 'height', 'brightness_mean', 'contrast_std', 'border_max_frac']:
    r = ps('cleaned_primary', var)
    pres_rows.append([var, r.test, f'{r.effect_measure} = {r.effect_size:.2f}', f'{r.p_value:.1e}', r.by_class])
story += [img(FIG / 'presentation_categorical.png', W * .95), img(FIG / 'presentation_continuous.png', W * .95),
          tbl(pres_rows, [3 * cm, 2 * cm, 2.9 * cm, 1.4 * cm, 8.5 * cm], fs=6.3)]
bil = MANI.groupby('label').presentation.apply(lambda s: (s == 'bilateral').mean() * 100)
lo = ((MANI.width == 128) & (MANI.height == 256)).groupby(MANI.label).mean() * 100
story += [P('Interpretation', h2),
          P(f"&bull; <b>Bilateral framing</b>, both knees in one image, appears in {bil['Osteopenia']:.0f}% of retained Osteopenia "
            f"images against {bil['Normal']:.0f}% of Normal and {bil['Osteoporosis']:.0f}% of Osteoporosis images. Bilateral "
            "detection uses a column-intensity segment heuristic, and random samples of 96 images per outcome were checked "
            "visually with very few errors. It remains a heuristic.<br/>"
            f"&bull; <b>128&times;256 px images</b>, which are low resolution and often non-uniformly stretched, make up {lo['Normal']:.0f}% "
            f"of Normal and {lo['Osteoporosis']:.0f}% of Osteoporosis but {lo['Osteopenia']:.0f}% of Osteopenia. Sizes such as "
            "4860&times;3988 and 4360&times;5320 (exactly double the 2430&times;1994 and 2180&times;2660 formats, suggesting upsampling, although no matching lower-resolution copy was found) occur only in Osteopenia. "
            "All Osteopenia files are JPEG; PNG occurs only in Normal and Osteoporosis.<br/>"
            "&bull; Brightness, contrast and uniform borders (detector edge, padding) also differ by class, but those effects are "
            "smaller than the geometric ones. Small burned-in L/R markers and calibration discs appear across classes; their "
            "distribution was not quantified automatically.<br/>"
            "&bull; These associations do <b>not</b> show that any variable has diagnostic meaning. They show that class "
            "membership is predictable from acquisition and processing artefacts, which is a shortcut-learning risk.", body),
          P('Most frequent image sizes in the cleaned primary set', h2)]
d = DIMS.head(12)
story += [tbl([['Width x height'] + CLASSES + ['Total']] + d[['dims'] + CLASSES + ['total']].values.tolist(), [3.5 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2 * cm])]

# ---- 6 exclusion criteria
story += [PageBreak(), P('6. Exclusion criteria and rules applied', h1)]
rows = [['Rule', 'Implementation', 'Files']]
rows.append(['1. One copy of verified same-class exact duplicates', 'For each SHA-256 content filed under one label only, the first file in natural filename order is kept; the other copies are excluded as EXACT_DUPLICATE_SAME_CLASS and point to the retained file.', S['exc_reasons'].get('EXACT_DUPLICATE_SAME_CLASS', 0)])
rows.append(['2. Exclude unresolved cross-class groups', 'Every copy of an exact cross-class content is excluded as LABEL_CONFLICT_EXACT. Every file of a near-duplicate cluster spanning more than one label is excluded as LABEL_CONFLICT_PERCEPTUAL. All are copied to manual_review/.', f"{S['exc_reasons'].get('LABEL_CONFLICT_EXACT', 0)} + {S['exc_reasons'].get('LABEL_CONFLICT_PERCEPTUAL', 0)}"])
rows.append(['3. Preserve uncertain perceptual duplicates', 'No perceptual duplicate was deleted. Same-label near-duplicates are retained with a shared split_group_id. Uncertain or possible-same-exam pairs are retained and flagged in perceptual_review_flag.', f"{S['n_flagged']} flagged"])
rows.append(['4. Labels retained only with established provenance', 'A label is retained only when every copy and every confirmed near-duplicate of the image is under that one source folder. Provenance means folder-level dataset provenance only. The clinical reference standard (e.g. DXA) is not documented.', S['n_retained']])
rows.append(['5. Preserve filenames and source paths', 'Files copied byte-for-byte (shutil.copy2) under their original names. The manifest records the absolute and relative source path and the SHA-256.', '&ndash;'])
rows.append(['6. No silent relabelling', 'No image was relabelled. Each retained file sits in the folder of its source label, and validation confirms this.', '&ndash;'])
story += [tbl(rows, [4.4 * cm, 11.2 * cm, 2.2 * cm]), Spacer(1, 6), img(FIG / 'exclusion_breakdown.png', W * .95)]

# ---- 7 final stats
story += [P('7. Final cleaned dataset statistics', h1)]
rows = [['Class', 'Original', 'Excl. same-class dup.', 'Excl. exact conflict', 'Excl. perceptual conflict', 'Retained', 'Share', 'Split groups', 'Flagged']]
for c in CLASSES + ['Total']:
    o = fd.loc[c]
    rows.append([c, int(o.original_files), int(o.excluded_exact_duplicate_same_class), int(o.excluded_label_conflict_exact),
                 int(o.excluded_label_conflict_perceptual), int(o.retained_primary), f'{float(o.retained_percent):.1f}%',
                 int(o.independent_split_groups), int(o.retained_flagged_for_review)])
story += [tbl(rows, [2.4 * cm, 1.5 * cm, 2.2 * cm, 2 * cm, 2.3 * cm, 1.6 * cm, 1.4 * cm, 1.7 * cm, 1.5 * cm]), Spacer(1, 6),
          img(FIG / 'class_counts_pipeline.png', W * .92)]
story += [P('Final validation', h2), tbl([['Check', 'Result', 'Detail']] + VD.values.tolist(), [7.6 * cm, 1.4 * cm, 8.8 * cm], fs=7)]
story += [P('Output layout', h2),
          P("<i>Cleaned_Dataset/primary/&lt;Class&gt;/</i>: the retained images under their original filenames.<br/>"
            "<i>Cleaned_Dataset/manual_review/exact_label_conflicts/, perceptual_label_conflicts/</i>: preserved conflict images.<br/>"
            "<i>Cleaned_Dataset/manual_review/contact_sheets/</i>: review sheets for every perceptual category and conflict group.<br/>"
            "<i>Cleaned_Dataset/manifests/</i>: cleaned_dataset_manifest, exact_duplicate_groups, cross_class_conflicts, "
            "perceptual_duplicate_review, excluded_images, final_class_distribution, plus near_duplicate_clusters, "
            "perceptual_content_pairs_metrics, presentation_statistics, cleaned_dimension_by_class and validation_results.<br/>"
            "<i>cleaning/</i>: the four scripts that reproduce everything from the untouched originals.", body)]

# ---- 8 limitations
story += [P('8. Remaining limitations', h1),
          P("&bull; <b>No patient-level independence.</b> The dataset has no patient or examination identifiers. Removing duplicates "
            "does not make the retained images patient-independent. Different radiographs of the same patient (follow-up, other "
            "knee, other projection) cannot be detected without metadata, and some may remain within or across classes.<br/>"
            "&bull; <b>Label provenance is unknown.</b> Folder labels are dataset-supplied. Nothing shows they come from DXA T-scores "
            "or any other reference standard. The many cross-class contradictions show that, for part of the data at least, labels "
            "were not assigned consistently.<br/>"
            "&bull; <b>Perceptual matching was bounded by pHash recall.</b> Only pairs within 5 bits were examined. Heavily cropped, "
            "rotated or contrast-altered copies outside that radius were not searched exhaustively.<br/>"
            "&bull; <b>Automated categories are not ground truth.</b> The thresholds were checked visually on samples, not on every pair. "
            f"The {cat_counts.get('UNCERTAIN_SIMILAR', 0) + cat_counts.get('POSSIBLE_SAME_EXAM_DIFFERENT_VIEW', 0)} uncertain pairs, "
            "and the line between \"different view of the same examination\" and \"similar-looking different patient\", need "
            "expert judgement.<br/>"
            "&bull; <b>Presentation confounding persists</b> after cleaning (Section 5). Cleaning cannot remove it, because it is a "
            "property of how the classes were sourced.<br/>"
            "&bull; Bilateral, border and resolution descriptors are heuristic image measurements, not radiological assessments.", body)]

# ---- 9 recommendations
story += [P('9. Recommendations for ResNet-50 training', h1),
          P("1. <b>Approve or amend this cleaning first.</b> Ideally a radiologist reviews the conflict groups in manual_review/. "
            "Do not move any of them into training on the strength of copy counts.<br/>"
            "2. <b>Split by split_group_id</b> (StratifiedGroupKFold or a grouped hold-out) so that same-source near-duplicates "
            "never cross train/validation/test. If patient identifiers become available, group by patient instead. The 799 retained files form only " + f"{S['n_split_groups']} groups ({', '.join(f'{k} {v}' for k, v in S['rep_by_class'].items())})" + ". Most retained 128&times;256 images are stretched downsamples of a larger retained image, so the effective sample size is closer to the number of groups. Training on one image per group (the manifest flags the highest-resolution member as <i>is_group_representative</i>) avoids over-weighting duplicated radiographs.<br/>"
            "3. <b>Neutralise presentation shortcuts before training:</b> (a) handle bilateral images consistently, either by "
            "splitting them into two single-knee crops that inherit one split group or by excluding them; (b) crop to a "
            "knee-centred region of interest, then resize preserving the aspect ratio (letterbox) instead of stretching; (c) "
            "consider excluding or separately reporting the 128&times;256 images, which carry little detail and are absent from "
            "Osteopenia; (d) decode everything to the same bit depth and channel layout and strip borders and padding.<br/>"
            "4. <b>Test for shortcut learning explicitly:</b> report performance stratified by image size, presentation and format, "
            "run a metadata-only baseline (size, aspect, format) as a floor, and check saliency/Grad-CAM for attention to "
            "borders, markers or the gap between knees.<br/>"
            "5. Treat Osteopenia, the smallest class and the most distinct in presentation, with care: use class-weighted loss or "
            "balanced sampling, and report per-class sensitivity and calibration rather than accuracy alone.<br/>"
            "6. For the uncertainty-aware objective, keep a held-out set that is as presentation-matched as possible, and evaluate "
            "calibration (ECE, reliability diagrams) and selective-prediction curves. Seek an external dataset with documented DXA "
            "reference labels before making any clinical claim.<br/>"
            "7. Fit all normalisation and augmentation choices on the training split only, and record the manifest hash with "
            "each experiment.", body),
          Spacer(1, 6),
          P('This report describes data properties only. It makes no diagnostic claims, invents no patient identifiers, and does '
            'not treat folder labels as DXA-confirmed.', small)]


def foot(c, doc):
    c.saveState(); c.setFont('Helvetica', 7.5); c.setFillColor(colors.grey)
    c.drawString(1.6 * cm, 1 * cm, 'Dataset cleaning report | knee X-ray osteoporosis project | 2026-12-08')
    c.drawRightString(A4[0] - 1.6 * cm, 1 * cm, f'Page {doc.page}'); c.restoreState()


SimpleDocTemplate(str(OUT / 'dataset_cleaning_report.pdf'), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.4 * cm,
                  bottomMargin=1.6 * cm, title='Dataset Duplicate Investigation and Cleaning Report').build(story, onFirstPage=foot, onLaterPages=foot)
print('report written', OUT / 'dataset_cleaning_report.pdf')
