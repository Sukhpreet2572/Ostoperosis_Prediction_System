"""Stage 3: classify perceptual pairs, cluster, build Cleaned_Dataset/, manifests,
contact sheets, presentation statistics and validation.

Never writes inside the original dataset folder; originals are only read.
"""
from pathlib import Path
import hashlib, shutil, json, sys, re
import numpy as np, pandas as pd, cv2
from PIL import Image
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bilateral import bilateral_segments

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'archive (4)' / 'OS Collected Data'
WORK = BASE / 'cleaning' / '_work'
OUT = BASE / 'Cleaned_Dataset'
PRIM = OUT / 'primary'
MR = OUT / 'manual_review'
MAN = OUT / 'manifests'
FIG = OUT / 'figures'
CS = MR / 'contact_sheets'
CLASSES = ['Normal', 'Osteopenia', 'Osteoporosis']
COL = {'Normal': '#257de0', 'Osteopenia': '#f47230', 'Osteoporosis': '#00b894'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'

# refuse to run if output would land inside the original dataset
assert DATA.resolve() not in OUT.resolve().parents and OUT.resolve() != DATA.resolve()

# ----- thresholds (calibrated by visual review of contact sheets; see report) -----
T = dict(
    reg_inliers=50, reg_ncc=0.95,          # ORB similarity registration, intensity NCC in overlap
    aff_inliers=50, aff_grad=0.80,         # ORB full-affine registration, gradient NCC in overlap
    stretch_ncc=0.99, stretch_grad=0.95,   # whole-frame (anisotropic) resize comparison
    ecc_same=0.85,                         # ECC-aligned gradient NCC: same radiograph
    ecc_uncertain=0.72,                    # ECC-aligned gradient NCC: lower bound of uncertain band
    full_cov=0.93,                         # coverage needed to call a copy "full field of view"
    reencode_mad=2.0,                      # mean abs diff (0-255) for re-encoding-only change
)

for d in (PRIM, MR, MAN, FIG, CS):
    if d.exists():
        shutil.rmtree(d)  # only ever our own generated output directories
    d.mkdir(parents=True)

df = pd.read_pickle(WORK / 'features.pkl')
P = pd.read_pickle(WORK / 'pairs_all.pkl')
M = pd.read_pickle(WORK / 'pair_metrics.pkl')
assert len(df) == 1947 and df.readable.all()
df['rel_path'] = [str(Path(p).relative_to(BASE)) for p in df.source_path]


def natkey(s):
    return re.sub(r'\d+', lambda m: m.group().zfill(8), str(s).lower())


# ============ content ids & exact duplicate groups =================
sha_order = df.drop_duplicates('sha256').sha256.tolist()
content_id = {s: f'C{n + 1:04d}' for n, s in enumerate(sha_order)}
df['content_id'] = df.sha256.map(content_id)
g = df.groupby('sha256')
n_copies = g.size(); labels_of = g['class'].agg(lambda s: tuple(sorted(set(s))))
df['n_copies'] = df.sha256.map(n_copies)
df['content_labels'] = df.sha256.map(lambda s: ';'.join(labels_of[s]))
dup_shas = [s for s in sha_order if n_copies[s] > 1]
exg = {s: f'EXG_{n + 1:04d}' for n, s in enumerate(dup_shas)}
df['exact_group_id'] = df.sha256.map(exg).fillna('')
conf_shas = [s for s in dup_shas if len(labels_of[s]) > 1]
conf_set = set(conf_shas)

# ============ perceptual pair classification =======================
M = M.copy()


def num(r, k):
    v = r.get(k, np.nan)
    return np.nan if v is None else float(v)


def classify(r):
    """Return (category, subtype, evidence) for a non-identical content pair."""
    ev = []
    reg = num(r, 'inliers') >= T['reg_inliers'] and num(r, 'ncc') >= T['reg_ncc']
    aff = num(r, 'aff_inliers') >= T['aff_inliers'] and num(r, 'aff_grad_ncc') >= T['aff_grad']
    stretch = num(r, 'stretch_ncc') >= T['stretch_ncc'] and num(r, 'stretch_grad_ncc') >= T['stretch_grad']
    ecc = num(r, 'ecc_grad_ncc')
    eccs = ecc >= T['ecc_same']
    if reg: ev.append(f"ORB-similarity {int(r['inliers'])} inliers, NCC {r['ncc']:.3f}")
    if aff: ev.append(f"ORB-affine {int(r['aff_inliers'])} inliers, grad-NCC {r['aff_grad_ncc']:.2f}")
    if stretch: ev.append(f"whole-frame NCC {r['stretch_ncc']:.3f}, grad-NCC {r['stretch_grad_ncc']:.2f}")
    if not np.isnan(ecc): ev.append(f"ECC-aligned grad-NCC {ecc:.2f}{' (mirrored)' if r.get('ecc_flip') else ''}")
    same = reg or aff or stretch or eccs
    if not same:
        if not np.isnan(ecc) and ecc >= T['ecc_uncertain']:
            if r.get('ecc_flip'):
                return ('POSSIBLE_SAME_EXAM_DIFFERENT_VIEW', 'mirror-similar (possible contralateral knee / different projection)', '; '.join(ev))
            return ('UNCERTAIN_SIMILAR', 'moderate structural similarity; not registrable as the same radiograph', '; '.join(ev))
        return ('FALSE_POSITIVE_LIKELY', 'pHash match not supported by registration', '; '.join(ev))
    # ---- same radiograph: work out how it differs ----
    mirrored = (bool(r.get('flip')) and reg) or (bool(r.get('ecc_flip')) and eccs and not (aff or stretch))
    if mirrored:
        return ('SLIGHTLY_MODIFIED', 'horizontally mirrored copy', '; '.join(ev))
    same_dims = r['wa'] == r['wb'] and r['ha'] == r['hb']
    if same_dims and not np.isnan(num(r, 'same_dims_mad')):
        if r['same_dims_mad'] <= T['reencode_mad']:
            return ('SLIGHTLY_MODIFIED', 're-encoded / compression differences only', '; '.join(ev))
        if stretch or (reg and abs(num(r, 'scale_orig') - 1) < .01 and abs(num(r, 'tx')) < 2 and abs(num(r, 'ty')) < 2):
            return ('SLIGHTLY_MODIFIED', 'pixel-level intensity edits at identical size', '; '.join(ev + [f"mean abs pixel diff {r['same_dims_mad']:.1f}"]))
    # coverage from the best available geometric model
    if aff and not np.isnan(num(r, 'aff_cov_a')):
        ca, cb = r['aff_cov_a'], r['aff_cov_b']; sx, sy = r['aff_sx'], r['aff_sy']
    elif reg and not np.isnan(num(r, 'cov_a')):
        ca, cb = r['cov_a'], r['cov_b']; sx = sy = r['scale_orig']
    elif stretch:
        ca = cb = 1.0
        sx, sy = r['wb'] / r['wa'], r['hb'] / r['ha']
    else:  # ECC only
        cv = num(r, 'ecc_cov'); ca = cb = cv
        sx, sy = r['wb'] / r['wa'], r['hb'] / r['ha']
    aniso = abs(np.log(max(sx, 1e-6) / max(sy, 1e-6))) > 0.03
    if ca >= T['full_cov'] and cb >= T['full_cov']:
        if same_dims:
            return ('SLIGHTLY_MODIFIED', 'small shift / re-framing at identical size', '; '.join(ev))
        return ('RESIZED_COPY', 'non-uniform (stretched) resize' if aniso else 'uniform resize', '; '.join(ev))
    return ('CROPPED_COPY', ('cropped + stretched' if aniso else 'cropped / re-framed') + f' (overlap {min(ca, cb):.0%} of the larger field)', '; '.join(ev))


res = M.apply(lambda r: pd.Series(classify(r), index=['category', 'subtype', 'evidence']), axis=1)
M = pd.concat([M, res], axis=1)
SAME_CATS = {'RESIZED_COPY', 'CROPPED_COPY', 'SLIGHTLY_MODIFIED'}
M['same_source'] = M.category.isin(SAME_CATS)
M['content_a'] = M.sha_a.map(content_id); M['content_b'] = M.sha_b.map(content_id)
M['labels_a'] = M.sha_a.map(lambda s: ';'.join(labels_of[s])); M['labels_b'] = M.sha_b.map(lambda s: ';'.join(labels_of[s]))
M['cross_class'] = [set(a.split(';')) != set(b.split(';')) or len(a.split(';')) > 1 for a, b in zip(M.labels_a, M.labels_b)]
M = M.sort_values(['category', 'content_a', 'content_b']).reset_index(drop=True)
M['content_pair_id'] = [f'PP_{i + 1:04d}' for i in range(len(M))]

# ============ clustering ===========================================
parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x


def union(a, b):
    parent[find(a)] = find(b)


for r in M[M.same_source].itertuples():
    union(r.sha_a, r.sha_b)
comps = {}
for s in set(M[M.same_source].sha_a) | set(M[M.same_source].sha_b):
    comps.setdefault(find(s), []).append(s)
clusters = sorted(comps.values(), key=lambda c: min(content_id[s] for s in c))
ndc = {}
cluster_labels = {}
for n, c in enumerate(clusters):
    cid = f'NDC_{n + 1:04d}'
    labs = sorted(set().union(*[labels_of[s] for s in c]))
    cluster_labels[cid] = labs
    for s in c: ndc[s] = cid
df['near_dup_cluster_id'] = df.sha256.map(ndc).fillna('')
M['near_dup_cluster_id'] = [ndc.get(a, '') if s else '' for a, s in zip(M.sha_a, M.same_source)]

# candidate clusters (all pHash edges, including likely false positives) for context
parent.clear()
for r in M.itertuples(): union(r.sha_a, r.sha_b)
cand = {}
for s in set(M.sha_a) | set(M.sha_b): cand.setdefault(find(s), []).append(s)
cand_list = sorted(cand.values(), key=lambda c: min(content_id[s] for s in c))
pcc = {s: f'PCC_{n + 1:04d}' for n, c in enumerate(cand_list) for s in c}
df['phash_candidate_cluster_id'] = df.sha256.map(pcc).fillna('')

# uncertain flags per content
unc = M[M.category.isin(['UNCERTAIN_SIMILAR', 'POSSIBLE_SAME_EXAM_DIFFERENT_VIEW'])]
unc_flag = {}
for r in unc.itertuples():
    for s, o in ((r.sha_a, r.content_b), (r.sha_b, r.content_a)):
        unc_flag.setdefault(s, []).append(f'{r.content_pair_id}:{o}' + ('(cross-class)' if r.cross_class else ''))

# ============ decisions ============================================
df = df.sort_values(['class', 'filename'], key=lambda s: s.map(natkey) if s.name == 'filename' else s).reset_index(drop=True)
dec = []
kept_sha = {}
for r in df.itertuples():
    s = r.sha256
    cl = r.near_dup_cluster_id
    if s in conf_set:
        dec.append(('EXCLUDED', 'LABEL_CONFLICT_EXACT', f'identical content filed under {r.content_labels}; group {r.exact_group_id}', f'manual_review/exact_label_conflicts/{r.exact_group_id}'))
    elif cl and len(cluster_labels[cl]) > 1:
        dec.append(('EXCLUDED', 'LABEL_CONFLICT_PERCEPTUAL', f'same radiograph (resized/cropped/modified) found under {";".join(cluster_labels[cl])}; cluster {cl}', f'manual_review/perceptual_label_conflicts/{cl}'))
    elif s in kept_sha:
        dec.append(('EXCLUDED', 'EXACT_DUPLICATE_SAME_CLASS', f'byte-identical copy of retained file {kept_sha[s]} ({r.exact_group_id})', ''))
    else:
        kept_sha[s] = f"{df.at[r.Index, 'class']}/{r.filename}"
        dec.append(('RETAINED', '', '', ''))
df[['status', 'reason_code', 'reason_detail', 'review_location']] = pd.DataFrame(dec, index=df.index)

ret = df[df.status == 'RETAINED'].copy()
exc = df[df.status == 'EXCLUDED'].copy()

# ============ copy files (originals opened read-only via shutil.copy2) =======
ret['cleaned_path'] = [str(Path('Cleaned_Dataset') / 'primary' / c / f) for c, f in zip(ret['class'], ret.filename)]
for c, f, src in zip(ret['class'], ret.filename, ret.source_path):
    d = PRIM / c; d.mkdir(exist_ok=True)
    assert not (d / f).exists(), f'filename collision {c}/{f}'
    shutil.copy2(src, d / f)
review_paths = []
for r in exc.itertuples():
    if r.review_location:
        d = OUT / r.review_location; d.mkdir(parents=True, exist_ok=True)
        cls = df.loc[r.Index, 'class']
        dst = d / f'{cls}__{r.filename}'
        shutil.copy2(r.source_path, dst)
        review_paths.append(str(Path('Cleaned_Dataset') / r.review_location / dst.name))
    else:
        review_paths.append('')
exc['review_copy_path'] = review_paths

# ============ presentation features =================================
df['orientation'] = np.where(df.width > df.height, 'landscape', np.where(df.width < df.height, 'portrait', 'square'))
df['aspect_ratio'] = df.width / df.height
df['megapixels'] = df.width * df.height / 1e6
bil = [bilateral_segments(t) for t in df.thumb]
df['presentation'] = ['bilateral' if b[0] == 2 else 'single_knee' for b in bil]
df['border_max_frac'] = df[['border_top', 'border_bottom', 'border_left', 'border_right']].max(1)
df['has_uniform_border'] = df.border_max_frac >= 0.02
df['is_128x256'] = (df.width == 128) & (df.height == 256)
df['resolution_band'] = pd.cut(df.megapixels, [0, .05, 1.0, 4.0, 100], labels=['<0.05 MP (128x256)', '0.05-1 MP', '1-4 MP', '>4 MP']).astype(str)
for c in ['orientation', 'aspect_ratio', 'megapixels', 'presentation', 'border_max_frac', 'has_uniform_border', 'is_128x256', 'resolution_band']:
    ret[c] = df.loc[ret.index, c]

# ============ manifests ============================================
ret = ret.sort_values(['class', 'filename'], key=lambda s: s.map(natkey) if s.name == 'filename' else s)
ret['record_id'] = [f'IMG_{i + 1:04d}' for i in range(len(ret))]
ret['split_group_id'] = np.where(ret.near_dup_cluster_id != '', ret.near_dup_cluster_id, ret.content_id)
ret['split_group_size'] = ret.groupby('split_group_id').record_id.transform('size')
_best = ret.sort_values(['megapixels', 'record_id'], ascending=[False, True]).drop_duplicates('split_group_id').record_id
ret['is_group_representative'] = ret.record_id.isin(set(_best))  # highest-resolution member; informational only
ret['perceptual_review_flag'] = ret.sha256.map(lambda s: '; '.join(unc_flag.get(s, [])))
ret['label'] = ret['class']
ret['label_source'] = 'source folder name (dataset-supplied); clinical reference standard not documented'
ret['other_identical_copies_excluded'] = ret.sha256.map(lambda s: int(n_copies[s]) - 1)
manifest_cols = ['record_id', 'label', 'filename', 'cleaned_path', 'source_path', 'rel_path', 'sha256', 'content_id',
                 'exact_group_id', 'other_identical_copies_excluded', 'near_dup_cluster_id', 'split_group_id', 'split_group_size', 'is_group_representative',
                 'perceptual_review_flag', 'width', 'height', 'aspect_ratio', 'orientation', 'presentation', 'format',
                 'mode', 'megapixels', 'brightness_mean', 'contrast_std', 'border_max_frac', 'size_bytes', 'label_source']
ret[manifest_cols].rename(columns={'rel_path': 'source_path_relative'}).to_csv(MAN / 'cleaned_dataset_manifest.csv', index=False)

# exact_duplicate_groups.csv (one row per file in groups with >=2 copies)
e = df[df.exact_group_id != ''].copy()
e['all_same_class'] = e.sha256.map(lambda s: len(labels_of[s]) == 1)
e['label_conflict'] = ~e.all_same_class
e['group_status'] = np.where(e.label_conflict, 'LABEL_CONFLICT', 'SAME_CLASS_DUPLICATE')
e = e.sort_values(['exact_group_id', 'class', 'filename'], key=lambda s: s.map(natkey) if s.name == 'filename' else s)
e[['exact_group_id', 'sha256', 'content_id', 'n_copies', 'class', 'filename', 'source_path', 'rel_path', 'content_labels',
   'all_same_class', 'label_conflict', 'group_status', 'status', 'reason_code']].rename(
    columns={'class': 'original_class_folder', 'n_copies': 'number_of_copies', 'content_labels': 'classes_in_group',
             'rel_path': 'source_path_relative', 'status': 'cleaning_status'}).to_csv(MAN / 'exact_duplicate_groups.csv', index=False)

# cross_class_conflicts.csv (one row per conflicting group)
cc_rows = []
for s in conf_shas:
    sub = df[df.sha256 == s].sort_values(['class', 'filename'], key=lambda x: x.map(natkey) if x.name == 'filename' else x)
    cnt = sub['class'].value_counts()
    cc_rows.append({'exact_group_id': exg[s], 'content_id': content_id[s], 'sha256': s, 'number_of_copies': len(sub),
                    'filenames': '; '.join(f'{c}/{f}' for c, f in zip(sub['class'], sub.filename)),
                    'assigned_labels': '; '.join(sub['class']),
                    'conflicting_categories': ' vs '.join(labels_of[s]),
                    'copies_per_label': '; '.join(f'{k}:{v}' for k, v in cnt.reindex(CLASSES).dropna().astype(int).items()),
                    'width': int(sub.width.iloc[0]), 'height': int(sub.height.iloc[0]),
                    'also_in_near_dup_cluster': ndc.get(s, ''),
                    'status': 'LABEL_CONFLICT', 'resolution': 'UNRESOLVED - manual expert review required (no majority vote applied)',
                    'review_folder': f'Cleaned_Dataset/manual_review/exact_label_conflicts/{exg[s]}'})
CC = pd.DataFrame(cc_rows)
CC.to_csv(MAN / 'cross_class_conflicts.csv', index=False)

# perceptual cluster conflicts (supplementary)
pc_rows = []
for cid, labs in cluster_labels.items():
    mem = df[df.near_dup_cluster_id == cid]
    pc_rows.append({'near_dup_cluster_id': cid, 'n_unique_contents': mem.sha256.nunique(), 'n_files': len(mem),
                    'labels_in_cluster': ';'.join(labs), 'label_conflict': len(labs) > 1,
                    'files': '; '.join(f'{c}/{f}' for c, f in zip(mem['class'], mem.filename)),
                    'status': 'LABEL_CONFLICT (perceptual)' if len(labs) > 1 else 'SAME_CLASS near-duplicates retained; keep in one split',
                    'review_folder': f'Cleaned_Dataset/manual_review/perceptual_label_conflicts/{cid}' if len(labs) > 1 else ''})
PC = pd.DataFrame(pc_rows)
PC.to_csv(MAN / 'near_duplicate_clusters.csv', index=False)

# perceptual_duplicate_review.csv: all 3,388 file-level candidate pairs
key_to_row = {(r.sha_a, r.sha_b): r for r in M.itertuples()}
src = pd.read_pickle(WORK / 'features.pkl')  # original order used for pair indices
prow = []
for r in P.itertuples():
    a, b = src.iloc[r.i], src.iloc[r.j]
    base = {'file_a': f"{a['class']}/{a.filename}", 'class_a': a['class'], 'file_b': f"{b['class']}/{b.filename}", 'class_b': b['class'],
            'phash_distance_bits': r.phash_distance, 'file_pair_cross_class': a['class'] != b['class'],
            'content_a': content_id[a.sha256], 'content_b': content_id[b.sha256]}
    if a.sha256 == b.sha256:
        base.update(category='EXACT_COPY', subtype='byte-identical (SHA-256)', content_pair_id='', evidence='identical SHA-256',
                    near_dup_cluster_id=ndc.get(a.sha256, ''), exact_group_id=exg[a.sha256],
                    action='LABEL_CONFLICT - excluded, manual review' if a.sha256 in conf_set else 'one copy retained, others excluded')
    else:
        k = tuple(sorted((a.sha256, b.sha256))); m = key_to_row[k]
        if m.category in SAME_CATS:
            labs = cluster_labels[m.near_dup_cluster_id]
            act = 'LABEL_CONFLICT - excluded from primary, manual review' if len(labs) > 1 else 'both retained (no auto-deletion); same split group'
        elif m.category == 'FALSE_POSITIVE_LIKELY':
            act = 'no action (treated as distinct images); listed for audit'
        else:
            act = 'retained; flagged for manual review'
        base.update(category=m.category, subtype=m.subtype, content_pair_id=m.content_pair_id, evidence=m.evidence,
                    near_dup_cluster_id=m.near_dup_cluster_id, exact_group_id='', action=act)
    prow.append(base)
PR = pd.DataFrame(prow)
PR.to_csv(MAN / 'perceptual_duplicate_review.csv', index=False)
mcols = ['content_pair_id', 'content_a', 'content_b', 'labels_a', 'labels_b', 'cross_class', 'phash_distance', 'n_file_pairs',
         'category', 'subtype', 'near_dup_cluster_id', 'wa', 'ha', 'wb', 'hb', 'inliers', 'ncc', 'aff_inliers', 'aff_grad_ncc',
         'aff_cov_a', 'aff_cov_b', 'stretch_ncc', 'stretch_grad_ncc', 'ecc_grad_ncc', 'ecc_flip', 'same_dims_mad', 'evidence']
M[mcols].to_csv(MAN / 'perceptual_content_pairs_metrics.csv', index=False)

# excluded_images.csv
exc = exc.sort_values(['reason_code', 'class', 'filename'], key=lambda s: s.map(natkey) if s.name == 'filename' else s)
exc[['class', 'filename', 'source_path', 'rel_path', 'sha256', 'content_id', 'exact_group_id', 'near_dup_cluster_id',
     'reason_code', 'reason_detail', 'review_copy_path']].rename(
    columns={'class': 'original_label', 'rel_path': 'source_path_relative'}).to_csv(MAN / 'excluded_images.csv', index=False)

# final_class_distribution.csv
fd = []
for c in CLASSES:
    o = df[df['class'] == c]
    fd.append({'class': c, 'original_files': len(o), 'unique_contents_in_folder': o.sha256.nunique(),
               'excluded_exact_duplicate_same_class': int((o.reason_code == 'EXACT_DUPLICATE_SAME_CLASS').sum()),
               'excluded_label_conflict_exact': int((o.reason_code == 'LABEL_CONFLICT_EXACT').sum()),
               'excluded_label_conflict_perceptual': int((o.reason_code == 'LABEL_CONFLICT_PERCEPTUAL').sum()),
               'retained_primary': int((o.status == 'RETAINED').sum())})
FD = pd.DataFrame(fd)
FD['retained_percent'] = (100 * FD.retained_primary / FD.retained_primary.sum()).round(2)
FD['retained_in_near_dup_clusters'] = [int(((ret['class'] == c) & (ret.near_dup_cluster_id != '')).sum()) for c in CLASSES]
FD['independent_split_groups'] = [ret[ret['class'] == c].split_group_id.nunique() for c in CLASSES]
FD['retained_flagged_for_review'] = [int(((ret['class'] == c) & (ret.perceptual_review_flag != '')).sum()) for c in CLASSES]
tot = FD.drop(columns='class').sum(); tot['class'] = 'Total'; tot['retained_percent'] = 100.0
tot['unique_contents_in_folder'] = df.sha256.nunique()  # dataset-wide (per-folder sum double-counts cross-class content)
tot = tot.astype(object); tot[[k for k in tot.index if k not in ('class', 'retained_percent')]] = tot[[k for k in tot.index if k not in ('class', 'retained_percent')]].astype(int)
FD = pd.concat([FD, tot.to_frame().T], ignore_index=True)
FD.to_csv(MAN / 'final_class_distribution.csv', index=False)

# ============ presentation statistics ==============================
def cramers_v(t):
    chi2, p, _, _ = stats.chi2_contingency(t)
    n = t.values.sum(); k = min(t.shape) - 1
    return chi2, p, np.sqrt(chi2 / (n * k)) if k > 0 else np.nan


pres = []
views = {'original_files': df, 'unique_contents': df.drop_duplicates('sha256'), 'cleaned_primary': ret}
for vname, d in views.items():
    for var in ['orientation', 'presentation', 'format', 'resolution_band', 'has_uniform_border', 'is_128x256']:
        t = pd.crosstab(d[var], d['class'])
        if t.shape[0] < 2: continue
        chi2, p, v = cramers_v(t)
        pct = (100 * t / t.sum()).round(1)
        pres.append({'dataset_view': vname, 'variable': var, 'test': 'chi-square', 'statistic': round(chi2, 2), 'p_value': p,
                     'effect_size': round(v, 3), 'effect_measure': "Cramer's V",
                     'by_class': ' | '.join(f"{c}: " + ', '.join(f'{lvl}={pct.loc[lvl, c]}%' for lvl in pct.index) for c in t.columns if c in pct)})
    for var in ['width', 'height', 'aspect_ratio', 'megapixels', 'brightness_mean', 'contrast_std', 'border_max_frac', 'size_bytes']:
        grp = [d.loc[d['class'] == c, var].astype(float) for c in CLASSES]
        H, p = stats.kruskal(*grp)
        n = sum(len(x) for x in grp); eps = (H - len(grp) + 1) / (n - len(grp))
        pres.append({'dataset_view': vname, 'variable': var, 'test': 'Kruskal-Wallis', 'statistic': round(H, 2), 'p_value': p,
                     'effect_size': round(eps, 3), 'effect_measure': 'epsilon-squared',
                     'by_class': ' | '.join(f'{c}: median={x.median():.3g}, IQR={x.quantile(.25):.3g}-{x.quantile(.75):.3g}' for c, x in zip(CLASSES, grp))})
PS = pd.DataFrame(pres)
PS.to_csv(MAN / 'presentation_statistics.csv', index=False)
dims = ret.assign(dims=ret.width.astype(str) + 'x' + ret.height.astype(str)).groupby(['dims', 'class']).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
dims['total'] = dims.sum(1); dims = dims.sort_values('total', ascending=False)
dims.to_csv(MAN / 'cleaned_dimension_by_class.csv')

# ============ figures ==============================================
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'axes.axisbelow': True})


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, dpi=170, facecolor='white'); plt.close(fig)


# 1. waterfall-ish grouped bars: original vs unique vs retained per class
fig, ax = plt.subplots(figsize=(7.5, 3.4))
stages = [('Original files', [int(FD.loc[i, 'original_files']) for i in range(3)]),
          ('Unique contents', [int(FD.loc[i, 'unique_contents_in_folder']) for i in range(3)]),
          ('Retained (primary)', [int(FD.loc[i, 'retained_primary']) for i in range(3)])]
x = np.arange(3); w = .26
for k, c in enumerate(CLASSES):
    vals = [s[1][k] for s in stages]
    bars = ax.bar(x + (k - 1) * w, vals, w - .02, color=COL[c], label=c)
    for b_, v in zip(bars, vals): ax.text(b_.get_x() + b_.get_width() / 2, v + 8, str(v), ha='center', fontsize=7.5, color=INK)
ax.set_xticks(x, [s[0] for s in stages]); ax.set_ylabel('Images'); ax.legend(frameon=False, ncol=3, loc='upper right')
ax.set_title('Images per class through the cleaning pipeline', loc='left', color=INK); ax.grid(axis='x', visible=False)
save(fig, 'class_counts_pipeline.png')

# 2. exclusion reasons stacked horizontally per class
fig, ax = plt.subplots(figsize=(7.5, 2.9))
parts = [('Retained', 'retained_primary', '#257de0'), ('Exact duplicate (same class)', 'excluded_exact_duplicate_same_class', '#b9b9b9'),
         ('Exact cross-class conflict', 'excluded_label_conflict_exact', '#ec4647'), ('Perceptual cross-class conflict', 'excluded_label_conflict_perceptual', '#f2a600')]
left = np.zeros(3)
for lab, col, colr in parts:
    v = FD.loc[:2, col].astype(int).values
    ax.barh(CLASSES, v, left=left, color=colr, label=lab, edgecolor='white', linewidth=1.5)
    for yi, (l0, vv) in enumerate(zip(left, v)):
        if vv >= 25: ax.text(l0 + vv / 2, yi, str(vv), ha='center', va='center', fontsize=7.5, color='white' if col != 'excluded_exact_duplicate_same_class' else INK)
    left += v
ax.invert_yaxis(); ax.set_xlabel('Original files'); ax.legend(frameon=False, ncol=4, fontsize=7, loc='lower left', bbox_to_anchor=(0, 1.0), handlelength=1)
ax.set_title('Fate of every original file, by class folder', loc='left', color=INK, pad=22); ax.grid(axis='y', visible=False)
save(fig, 'exclusion_breakdown.png')

# 3. perceptual categories
order = ['RESIZED_COPY', 'CROPPED_COPY', 'SLIGHTLY_MODIFIED', 'POSSIBLE_SAME_EXAM_DIFFERENT_VIEW', 'UNCERTAIN_SIMILAR', 'FALSE_POSITIVE_LIKELY']
cnt = M.groupby(['category', 'cross_class']).size().unstack(fill_value=0).reindex(order, fill_value=0)
for col_ in (False, True):
    if col_ not in cnt: cnt[col_] = 0
fig, ax = plt.subplots(figsize=(7.5, 2.9))
y = np.arange(len(order))
ax.barh(y, cnt[False], color='#257de0', label='Same label(s)', edgecolor='white', linewidth=1.5)
ax.barh(y, cnt[True], left=cnt[False], color='#ec4647', label='Different labels (cross-class)', edgecolor='white', linewidth=1.5)
for yi, (a_, b_) in enumerate(zip(cnt[False], cnt[True])): ax.text(a_ + b_ + 2, yi, f'{a_ + b_}', va='center', fontsize=7.5, color=INK)
ax.set_yticks(y, [o.replace('_', ' ').title() for o in order]); ax.invert_yaxis(); ax.set_xlabel('Unique non-identical content pairs')
ax.legend(frameon=False, fontsize=7.5, loc='lower right'); ax.set_title('Classification of the 412 non-identical pHash content pairs', loc='left', color=INK)
ax.grid(axis='y', visible=False)
save(fig, 'perceptual_categories.png')

# 4. presentation: categorical shares (unique contents vs cleaned)
fig, axs = plt.subplots(1, 3, figsize=(7.5, 2.8))
for ax, (var, lvl, ttl) in zip(axs, [('presentation', 'bilateral', 'Bilateral-knee view'), ('orientation', 'landscape', 'Landscape orientation'), ('is_128x256', True, '128x256 px images')]):
    vals = [100 * (ret.loc[ret['class'] == c, var] == lvl).mean() for c in CLASSES]
    bars = ax.bar(CLASSES, vals, color=[COL[c] for c in CLASSES], width=.6)
    for b_, v in zip(bars, vals): ax.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f'{v:.0f}%', ha='center', fontsize=7.5, color=INK)
    ax.set_title(ttl, fontsize=9, loc='left', color=INK); ax.set_ylim(0, max(vals) * 1.25 + 5); ax.tick_params(axis='x', labelsize=7.5); ax.grid(axis='x', visible=False)
axs[0].set_ylabel('% of retained images')
save(fig, 'presentation_categorical.png')

# 5. presentation: continuous distributions
fig, axs = plt.subplots(1, 4, figsize=(7.5, 2.6))
for ax, (var, ttl, logy) in zip(axs, [('megapixels', 'Megapixels', True), ('aspect_ratio', 'Aspect ratio (w/h)', False),
                                      ('brightness_mean', 'Mean brightness', False), ('contrast_std', 'Contrast (SD)', False)]):
    data = [ret.loc[ret['class'] == c, var].values for c in CLASSES]
    bp = ax.boxplot(data, widths=.55, patch_artist=True, showfliers=True, flierprops=dict(markersize=2, alpha=.4))
    for patch, c in zip(bp['boxes'], CLASSES): patch.set_facecolor(COL[c]); patch.set_alpha(.85); patch.set_edgecolor('white')
    for med in bp['medians']: med.set_color(INK)
    ax.set_xticks([1, 2, 3], ['Norm.', 'Openia', 'Orosis'], fontsize=7); ax.set_title(ttl, fontsize=8.5, loc='left', color=INK)
    if logy: ax.set_yscale('log')
    ax.grid(axis='x', visible=False)
save(fig, 'presentation_continuous.png')

# ============ contact sheets =======================================
rep_path = df.groupby('sha256').source_path.first()


def thumb(sha, h=230):
    g_ = cv2.imdecode(np.fromfile(rep_path[sha], np.uint8), cv2.IMREAD_GRAYSCALE)
    return g_


def pair_sheets(sub, prefix, title, per=12):
    files = []
    for k in range(0, len(sub), per):
        chunk = sub.iloc[k:k + per]
        nrow = int(np.ceil(len(chunk) / 2))
        fig, axs = plt.subplots(nrow, 4, figsize=(11, 3.1 * nrow), squeeze=False)
        for ax in axs.ravel(): ax.axis('off')
        for n, r in enumerate(chunk.itertuples()):
            for s, (sha, cidn, labs) in enumerate([(r.sha_a, r.content_a, r.labels_a), (r.sha_b, r.content_b, r.labels_b)]):
                ax = axs[n // 2, (n % 2) * 2 + s]
                im = thumb(sha); ax.imshow(im, cmap='gray')
                fn = df[df.sha256 == sha].filename.iloc[0]
                ttl = f"{r.content_pair_id} {'A' if s == 0 else 'B'} | {cidn}\n{labs} | {fn}\n{im.shape[1]}x{im.shape[0]}"
                if s == 0: ttl += f"\n{r.category} - {r.subtype[:38]}"
                ax.set_title(ttl, fontsize=6.5, color='#b00020' if r.cross_class else INK)
        fig.suptitle(f'{title} (sheet {k // per + 1}/{int(np.ceil(len(sub) / per))}) - red titles = cross-class', fontsize=10)
        fig.tight_layout(); fn_ = CS / f'{prefix}_{k // per + 1:02d}.png'; fig.savefig(fn_, dpi=80, facecolor='white'); plt.close(fig)
        files.append(fn_.name)
    return files


sheet_index = []
for cat in order:
    sub = M[M.category == cat].sort_values(['cross_class', 'content_pair_id'], ascending=[False, True])
    for f in pair_sheets(sub, f'pairs_{cat.lower()}', cat.replace('_', ' ').title()):
        sheet_index.append({'sheet': f, 'content': f'perceptual pairs: {cat}'})

# exact cross-class conflicts: one tile per group
for k in range(0, len(conf_shas), 20):
    chunk = conf_shas[k:k + 20]
    fig, axs = plt.subplots(4, 5, figsize=(11, 12));
    for ax in axs.ravel(): ax.axis('off')
    for ax, s in zip(axs.ravel(), chunk):
        ax.imshow(thumb(s), cmap='gray')
        sub = df[df.sha256 == s]
        ax.set_title(f"{exg[s]} | LABEL_CONFLICT\n" + '\n'.join(f'{c}/{f}' for c, f in zip(sub['class'], sub.filename))[:160], fontsize=6.3, color='#b00020')
    fig.suptitle(f'Exact cross-class conflict groups (sheet {k // 20 + 1}/{int(np.ceil(len(conf_shas) / 20))})', fontsize=10)
    fig.tight_layout(); fn_ = CS / f'exact_label_conflicts_{k // 20 + 1:02d}.png'; fig.savefig(fn_, dpi=80, facecolor='white'); plt.close(fig)
    sheet_index.append({'sheet': fn_.name, 'content': 'exact cross-class conflict groups'})

# perceptual-conflict clusters: one row per cluster
conf_clusters = [c for c, l in cluster_labels.items() if len(l) > 1]
for k in range(0, len(conf_clusters), 6):
    chunk = conf_clusters[k:k + 6]
    fig, axs = plt.subplots(len(chunk), 6, figsize=(11, 2.6 * len(chunk)), squeeze=False)
    for ax in axs.ravel(): ax.axis('off')
    for ri, cid in enumerate(chunk):
        mem = [s for s, v in ndc.items() if v == cid]
        mem = sorted(mem, key=lambda s: content_id[s])
        for ci, s in enumerate(mem[:6]):
            ax = axs[ri, ci]; ax.imshow(thumb(s), cmap='gray')
            ax.set_title(f"{cid} {content_id[s]}\n{';'.join(labels_of[s])}\n{df[df.sha256 == s].filename.iloc[0]}" + (f' (+{len(mem) - 6} more)' if ci == 5 and len(mem) > 6 else ''), fontsize=6.3)
    fig.suptitle(f'Near-duplicate clusters with conflicting labels (sheet {k // 6 + 1}/{int(np.ceil(len(conf_clusters) / 6))})', fontsize=10)
    fig.tight_layout(); fn_ = CS / f'perceptual_label_conflict_clusters_{k // 6 + 1:02d}.png'; fig.savefig(fn_, dpi=80, facecolor='white'); plt.close(fig)
    sheet_index.append({'sheet': fn_.name, 'content': 'near-duplicate clusters with conflicting labels'})
pd.DataFrame(sheet_index).to_csv(CS / 'contact_sheet_index.csv', index=False)

# ============ validation ===========================================
V = []


def check(name, ok, detail):
    V.append({'check': name, 'result': 'PASS' if ok else 'FAIL', 'detail': detail})


prim_files = sorted(p for p in PRIM.rglob('*') if p.is_file())
ph = {}
readable_ok = 0; label_ok = 0; copy_ok = 0
retmap = {(r['class'], r.filename): r for _, r in ret.iterrows()}
for p in prim_files:
    raw = p.read_bytes(); h_ = hashlib.sha256(raw).hexdigest(); ph[p] = h_
    try:
        with Image.open(p) as im: im.load()
        readable_ok += 1
    except Exception:
        pass
    r = retmap.get((p.parent.name, p.name))
    if r is not None and r['class'] == p.parent.name: label_ok += 1
    if r is not None and r.sha256 == h_: copy_ok += 1
check('Retained file count matches manifest', len(prim_files) == len(ret), f'{len(prim_files)} files in primary/, {len(ret)} manifest rows')
check('Unique manifest records', ret.record_id.is_unique and ret.cleaned_path.is_unique, 'record_id and cleaned_path unique')
check('No exact duplicate content among retained images', len(set(ph.values())) == len(ph), f'{len(set(ph.values()))} distinct SHA-256 over {len(ph)} files')
check('No exact cross-class conflict content in primary', not (set(ph.values()) & conf_set), f'{len(set(ph.values()) & conf_set)} conflicting hashes present')
prim_clusters = set(ret.near_dup_cluster_id) - {''}
bad_cl = [c for c in prim_clusters if len(cluster_labels[c]) > 1]
check('No confirmed perceptual cross-class cluster in primary', not bad_cl, f'{len(bad_cl)} conflicting clusters present')
check('Every retained content has a single label across the whole dataset', all(len(labels_of[s]) == 1 for s in ret.sha256), 'checked labels of all copies of each retained hash')
check('Every retained image is readable (full decode)', readable_ok == len(prim_files), f'{readable_ok}/{len(prim_files)} decoded')
check('Original class labels preserved (folder = source folder)', label_ok == len(prim_files), f'{label_ok}/{len(prim_files)} match')
check('Retained copies are byte-identical to their source files', copy_ok == len(prim_files), f'{copy_ok}/{len(prim_files)} SHA-256 match')
check('Original filenames preserved', all(Path(r.cleaned_path).name == r.filename for r in ret.itertuples()), 'cleaned filename == original filename')
acc = set(zip(ret['class'], ret.filename)) | set(zip(exc['class'], exc.filename))
check('Every original file is retained or documented as excluded', len(ret) + len(exc) == len(df) == 1947 and len(acc) == 1947,
      f'{len(ret)} retained + {len(exc)} excluded = {len(ret) + len(exc)} of 1947; overlap {len(ret) + len(exc) - len(acc)}')
check('Every exclusion has a reason code', exc.reason_code.ne('').all(), f'{int(exc.reason_code.eq("").sum())} without reason')
rv = [OUT.parent / p for p in exc.review_copy_path if p]
check('Conflict images preserved in manual_review/', all(p.exists() for p in rv) and len(rv) == int(exc.reason_code.str.startswith('LABEL_CONFLICT').sum()),
      f'{sum(p.exists() for p in rv)} review copies present')
snap = pd.read_csv(WORK / 'original_snapshot.csv')
now = []
for r in snap.itertuples():
    p = Path(r.source_path); st = p.stat()
    now.append(st.st_size == r.size_bytes and st.st_mtime_ns == r.mtime_ns and hashlib.sha256(p.read_bytes()).hexdigest() == r.sha256)
cur_files = sum(1 for c in CLASSES for p in (DATA / c).iterdir() if p.is_file())
check('No original file modified (size, mtime, SHA-256 vs pre-run snapshot)', all(now), f'{sum(now)}/{len(now)} unchanged')
check('No original file added or deleted', cur_files == len(snap), f'{cur_files} files now, {len(snap)} at snapshot')
check('Output directory is outside the original dataset', DATA.resolve() not in OUT.resolve().parents, str(OUT))
VD = pd.DataFrame(V)
VD.to_csv(MAN / 'validation_results.csv', index=False)

# ============ summary for the report ===============================
summary = {
    'thresholds': T,
    'n_files': len(df), 'n_unique': int(df.sha256.nunique()), 'n_dup_groups': len(dup_shas),
    'n_extra_copies': int((n_copies - 1).sum()), 'copy_dist': {int(k): int(v) for k, v in n_copies.value_counts().sort_index().items()},
    'n_conf_groups': len(conf_shas), 'n_conf_files': int(df.sha256.isin(conf_set).sum()),
    'conf_combo': CC.conflicting_categories.value_counts().to_dict(),
    'conf_files_by_class': df[df.sha256.isin(conf_set)]['class'].value_counts().reindex(CLASSES).to_dict(),
    'same_class_groups': len(dup_shas) - len(conf_shas),
    'n_pairs': len(P), 'n_exact_pairs': int((P.sha_a == P.sha_b).sum()), 'n_content_pairs': len(M),
    'cat_counts': M.category.value_counts().to_dict(), 'cat_cross': M[M.cross_class].category.value_counts().to_dict(),
    'subtype_counts': M[M.same_source].groupby(['category', 'subtype']).size().reset_index().values.tolist(),
    'pr_cat_counts': PR.category.value_counts().to_dict(),
    'n_clusters': len(cluster_labels), 'n_conf_clusters': len(conf_clusters),
    'cluster_size_dist': PC.n_unique_contents.value_counts().sort_index().to_dict(),
    'n_retained': len(ret), 'n_excluded': len(exc), 'exc_reasons': exc.reason_code.value_counts().to_dict(),
    'n_split_groups': int(ret.split_group_id.nunique()), 'rep_by_class': ret[ret.is_group_representative]['class'].value_counts().reindex(CLASSES).to_dict(), 'rep_128': int((ret.is_group_representative & ret.is_128x256).sum()), 'n_flagged': int((ret.perceptual_review_flag != '').sum()),
    'n_flagged_cross': int(ret.perceptual_review_flag.str.contains('cross-class').sum()),
    'validation_pass': int((VD.result == 'PASS').sum()), 'validation_total': len(VD),
}
(WORK / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary, indent=1, default=str))
print(VD.to_string())
