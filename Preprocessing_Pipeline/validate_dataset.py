"""Automated validation of the pilot dataset and its preprocessing. Writes
Preprocessing_Results/dataset_validation_report.txt and validation_results.csv. Exit code 1 if any check fails.

    python Preprocessing_Pipeline/validate_dataset.py
"""
import hashlib
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C                 # noqa: E402
import dataset_loader as DL        # noqa: E402

R = C.RESULTS_DIR
results = []


def check(name, ok, detail=''):
    results.append({'check': name, 'status': 'PASS' if ok else 'FAIL', 'detail': detail})
    print(('PASS ' if ok else 'FAIL ') + name + (f' - {detail}' if detail else ''))


def main():
    man = pd.read_csv(R / 'pilot_dataset_manifest.csv')
    sp = pd.read_csv(R / 'train_validation_test_split.csv')
    q = pd.read_csv(R / 'image_quality_report.csv')
    cm = pd.read_csv(C.CLEANED_MANIFEST).set_index('record_id')
    pilot, problems = DL.select_pilot()

    # 1 intended images
    exp = set(pilot.record_id)
    check('Pilot selection reproduces the bias-analysis subset without problems', not problems, '; '.join(problems) or f'{len(exp)} records')
    check('Manifest contains exactly the intended pilot images', set(man.image_id) == exp and len(man) == len(exp),
          f'{len(man)} rows, {len(set(man.image_id) ^ exp)} differences')
    counts = man.class_label.value_counts().to_dict()
    check('Class counts are 155 Normal / 121 Osteoporosis', counts == C.EXPECTED_COUNTS, str(counts))
    check('No Osteopenia image in the pilot', 'Osteopenia' not in set(man.class_label))
    check('One representative per split_group_id', man.split_group_id.is_unique)

    # 2 labels
    lab_ok = all(cm.loc[r.image_id, 'label'] == r.class_label for _, r in man.iterrows())
    check('Labels equal the cleaned-manifest labels (no relabelling)', lab_ok)
    fold_ok = all(Path(str(r.cleaned_file_path).replace('\\', '/')).parent.name == r.class_label for _, r in man.iterrows())
    check('Labels equal the class folder of each cleaned source file', fold_ok)
    proc_ok = all(Path(r[f'processed_path_{v}']).parent.name == r.class_label for _, r in man.iterrows() for v in ['knee_crop', 'full_image'])
    check('Processed images are stored under their own class', proc_ok)

    # 3 label conflicts
    k = DL.conflict_keys()
    bad = man[man.sha256.isin(k['sha256']) | man.image_id.map(cm.content_id).isin(k['content_id']) |
              man.near_dup_cluster_id.isin(k['near_dup_cluster_id'])]
    check('No unresolved label-conflict image or cluster is included', bad.empty, f'{len(bad)} found')
    lbl = pd.read_csv(C.CLEANED_MANIFEST)
    grp_labels = lbl[lbl.split_group_id.isin(man.split_group_id)].groupby('split_group_id').label.nunique()
    check('Every pilot split group is single-class in the full cleaned manifest', (grp_labels == 1).all())

    # 4 processed images
    variants = ['knee_crop', 'full_image', 'knee_crop_raw', 'knee_crop_clahe', 'knee_crop_rgb', 'full_image_rgb']
    errs, dims_bad, n = [], [], 0
    for _, r in man.iterrows():
        for v in variants:
            p = R / r[f'processed_path_{v}']
            try:
                with Image.open(p) as im:
                    im.load(); n += 1
                    want = 'RGB' if v.endswith('_rgb') else 'L'
                    if im.size != (C.TARGET_SIZE, C.TARGET_SIZE) or im.mode != want or im.format != 'PNG':
                        dims_bad.append(f'{p.name}:{v}:{im.size}:{im.mode}')
                    if v.endswith('_rgb'):
                        a = np.asarray(im)
                        if not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2])):
                            dims_bad.append(f'{p.name}:{v}:channels differ')
            except Exception as e:                       # noqa: BLE001
                errs.append(f'{p}: {e}')
    check('All processed images are readable lossless PNG files', not errs, f'{n} files read' if not errs else errs[0])
    check('Every processed image is 224x224 (L, or RGB with 3 identical channels)', not dims_bad, dims_bad[0] if dims_bad else '')

    # 5 no stretching / no enlargement
    stretch = []
    qq = pd.read_csv(R / '_work' / 'geometry.csv') if (R / '_work' / 'geometry.csv').exists() else None
    if qq is not None:
        for _, r in qq.iterrows():
            for pre in ['crop', 'full']:
                ain, aout = r[f'{pre}_aspect_in'], r[f'{pre}_aspect_out']
                tol = 1.0 / min(r[f'{pre}_resized_w'], r[f'{pre}_resized_h']) * max(ain, 1 / ain) + 1e-9
                if abs(aout / ain - 1) > tol:
                    stretch.append(f'{r.record_id}:{pre}:{ain:.4f}->{aout:.4f}')
        check('No image is stretched (aspect ratio preserved to within one pixel of rounding)', not stretch, stretch[0] if stretch else
              f'max relative aspect error {np.nanmax(np.abs(qq.crop_aspect_out / qq.crop_aspect_in - 1)):.4f}')
        up = int(qq.crop_upscaled.sum() + qq.full_upscaled.sum())
        check('No image is enlarged (all resizing is downsampling)', up == 0, f'{up} enlarged')
    else:
        check('Geometry table present', False, 'geometry.csv missing')

    # 6 splits
    check('Each image appears exactly once in the split file', sp.image_id.is_unique and set(sp.image_id) == exp)
    g = sp.groupby('split_group_id').assigned_split.nunique()
    check('No split_group_id appears in more than one partition', (g == 1).all(), f'{int((g > 1).sum())} groups cross partitions')
    full_groups = lbl[lbl.split_group_id.isin(sp.split_group_id)][['record_id', 'split_group_id']]
    check('Non-representative copies of pilot groups are not used anywhere', set(sp.image_id) <= set(full_groups.record_id) and
          len(sp) == sp.split_group_id.nunique(), f'{len(full_groups) - len(sp)} related copies held back')
    shas = man.set_index('image_id').sha256
    cross = sp.assign(sha=sp.image_id.map(shas)).groupby('sha').assigned_split.nunique()
    check('No identical file content (SHA-256) appears in two partitions', (cross == 1).all())
    seeds = sp.random_seed.unique()
    check('Random seed recorded', len(seeds) == 1 and seeds[0] == C.RANDOM_SEED, f'seed {seeds}')
    cv = pd.read_csv(R / 'cv_folds_development_pool.csv')
    cv_ok = (cv.groupby(['repeat', 'split_group_id']).fold.nunique() == 1).all() and not set(cv.record_id) & set(sp.loc[sp.assigned_split == 'test', 'image_id'])
    check('Cross-validation folds keep groups together and never use the test set', cv_ok)

    # 7 originals unchanged
    before = pd.read_csv(R / '_work' / 'source_hashes_before.csv').set_index('record_id')
    now = pd.DataFrame([{'record_id': r.image_id, 'cleaned_sha256': DL.sha256(C.PROJECT_ROOT / str(r.cleaned_file_path).replace('\\', '/')),
                         'original_sha256': DL.sha256(r.original_file_path) if Path(r.original_file_path).exists() else 'MISSING'}
                        for _, r in man.iterrows()]).set_index('record_id')
    check('Cleaned source files unchanged (SHA-256 before = now = cleaning manifest)',
          (before.cleaned_sha256 == now.cleaned_sha256).all() and (now.cleaned_sha256 == man.set_index('image_id').sha256).all())
    check('Original archive files unchanged (SHA-256 before = now = cleaning manifest)',
          (before.original_sha256 == now.original_sha256).all() and (now.original_sha256 == man.set_index('image_id').sha256).all(),
          f"{int((now.original_sha256 == 'MISSING').sum())} missing")
    check('Processed images are stored outside the source directories',
          all(not str((R / p).resolve()).startswith(str(C.CLEANED_DIR.resolve())) for p in man.processed_path_knee_crop))

    # 8 parameters documented, standalone transform identical
    params = json.loads((R / 'processing_parameters.json').read_text())
    check('Processing parameters documented', all(k in params for k in ['TARGET_SIZE', 'PAD_VALUE', 'NORM_LOW_PCT', 'NORM_HIGH_PCT',
                                                                         'CROP_SIDE_FACTOR', 'RANDOM_SEED']))
    spec = importlib.util.spec_from_file_location('frozen_preprocessing', R / 'preprocessing.py')
    fp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fp)
    mism = []
    for _, r in man.iterrows():
        arr, _ = fp.preprocess_image(C.PROJECT_ROOT / str(r.cleaned_file_path).replace('\\', '/'))
        with Image.open(R / r.processed_path_knee_crop) as im:
            if not np.array_equal(np.asarray(im), arr['knee_crop']):
                mism.append(r.image_id)
    check('Standalone preprocessing.py reproduces every training image bit-for-bit (inference = training)', not mism,
          f'{len(man) - len(mism)}/{len(man)} identical')

    # 9 test set untouched
    lock = json.loads((R / 'test_set_lock.json').read_text())
    cur = {i: DL.sha256(R / sp.set_index('image_id').loc[i, 'path_knee_crop']) for i in lock['image_ids']}
    same_ids = sorted(sp.loc[sp.assigned_split == 'test', 'image_id']) == lock['image_ids']
    check('Test set matches its lock file (same images, same bytes)', same_ids and cur == lock['file_sha256'],
          f"{lock['n_test']} images, combined hash {lock['combined_sha256'][:12]}")

    # 10 torch loader
    try:
        import torch
        ds = DL.make_torch_dataset(R / 'train_validation_test_split.csv', 'train')
        x, y, rid = ds[0]
        dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False)
        xb, yb, _ = next(iter(dl))
        check('PyTorch dataset loads processed images (no training performed)', tuple(xb.shape) == (8, 3, 224, 224),
              f'batch {tuple(xb.shape)}, dtype {xb.dtype}, mean {xb.mean():.3f}')
    except Exception as e:                               # noqa: BLE001
        check('PyTorch dataset loads processed images (no training performed)', False, str(e))

    df = pd.DataFrame(results)
    df.to_csv(R / 'validation_results.csv', index=False)
    n_fail = int((df.status == 'FAIL').sum())
    dist = pd.read_csv(R / 'split_distribution.csv')
    lines = ['DATASET VALIDATION REPORT - two-class knee X-ray pilot (Normal vs Osteoporosis)',
             '=' * 78, f'Date: {date.today().isoformat()}    Random seed: {C.RANDOM_SEED}    Checks: {len(df)}    Failed: {n_fail}', '',
             'RESULT: ' + ('ALL CHECKS PASSED' if n_fail == 0 else f'{n_fail} CHECK(S) FAILED - see below'), '']
    lines += [f"[{r.status}] {r.check}" + (f"\n        {r.detail}" if r.detail else '') for r in df.itertuples()]
    lines += ['', 'SPLIT COUNTS (distinct radiographs)', '-' * 36]
    for s in ['train', 'validation', 'test', 'all']:
        d = dist[dist.split == s]
        lines.append(f"{s:<11} " + '  '.join(f"{r['class']} {r['count']} ({r.percent_within_split:.1f}%)" for _, r in d.iterrows()) +
                     f"   total {int(d.split_total.iloc[0])}")
    lines += ['', 'IMPORTANT LIMITATIONS',
              '- Group-level splitting (split_group_id) prevents duplicate and near-duplicate radiographs from crossing partitions.',
              '  It does NOT establish patient-level independence: patient identifiers are unavailable, so two different',
              '  radiographs of one patient may still fall into different partitions.',
              '- Labels are the dataset folder labels. There is no evidence of DXA confirmation.',
              '- No classification model was trained. The test set is locked (test_set_lock.json) and must not be used until',
              '  final evaluation.']
    (R / 'dataset_validation_report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return n_fail


if __name__ == '__main__':
    sys.exit(1 if main() else 0)
